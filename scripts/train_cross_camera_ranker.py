"""Train CrossCameraEvidenceRanker and benchmark Stage-1 ranking + dynamic cascade."""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.benchmark_camera_cascade import MANIFEST, calibrate, coverage_row, load_frame, summarize
from scripts.train_camera_evidence import load_model, rank_metrics, score_records, training_sample
from scripts.train_dynamic_windows import persist
from src.camera_cascade import segment_cameras
from src.camera_evidence import CameraEvidenceRanker
from src.camera_ranker import CrossCameraEvidenceRanker
from src.dynamic_roi import MobileNetV3SmallGridRanker
from src.experiment import configure_training, save_checkpoint, write_json
from src.mobilenet_unet import MobileNetV3LargeRefineUNet
from src.tile_geometry import ORDER


def training_sample_with_distractors(record):
    """Return [12, 3, 512, 512] uint8 images, [12, 128, 128] crack counts, and [12, 2, 128, 128] 160/200 counts."""
    from PIL import Image
    from scripts.benchmark_camera_cascade import SOURCE

    images = (load_frame(record, 'cpu') * 255).round().to(torch.uint8)
    counts = []
    distractors = []
    for camera in ORDER:
        with Image.open(SOURCE / '3_mask' / f"{record['group']}_fuse_{camera}_1band.png") as mask:
            arr = np.array(mask)
        counts.append((arr == 40).reshape(128, 4, 128, 4).sum((1, 3), dtype=np.uint8))
        d160 = (arr == 160).reshape(128, 4, 128, 4).sum((1, 3), dtype=np.uint8)
        d200 = (arr == 200).reshape(128, 4, 128, 4).sum((1, 3), dtype=np.uint8)
        distractors.append(np.stack([d160, d200], axis=0))
    return images, torch.from_numpy(np.stack(counts)), torch.from_numpy(np.stack(distractors))


def ranking_and_evidence_loss(dense, scores, counts, margin=1.0, *, ohem_weight=0.0,
                              neg_frame_weight=0.0, neg_frame_target=-1.0,
                              reverse_size_weight=False,
                              distractor_logits=None, distractor_counts=None,
                              distractor_weight=0.0, distractor_neg_boost=0.0):
    """Optimize 4x4 local crack evidence (with optional 160/200 distractor supervision) and ranking."""
    positive = counts > 0
    presence, density = dense.unbind(1)
    bce = F.binary_cross_entropy_with_logits(presence, positive.float(), reduction='none')
    if distractor_neg_boost > 0 and distractor_counts is not None:
        dist_only = (~positive) & (distractor_counts.sum(1) > 0)
        neg_weights = torch.where(dist_only, 1.0 + distractor_neg_boost, 1.0)
        neg_local = (bce * (~positive) * neg_weights).sum() / (neg_weights * (~positive)).sum().clamp_min(1)
    else:
        neg_local = bce[~positive].mean()
    local = neg_local + (bce * positive).sum() / positive.sum().clamp_min(1)
    if ohem_weight > 0:
        neg_bce = bce.masked_fill(positive, -1.0).flatten(1)
        hard_neg = neg_bce.topk(min(64, neg_bce.shape[1]), dim=1).values
        valid = hard_neg >= 0
        if valid.any():
            local = local + ohem_weight * hard_neg[valid].mean()
    local += 0.5 * (
        F.smooth_l1_loss(density, counts.log1p(), reduction='none') * positive
    ).sum() / positive.sum().clamp_min(1)
    if distractor_weight > 0 and distractor_logits is not None and distractor_counts is not None:
        d_pos = distractor_counts > 0
        d_bce = F.binary_cross_entropy_with_logits(distractor_logits, d_pos.float(), reduction='none')
        d_loss = d_bce[~d_pos].mean()
        if d_pos.any():
            d_loss = d_loss + (d_bce * d_pos).sum() / d_pos.sum()
        local = local + distractor_weight * d_loss

    camera_pixels = counts.flatten(1).sum(1)
    camera_positive = camera_pixels > 0
    camera_bce = F.binary_cross_entropy_with_logits(scores, camera_positive.float(), reduction='none')
    if camera_positive.any() and (~camera_positive).any():
        camera_loss = (
            (camera_bce * camera_positive).sum() / camera_positive.sum()
            + (camera_bce * ~camera_positive).sum() / (~camera_positive).sum()
        )
    elif camera_positive.any():
        camera_loss = camera_bce.mean()
    else:
        camera_loss = camera_bce.mean()

    positives = scores[camera_positive]
    negatives = scores[~camera_positive]
    if positives.numel() and negatives.numel():
        if reverse_size_weight:
            pos_weights = 1.0 + 3.0 / (1.0 + camera_pixels[camera_positive] / 32.0)
            pos_weights = pos_weights / pos_weights.mean()
        else:
            pos_weights = torch.ones_like(positives)
        all_pairs = (
            F.softplus(margin + negatives[None, :] - positives[:, None]).mean(dim=1) * pos_weights
        ).mean()
        hardest = negatives.topk(min(3, negatives.numel())).values
        hard_pairs = (
            F.softplus(margin + hardest[None, :] - positives[:, None]).mean(dim=1) * pos_weights
        ).mean()
        camera_loss = camera_loss + all_pairs + hard_pairs
    elif neg_frame_weight > 0 and not camera_positive.any():
        camera_loss = camera_loss + neg_frame_weight * F.softplus(scores.max() - neg_frame_target)

    return local + camera_loss


@torch.inference_mode()
def measure_stage1_latency(model, device, warmup=10, repeats=50):
    """Measure Stage-1 GPU forward latency (ms) for a single 12-camera frame."""
    x = torch.rand(1, len(ORDER), 3, 512, 512, device=device)
    for _ in range(warmup):
        _ = model(x)
    torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = model(x)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000.0)
    arr = np.array(times)
    return {'mean_ms': float(arr.mean()), 'p95_ms': float(np.percentile(arr, 95))}


@torch.inference_mode()
def evaluate_cascade_modes(records, ranker, segmenter, device, threshold):
    """Evaluate top6, top4, dynamic, tolerant dynamic (min=2, max=6), and full."""
    from PIL import Image
    from scripts.benchmark_camera_cascade import SOURCE

    modes = {
        'top6': (ranker, {'topk': 6}),
        'top4': (ranker, {'topk': 4}),
        'dynamic': (ranker, {'threshold': threshold}),
        'dynamic_min2_max6': (ranker, {'threshold': threshold, 'min_cameras': 2, 'max_cameras': 6}),
        'full': (None, {}),
    }
    results = {mode: [] for mode in modes}
    for record in records:
        images = load_frame(record, device)
        truth = {}
        for camera in ORDER:
            with Image.open(SOURCE / '3_mask' / f"{record['group']}_fuse_{camera}_1band.png") as mask:
                truth[camera] = torch.from_numpy(np.array(mask) == 40)
        for mode, (selector, options) in modes.items():
            masks = segment_cameras(images, selector, segmenter, **options)
            row = coverage_row(record, masks)
            row['tp'] = sum(int((mask & truth[camera]).sum()) for camera, mask in masks.items())
            row['fp'] = sum(int((mask & ~truth[camera]).sum()) for camera, mask in masks.items())
            results[mode].append(row)
    return {mode: dict(**summarize(rows), frames=rows) for mode, rows in results.items()}


def augment_frame(images, counts, rng, distractors=None):
    """Apply orientation-preserving horizontal flip only (tunnel lighting/joints are directional)."""
    if rng.random() < 0.5:
        images, counts = images.flip(-1), counts.flip(-1)
        if distractors is not None:
            distractors = distractors.flip(-1)
    return (images, counts, distractors) if distractors is not None else (images, counts)


def build_synthetic_negative_frames(negative_pool, count, rng):
    """Sample 12-camera pure-negative frames (with optional distractor counts) from the negative pool."""
    frames = []
    for _ in range(count):
        chosen = rng.sample(negative_pool, len(ORDER)) if len(negative_pool) >= len(ORDER) else [
            rng.choice(negative_pool) for _ in range(len(ORDER))
        ]
        imgs = torch.stack([item[0] for item in chosen])
        cnts = torch.zeros(len(ORDER), 128, 128, dtype=torch.uint8)
        dists = torch.stack([item[1] for item in chosen])
        frames.append((imgs, cnts, dists))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--full-train', action='store_true')
    parser.add_argument('--deep', action='store_true')
    parser.add_argument('--context-block', action='store_true')
    parser.add_argument('--backbone', choices=['small', 'large'], default='small')
    parser.add_argument('--freeze-shallow', action='store_true')
    parser.add_argument('--strip-context', action='store_true')
    parser.add_argument('--distractor-weight', type=float, default=0.0)
    parser.add_argument('--distractor-neg-boost', type=float, default=0.0)
    parser.add_argument('--ohem-weight', type=float, default=0.0)
    parser.add_argument('--neg-frame-weight', type=float, default=0.0)
    parser.add_argument('--neg-frame-target', type=float, default=-1.0)
    parser.add_argument('--synthetic-neg-frames', type=int, default=0)
    parser.add_argument('--reverse-size-weight', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    args.output.mkdir(parents=True, exist_ok=False)

    configure_training(42)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    device = torch.device('cuda')

    records = json.loads(MANIFEST.read_text())['records']
    train = [r for r in records if r['split'] == 'train']
    val = [r for r in records if r['split'] == 'val']
    test = [r for r in records if r['split'] == 'test']

    rng = random.Random(42)
    rng.shuffle(train)
    calibration = [r for r in train if r['positive']][:16] + [r for r in train if not r['positive']][:4]
    fit = train if args.full_train else [r for r in train if r not in calibration]
    training = [training_sample_with_distractors(row) for row in fit]
    negative_pool = [
        (imgs[i], dists[i])
        for imgs, cnts, dists in training
        for i in range(len(imgs))
        if int(cnts[i].sum()) == 0
    ]

    use_distractor_head = args.distractor_weight > 0
    model = CrossCameraEvidenceRanker(
        pretrained=True,
        deep=args.deep,
        context_block=args.context_block,
        backbone=args.backbone,
        freeze_shallow=args.freeze_shallow,
        strip_context=args.strip_context,
        distractor_head=use_distractor_head,
    ).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.1)

    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        epoch_samples = list(training)
        if args.synthetic_neg_frames > 0:
            epoch_samples.extend(build_synthetic_negative_frames(negative_pool, args.synthetic_neg_frames, rng))
        rng.shuffle(epoch_samples)
        model.train()
        losses = []
        for images, counts, distractors in epoch_samples:
            images = images.to(device).float().div_(255)
            counts = counts.to(device).float()
            distractors = distractors.to(device).float()
            images, counts, distractors = augment_frame(images, counts, rng, distractors=distractors)
            images = images.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.evidence_and_scores(images.unsqueeze(0))
            if len(out) == 3:
                dense, scores, distractor_logits = out
            else:
                dense, scores = out
                distractor_logits = None
            loss = ranking_and_evidence_loss(
                dense,
                scores[0],
                counts,
                ohem_weight=args.ohem_weight,
                neg_frame_weight=args.neg_frame_weight,
                neg_frame_target=args.neg_frame_target,
                reverse_size_weight=args.reverse_size_weight,
                distractor_logits=distractor_logits,
                distractor_counts=distractors,
                distractor_weight=args.distractor_weight,
                distractor_neg_boost=args.distractor_neg_boost,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()

        model.eval()
        metrics = rank_metrics(val, score_records(model, val, device))
        budgets = metrics['budgets']
        score = (
            metrics['pairwise_win_rate'],
            budgets[4]['pixel_coverage'],
            budgets[3]['positive_camera_recall'],
            -budgets[4]['missed_positive_frames'],
        )
        if best is None or score > best:
            best = score
            persist(
                save_checkpoint,
                args.output / 'best.pt',
                dict(
                    model=model.state_dict(),
                    epoch=epoch,
                    fit_groups=[row['group'] for row in fit],
                    calibration_groups=[row['group'] for row in calibration],
                ),
            )
        row = dict(epoch=epoch, loss=float(np.mean(losses)), **metrics)
        history.append(row)
        persist(write_json, args.output / 'history.json', history)
        print(
            f"ep={epoch:02d} loss={row['loss']:.4f} win={metrics['pairwise_win_rate']:.4f} "
            f"top3_rec={budgets[3]['positive_camera_recall']:.4f} top4_cov={budgets[4]['pixel_coverage']:.4f} "
            f"top6_rec={budgets[6]['positive_camera_recall']:.4f} miss4={budgets[4]['missed_positive_frames']}",
            flush=True,
        )

    model = load_model(model, args.output / 'best.pt', device)
    grid = load_model(MobileNetV3SmallGridRanker(False), ROOT / 'outputs/runs/dynamic_roi_grid_v1/best.pt', device)
    segmenter = load_model(
        MobileNetV3LargeRefineUNet(False),
        ROOT / 'outputs/runs/tack_mobilenetv3_large_refine_v1/best.pt',
        device,
    )

    candidates = [('grid', grid), ('cross_camera', model)]
    ev_ckpt = ROOT / 'outputs/runs/camera_evidence_v1/best.pt'
    if ev_ckpt.exists():
        ev_model = load_model(CameraEvidenceRanker(False), ev_ckpt, device)
        candidates.append(('evidence_v1', ev_model))

    report = {}
    for name, ranker in candidates:
        if args.full_train and name == 'cross_camera':
            operating_point = {'threshold': 0.0, 'source': 'balanced_bce_zero'}
        else:
            operating_point, _ = calibrate(calibration, score_records(ranker, calibration, device))
        latency = measure_stage1_latency(ranker, device)
        report[name] = dict(
            params=sum(p.numel() for p in ranker.parameters()),
            stage1_latency=latency,
            calibration=operating_point,
        )
        for split, rows in [('val', val), ('test', test)]:
            scores = score_records(ranker, rows, device)
            cascade = evaluate_cascade_modes(rows, ranker, segmenter, device, operating_point['threshold'])
            cascade_summary = {m: {k: v for k, v in res.items() if k != 'frames'} for m, res in cascade.items()}
            neg_frame_max = [float(s.max()) for r, s in zip(rows, scores) if not r['crack_pixels']]
            report[name][split] = dict(
                ranking=rank_metrics(rows, scores),
                neg_frame_max=neg_frame_max,
                cascade_summary=cascade_summary,
                cascade=cascade,
            )

    persist(write_json, args.output / 'comparison.json', report)
    print('\n=== Summary ===')
    for name, data in report.items():
        print(f"\n[{name}] params={data['params']:,} latency={data['stage1_latency']}")
        for split in ('val', 'test'):
            r = data[split]['ranking']
            neg_mx = data[split]['neg_frame_max']
            neg_str = f" neg_frame_max={[round(x, 2) for x in neg_mx]}" if neg_mx else ""
            print(f"  {split} win_rate={r['pairwise_win_rate']:.4f}{neg_str} budgets={r['budgets']}")
            print(f"  {split} cascade={data[split]['cascade_summary']}")


if __name__ == '__main__':
    main()
