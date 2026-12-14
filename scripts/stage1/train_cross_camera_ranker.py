"""Train CrossCameraEvidenceRanker with dual heads, grad accumulation, EMA, and 5-fold OOF calibration."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cascade.benchmark_camera_cascade import (
    MANIFEST,
    SOURCE,
    calibrate,
    calibrate_dual_head_oof,
    calibration_metrics,
    evaluate as evaluate_cascade,
    fit_platt_scaling,
    load_frame,
)
from scripts.legacy.train_camera_evidence import load_model, rank_metrics, score_records
from scripts.legacy.train_dynamic_windows import persist
from src.legacy.camera_evidence import CameraEvidenceRanker
from src.stage1.camera_ranker import CrossCameraEvidenceRanker
from src.legacy.dynamic_roi import MobileNetV3SmallGridRanker
from src.core.experiment import ModelEMA, configure_training, resolve_amp_config, save_checkpoint, write_json
from src.stage2.mobilenet_unet import MobileNetV3LargeRefineUNet
from src.core.tile_geometry import ORDER


def training_sample_with_distractors(record):
    """Return [12, 3, 512, 512] uint8 images, [12, 128, 128] crack counts, and [12, 2, 128, 128] 160/200 counts."""
    from PIL import Image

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
                              distractor_weight=0.0, distractor_neg_boost=0.0,
                              prob_logits=None, prob_loss_weight=1.0,
                              rank_bce_weight=0.0, rank_l2_weight=1e-3):
    """Optimize 4x4 local crack evidence, per-frame ranking, and (optional) independent probability head."""
    if counts.ndim == 3:
        counts_frames = counts.unsqueeze(0)
        scores_frames = scores.unsqueeze(0)
        prob_frames = prob_logits.unsqueeze(0) if prob_logits is not None else None
    elif counts.ndim == 4:
        counts_frames = counts
        scores_frames = scores
        prob_frames = prob_logits
    else:
        raise ValueError(f'Expected counts of shape [12, H, W] or [B, 12, H, W], got {tuple(counts.shape)}')

    counts_flat = counts_frames.flatten(0, 1)
    if distractor_counts is not None and distractor_counts.ndim == 5:
        dist_flat = distractor_counts.flatten(0, 1)
    else:
        dist_flat = distractor_counts

    positive = counts_flat > 0
    presence, density = dense.unbind(1)
    bce = F.binary_cross_entropy_with_logits(presence, positive.float(), reduction='none')
    if distractor_neg_boost > 0 and dist_flat is not None:
        dist_only = (~positive) & (dist_flat.sum(1) > 0)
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
        F.smooth_l1_loss(density, counts_flat.log1p(), reduction='none') * positive
    ).sum() / positive.sum().clamp_min(1)
    if distractor_weight > 0 and distractor_logits is not None and dist_flat is not None:
        d_pos = dist_flat > 0
        d_bce = F.binary_cross_entropy_with_logits(distractor_logits, d_pos.float(), reduction='none')
        d_loss = d_bce[~d_pos].mean()
        if d_pos.any():
            d_loss = d_loss + (d_bce * d_pos).sum() / d_pos.sum()
        local = local + distractor_weight * d_loss

    camera_pixels = counts_frames.flatten(2).sum(2)  # [B, 12]
    camera_positive = camera_pixels > 0

    def _balanced_bce(logits_1d, pos_mask_1d):
        cbce = F.binary_cross_entropy_with_logits(logits_1d, pos_mask_1d.float(), reduction='none')
        if pos_mask_1d.any() and (~pos_mask_1d).any():
            return (
                (cbce * pos_mask_1d).sum() / pos_mask_1d.sum()
                + (cbce * ~pos_mask_1d).sum() / (~pos_mask_1d).sum()
            )
        return cbce.mean()

    if prob_frames is not None:
        # True-prior unweighted BCE keeps prob_logits calibrated without intra-frame reweighting.
        camera_loss = prob_loss_weight * F.binary_cross_entropy_with_logits(
            prob_frames, camera_positive.float(), reduction='mean'
        )
        if rank_bce_weight > 0:
            bce_terms = [_balanced_bce(scores_frames[b], camera_positive[b]) for b in range(scores_frames.shape[0])]
            camera_loss = camera_loss + rank_bce_weight * torch.stack(bce_terms).mean()
    else:
        bce_terms = [_balanced_bce(scores_frames[b], camera_positive[b]) for b in range(scores_frames.shape[0])]
        camera_loss = torch.stack(bce_terms).mean()

    pair_losses = []
    neg_frame_losses = []
    for b in range(scores_frames.shape[0]):
        pos_mask = camera_positive[b]
        positives = scores_frames[b, pos_mask]
        negatives = scores_frames[b, ~pos_mask]
        if positives.numel() and negatives.numel():
            if reverse_size_weight:
                pos_weights = 1.0 + 3.0 / (1.0 + camera_pixels[b, pos_mask] / 32.0)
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
            pair_losses.append(all_pairs + hard_pairs)
        elif neg_frame_weight > 0 and not pos_mask.any() and prob_frames is None:
            neg_frame_losses.append(neg_frame_weight * F.softplus(scores_frames[b].max() - neg_frame_target))

    if pair_losses:
        camera_loss = camera_loss + torch.stack(pair_losses).mean()
    if neg_frame_losses:
        camera_loss = camera_loss + torch.stack(neg_frame_losses).mean()
    if prob_frames is not None and rank_l2_weight > 0:
        camera_loss = camera_loss + rank_l2_weight * scores_frames.pow(2).mean()

    return local + camera_loss


@torch.inference_mode()
def score_records_dual(model, records, device):
    """Return lists of per-frame rank_scores [12] and prob_logits [12] tensors on CPU."""
    rank_list = []
    prob_list = []
    for row in records:
        out = model.evidence_scores_and_probs(load_frame(row, device).unsqueeze(0))
        rank_list.append(out[1][0].cpu())
        prob_list.append(out[2][0].cpu())
    return rank_list, prob_list


@torch.inference_mode()
def measure_stage1_latency(model, device, warmup=10, repeats=50):
    """Measure Stage-1 GPU forward latency (ms) for a single 12-camera frame."""
    x = torch.rand(1, len(ORDER), 3, 512, 512, device=device)
    fn = model.rank_and_prob if getattr(model, 'dual_head', False) else model
    for _ in range(warmup):
        _ = fn(x)
    torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = fn(x)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000.0)
    arr = np.array(times)
    return {'mean_ms': float(arr.mean()), 'p95_ms': float(np.percentile(arr, 95))}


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


def stratified_folds(records, num_folds=5, seed=42):
    """Partition records into stratified folds preserving positive/negative frame balance."""
    if num_folds < 2:
        raise ValueError('num_folds must be >= 2')
    rng = random.Random(seed)
    positives = [r for r in records if r['positive']]
    negatives = [r for r in records if not r['positive']]
    rng.shuffle(positives)
    rng.shuffle(negatives)
    folds = [[] for _ in range(num_folds)]
    for idx, row in enumerate(positives):
        folds[idx % num_folds].append(row)
    for idx, row in enumerate(negatives):
        folds[idx % num_folds].append(row)
    return folds


def architecture_config(args):
    return dict(
        deep=args.deep,
        context_block=args.context_block,
        backbone=args.backbone,
        freeze_shallow=args.freeze_shallow,
        strip_context=args.strip_context,
        distractor_head=args.distractor_weight > 0,
        dual_head=args.dual_head,
        use_cross_camera=not args.no_cross_camera,
    )


def build_ranker(args, device, pretrained=True):
    cfg = architecture_config(args)
    return CrossCameraEvidenceRanker(pretrained=pretrained, **cfg).to(
        device, memory_format=torch.channels_last
    )


def _cosine_warmup_lambda(epochs, warmup_epochs, min_ratio=0.1):
    def lr_lambda(epoch_idx):
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        span = max(1, epochs - warmup_epochs)
        progress = min(1.0, float(epoch_idx - warmup_epochs) / float(span))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def train_one_run(fit_records, samples_by_group, args, device, *,
                  seed=42, val_records=None, run_label='train',
                  checkpoint_path=None, history_path=None):
    """Train a single CrossCameraEvidenceRanker run with gradient accumulation and optional EMA."""
    configure_training(seed)
    torch.backends.cudnn.benchmark = False
    rng = random.Random(seed)

    training = [samples_by_group[row['group']] for row in fit_records]
    negative_pool = [
        (imgs[i], dists[i])
        for imgs, cnts, dists in training
        for i in range(len(imgs))
        if int(cnts[i].sum()) == 0
    ]

    model = build_ranker(args, device, pretrained=True)
    amp_enabled, amp_dtype, use_scaler = resolve_amp_config(args.amp, torch.cuda.is_bf16_supported())
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _cosine_warmup_lambda(args.epochs, args.warmup_epochs, min_ratio=0.1)
    )
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None

    history = []
    best = None
    best_state = None
    best_epoch = None
    arch = architecture_config(args)

    for epoch in range(1, args.epochs + 1):
        epoch_samples = list(training)
        if args.synthetic_neg_frames > 0 and negative_pool:
            epoch_samples.extend(build_synthetic_negative_frames(negative_pool, args.synthetic_neg_frames, rng))
        rng.shuffle(epoch_samples)
        model.train()
        losses = []
        batch_frames = max(1, args.batch_frames)
        accum = max(1, args.grad_accum)
        step_size = batch_frames * accum
        for start in range(0, len(epoch_samples), step_size):
            step_chunk = epoch_samples[start:start + step_size]
            optimizer.zero_grad(set_to_none=True)
            step_denom = float(len(step_chunk))
            step_loss = 0.0
            for micro_start in range(0, len(step_chunk), batch_frames):
                micro = step_chunk[micro_start:micro_start + batch_frames]
                aug_imgs, aug_cnts, aug_dists = [], [], []
                for images, counts, distractors in micro:
                    im, cn, di = augment_frame(images, counts, rng, distractors=distractors)
                    aug_imgs.append(im)
                    aug_cnts.append(cn)
                    aug_dists.append(di)
                b_size = len(micro)
                batch_images = (
                    torch.stack(aug_imgs)
                    .to(device)
                    .float()
                    .div_(255)
                    .flatten(0, 1)
                    .contiguous(memory_format=torch.channels_last)
                    .view(b_size, len(ORDER), 3, 512, 512)
                )
                batch_counts = torch.stack(aug_cnts).to(device).float()
                batch_distractors = torch.stack(aug_dists).to(device).float()
                with torch.amp.autocast('cuda', dtype=amp_dtype or torch.float16, enabled=amp_enabled):
                    if args.dual_head:
                        out = model.evidence_scores_and_probs(batch_images)
                        dense, rank_scores, prob_logits = out[:3]
                        distractor_logits = out[3] if len(out) == 4 else None
                    else:
                        out = model.evidence_and_scores(batch_images)
                        dense, rank_scores = out[:2]
                        prob_logits = None
                        distractor_logits = out[2] if len(out) == 3 else None
                loss = ranking_and_evidence_loss(
                    dense,
                    rank_scores,
                    batch_counts,
                    ohem_weight=args.ohem_weight,
                    neg_frame_weight=args.neg_frame_weight,
                    neg_frame_target=args.neg_frame_target,
                    reverse_size_weight=args.reverse_size_weight,
                    distractor_logits=distractor_logits,
                    distractor_counts=batch_distractors,
                    distractor_weight=args.distractor_weight,
                    distractor_neg_boost=args.distractor_neg_boost,
                    prob_logits=prob_logits,
                    prob_loss_weight=args.prob_loss_weight,
                    rank_bce_weight=args.rank_bce_weight,
                    rank_l2_weight=args.rank_l2_weight,
                )
                weight = float(b_size) / step_denom
                scaler.scale(loss * weight).backward()
                step_loss += float(loss.detach()) * weight
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            losses.append(step_loss)
        scheduler.step()

        eval_model = ema.ema if ema is not None else model
        eval_model.eval()
        row = dict(epoch=epoch, loss=float(np.mean(losses)), lr=float(optimizer.param_groups[0]['lr']))

        if val_records is not None:
            metrics = rank_metrics(val_records, score_records(eval_model, val_records, device))
            budgets = metrics['budgets']
            row.update(metrics)
            if ema is not None:
                model.eval()
                raw_metrics = rank_metrics(val_records, score_records(model, val_records, device))
                row['raw_win_rate'] = raw_metrics['pairwise_win_rate']
                row['raw_top4_cov'] = raw_metrics['budgets'][4]['pixel_coverage']
            if args.dual_head:
                _, val_prob_logits = score_records_dual(eval_model, val_records, device)
                val_probs = torch.stack(val_prob_logits).sigmoid()
                val_targets = torch.tensor(
                    [[r['tiles'][c]['crack_pixels'] > 0 for c in ORDER] for r in val_records],
                    dtype=torch.float32,
                )
                row['val_prob_metrics'] = calibration_metrics(val_probs, val_targets)
            score = (
                metrics['pairwise_win_rate'],
                budgets[4]['pixel_coverage'],
                budgets[3]['positive_camera_recall'],
                -budgets[4]['missed_positive_frames'],
            )
            if best is None or score > best:
                best = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
                if checkpoint_path is not None:
                    persist(
                        save_checkpoint,
                        checkpoint_path,
                        dict(
                            model=best_state,
                            epoch=epoch,
                            architecture=arch,
                            fit_groups=[r['group'] for r in fit_records],
                        ),
                    )
            raw_str = (
                f" raw_k4={row['raw_top4_cov']:.4f}" if 'raw_top4_cov' in row else ''
            )
            print(
                f"[{run_label}] ep={epoch:02d} loss={row['loss']:.4f} win={metrics['pairwise_win_rate']:.4f} "
                f"top3_rec={budgets[3]['positive_camera_recall']:.4f} top4_cov={budgets[4]['pixel_coverage']:.4f} "
                f"top6_rec={budgets[6]['positive_camera_recall']:.4f} miss4={budgets[4]['missed_positive_frames']}"
                f"{raw_str}",
                flush=True,
            )
        else:
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                print(f"[{run_label}] ep={epoch:02d}/{args.epochs} loss={row['loss']:.4f}", flush=True)

        history.append(row)
        if history_path is not None:
            persist(write_json, history_path, history)

    final_state = {k: v.detach().cpu().clone() for k, v in (ema.ema if ema is not None else model).state_dict().items()}
    return dict(
        final_model=ema.ema if ema is not None else model,
        final_state=final_state,
        best_state=best_state if best_state is not None else final_state,
        best_epoch=best_epoch if best_epoch is not None else args.epochs,
        history=history,
    )


def run_oof_calibration(train_records, samples_by_group, args, device):
    """Run stratified K-fold OOF training to fit Platt scaling and dynamic gating without val/test leakage."""
    folds = stratified_folds(train_records, num_folds=args.oof_folds, seed=42)
    oof_by_group = {}
    for fold_idx, val_fold in enumerate(folds):
        val_groups = {r['group'] for r in val_fold}
        fit_fold = [r for r in train_records if r['group'] not in val_groups]
        run_res = train_one_run(
            fit_fold,
            samples_by_group,
            args,
            device,
            seed=42 + fold_idx + 1,
            val_records=None,
            run_label=f'oof-{fold_idx + 1}/{args.oof_folds}',
        )
        fold_model = run_res['final_model'].eval()
        if args.dual_head:
            rank_list, prob_list = score_records_dual(fold_model, val_fold, device)
            for rec, r_s, p_l in zip(val_fold, rank_list, prob_list, strict=True):
                oof_by_group[rec['group']] = (r_s, p_l)
        else:
            rank_list = score_records(fold_model, val_fold, device)
            for rec, r_s in zip(val_fold, rank_list, strict=True):
                oof_by_group[rec['group']] = (r_s, r_s)

    rank_scores = [oof_by_group[r['group']][0] for r in train_records]
    prob_logits = [oof_by_group[r['group']][1] for r in train_records]
    targets = torch.tensor(
        [[r['tiles'][c]['crack_pixels'] > 0 for c in ORDER] for r in train_records],
        dtype=torch.float32,
    )

    if args.dual_head:
        platt = fit_platt_scaling(torch.stack(prob_logits), targets)
        probs = [torch.sigmoid(logit * platt['scale'] + platt['bias']) for logit in prob_logits]
        sweep = calibrate_dual_head_oof(train_records, rank_scores, probs)
        per_frame = [
            dict(
                group=r['group'],
                positive=bool(r['positive']),
                crack_pixels=int(r['crack_pixels']),
                tile_pixels=[int(r['tiles'][c]['crack_pixels']) for c in ORDER],
                rank_scores=[float(x) for x in r_s],
                calibrated_probs=[float(x) for x in p],
            )
            for r, r_s, p in zip(train_records, rank_scores, probs, strict=True)
        ]
        report = dict(
            num_folds=args.oof_folds,
            train_frames=len(train_records),
            folds=[[r['group'] for r in f] for f in folds],
            platt=platt,
            operating_points=dict(
                best=sweep['best'],
                gap_best=sweep.get('gap_best'),
                prob03_gap_best=sweep['prob03_gap_best'],
                prob03_plain=sweep['prob03_plain'],
            ),
            per_frame=per_frame,
            trials=sweep['trials'],
        )
        return report, rank_scores, probs

    best_legacy, trials = calibrate(train_records, rank_scores)
    return dict(num_folds=args.oof_folds, best=best_legacy, trials=trials), rank_scores, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=65)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--warmup-epochs', type=int, default=2)
    parser.add_argument('--batch-frames', type=int, default=4)
    parser.add_argument('--grad-accum', type=int, default=1)
    parser.add_argument('--ema-decay', type=float, default=0.97)
    parser.add_argument('--full-train', action='store_true')
    parser.add_argument('--oof-folds', type=int, default=0)
    parser.add_argument('--oof-report', type=Path, default=None)
    parser.add_argument('--dual-head', action='store_true')
    parser.add_argument('--no-cross-camera', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--prob-loss-weight', type=float, default=2.0)
    parser.add_argument('--rank-bce-weight', type=float, default=0.25)
    parser.add_argument('--rank-l2-weight', type=float, default=1e-3)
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
    parser.add_argument('--amp', choices=['auto', 'bf16', 'fp16', 'off'], default='auto')
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 1
        args.oof_folds = 0
    if args.oof_folds < 0 or args.oof_folds == 1:
        parser.error('--oof-folds must be 0 or >=2')
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    if args.batch_frames < 1:
        parser.error('--batch-frames must be positive')
    if args.grad_accum < 1:
        parser.error('--grad-accum must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    amp_enabled, amp_dtype, _ = resolve_amp_config(args.amp, torch.cuda.is_bf16_supported())
    args.output.mkdir(parents=True, exist_ok=False)

    configure_training(42)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    device = torch.device('cuda')
    print(
        f"[Device] {torch.cuda.get_device_name(0)} | amp={args.amp} "
        f"(enabled={amp_enabled}, dtype={amp_dtype})",
        flush=True,
    )

    records = json.loads(MANIFEST.read_text())['records']
    train = [r for r in records if r['split'] == 'train']
    val = [r for r in records if r['split'] == 'val']
    test = [r for r in records if r['split'] == 'test']

    rng = random.Random(42)
    shuffled_train = list(train)
    rng.shuffle(shuffled_train)
    legacy_calibration = [r for r in shuffled_train if r['positive']][:16] + [r for r in shuffled_train if not r['positive']][:4]

    use_full_90 = args.full_train or args.oof_folds >= 2 or args.oof_report is not None
    fit = train if use_full_90 else [r for r in shuffled_train if r not in legacy_calibration]
    if args.smoke:
        fit, val, test = fit[:2], val[:1], test[:1]
    samples_by_group = {row['group']: training_sample_with_distractors(row) for row in fit}

    oof_report = None
    if args.oof_report is not None:
        oof_report = json.loads(args.oof_report.read_text(encoding='utf-8'))
        persist(write_json, args.output / 'oof_calibration.json', oof_report)
    elif args.oof_folds >= 2:
        t0 = time.perf_counter()
        oof_report, _, _ = run_oof_calibration(train, samples_by_group, args, device)
        persist(write_json, args.output / 'oof_calibration.json', oof_report)
        print(f"[OOF] completed in {time.perf_counter() - t0:.1f}s", flush=True)
        if args.dual_head:
            print('[OOF] platt:', oof_report['platt'], flush=True)
            print('[OOF] best:', oof_report['operating_points']['best'], flush=True)
            print('[OOF] gap_best:', oof_report['operating_points'].get('gap_best'), flush=True)
            print('[OOF] prob03_gap_best:', oof_report['operating_points']['prob03_gap_best'], flush=True)

    run_res = train_one_run(
        fit,
        samples_by_group,
        args,
        device,
        seed=42,
        val_records=val,
        run_label='final',
        checkpoint_path=args.output / 'best.pt',
        history_path=args.output / 'history.json',
    )

    arch = architecture_config(args)
    operating_point = None
    gap_operating_point = None
    platt = None
    if oof_report is not None and args.dual_head:
        platt = oof_report['platt']
        operating_point = oof_report['operating_points']['best']
        gap_operating_point = oof_report['operating_points'].get('gap_best')
    elif args.dual_head:
        calibration_model = run_res['final_model'].eval()
        _, logits = score_records_dual(calibration_model, val, device)
        targets = torch.tensor([[r['tiles'][c]['crack_pixels'] > 0 for c in ORDER] for r in val], dtype=torch.float32)
        platt = fit_platt_scaling(torch.stack(logits), targets)
        operating_point = {'prob_threshold': 0.1, 'gap_threshold': 2.0, 'gap_mode': 'first', 'max_cameras': 6}
        gap_operating_point = operating_point

    for ckpt_name, state_dict, ep in (
        ('best.pt', run_res['best_state'], run_res['best_epoch']),
        ('last_ema.pt', run_res['final_state'], args.epochs),
    ):
        tmp_model = build_ranker(args, device, pretrained=False)
        tmp_model.load_state_dict(state_dict)
        if platt is not None and args.dual_head:
            tmp_model.set_prob_calibration(platt['scale'], platt['bias'])
        payload = dict(
            model={k: v.detach().cpu() for k, v in tmp_model.state_dict().items()},
            epoch=ep,
            architecture=arch,
            fit_groups=[r['group'] for r in fit],
            calibration_groups=[r['group'] for r in val] if platt is not None and oof_report is None else ([] if use_full_90 else [r['group'] for r in legacy_calibration]),
            calibration_source='oof' if oof_report is not None else ('B-val' if platt is not None else 'ranking'),
        )
        if operating_point is not None:
            payload['oof_operating_point'] = operating_point
        if gap_operating_point is not None:
            payload['oof_gap_operating_point'] = gap_operating_point
        persist(save_checkpoint, args.output / ckpt_name, payload)

    # Align primary evaluation checkpoint with OOF (last-epoch EMA weights).
    primary_ckpt = args.output / ('last_ema.pt' if use_full_90 else 'best.pt')
    model = load_model(build_ranker(args, device, pretrained=False), primary_ckpt, device)
    if args.full_train and args.oof_folds == 0 and args.oof_report is None:
        report = dict(architecture=arch, calibration_source='B-val' if args.dual_head else 'ranking',
                      val=rank_metrics(val, score_records(model, val, device)),
                      test=rank_metrics(test, score_records(model, test, device)))
        persist(write_json, args.output / 'comparison.json', report)
        return
    grid = load_model(MobileNetV3SmallGridRanker(False), ROOT / 'outputs/runs/legacy/dynamic_roi_grid_v1/best.pt', device)
    segmenter = load_model(
        MobileNetV3LargeRefineUNet(False),
        ROOT / 'outputs/runs/stage2/tack_mobilenetv3_large_refine_v1/best.pt',
        device,
    )

    candidates = [('grid', grid), ('cross_camera', model)]
    ev_ckpt = ROOT / 'outputs/runs/legacy/camera_evidence_v1/best.pt'
    if ev_ckpt.exists():
        ev_model = load_model(CameraEvidenceRanker(False), ev_ckpt, device)
        candidates.append(('evidence_v1', ev_model))

    report = {}
    for name, ranker in candidates:
        is_dual = getattr(ranker, 'dual_head', False)
        if name == 'cross_camera' and is_dual:
            cal_info = operating_point
            legacy_th = None
        elif name == 'cross_camera' and oof_report is not None:
            cal_info = oof_report['best']
            legacy_th = cal_info['threshold']
        elif name == 'cross_camera' and args.full_train:
            cal_info = {'threshold': 0.0, 'source': 'balanced_bce_zero'}
            legacy_th = 0.0
        else:
            cal_info, _ = calibrate(legacy_calibration, score_records(ranker, legacy_calibration, device))
            legacy_th = cal_info['threshold']

        latency = measure_stage1_latency(ranker, device)
        report[name] = dict(
            params=sum(p.numel() for p in ranker.parameters()),
            stage1_latency=latency,
            calibration=cal_info,
        )
        for split, rows in [('val', val), ('test', test)]:
            scores = score_records(ranker, rows, device)
            cascade = evaluate_cascade(
                rows,
                ranker,
                segmenter,
                device,
                legacy_th,
                operating_point=operating_point if is_dual else None,
                gap_operating_point=gap_operating_point if is_dual else None,
            )
            cascade_summary = {m: {k: v for k, v in res.items() if k != 'frames'} for m, res in cascade.items()}
            if is_dual:
                _, raw_prob_logits = score_records_dual(ranker, rows, device)
                cal_probs = [
                    torch.sigmoid(l * ranker.prob_scale.cpu() + ranker.prob_bias.cpu())
                    for l in raw_prob_logits
                ]
                neg_frame_max = [float(p.max()) for r, p in zip(rows, cal_probs) if not r['crack_pixels']]
            else:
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
            neg_str = f" neg_frame_max={[round(x, 3) for x in neg_mx]}" if neg_mx else ""
            print(f"  {split} win_rate={r['pairwise_win_rate']:.4f}{neg_str} budgets={r['budgets']}")
            print(f"  {split} cascade={data[split]['cascade_summary']}")


if __name__ == '__main__':
    main()
