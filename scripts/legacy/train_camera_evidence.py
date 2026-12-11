"""Train the 12-camera selector and compare its routing with the original grid."""

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.cascade.benchmark_camera_cascade import MANIFEST, SOURCE, calibrate, evaluate, load_frame
from scripts.legacy.train_dynamic_windows import persist
from src.legacy.camera_evidence import CameraEvidenceRanker
from src.legacy.dynamic_roi import MobileNetV3SmallGridRanker
from src.core.experiment import configure_training, save_checkpoint, write_json
from src.stage2.mobilenet_unet import MobileNetV3LargeRefineUNet
from src.core.tile_geometry import ORDER

ROOT = Path(__file__).resolve().parents[2]


def training_sample(record):
    images = (load_frame(record, 'cpu') * 255).round().to(torch.uint8)
    counts = []
    for camera in ORDER:
        with Image.open(SOURCE / '3_mask' / f"{record['group']}_fuse_{camera}_1band.png") as mask:
            counts.append((np.array(mask) == 40).reshape(128, 4, 128, 4).sum((1, 3), dtype=np.uint8))
    return images, torch.from_numpy(np.stack(counts))


def training_loss(dense, scores, counts):
    positive = counts > 0
    presence, density = dense.unbind(1)
    bce = F.binary_cross_entropy_with_logits(presence, positive.float(), reduction='none')
    local = bce[~positive].mean() + (bce * positive).sum() / positive.sum().clamp_min(1)
    local += 0.5 * (F.smooth_l1_loss(density, counts.log1p(), reduction='none') *
                    positive).sum() / positive.sum().clamp_min(1)
    camera_positive = positive.flatten(1).any(1)
    camera_bce = F.binary_cross_entropy_with_logits(scores, camera_positive.float(), reduction='none')
    camera_loss = ((camera_bce * camera_positive).sum() / camera_positive.sum().clamp_min(1)
                   + (camera_bce * ~camera_positive).sum() / (~camera_positive).sum().clamp_min(1))
    positives = scores[camera_positive]
    negatives = scores[~camera_positive]
    if positives.numel() and negatives.numel():
        hardest = negatives.topk(min(3, negatives.numel())).values
        camera_loss += F.softplus(1 + hardest[None, :] - positives[:, None]).mean()
    return local + camera_loss


@torch.inference_mode()
def score_records(model, records, device):
    return [model(load_frame(row, device).unsqueeze(0))[0].cpu() for row in records]


def rank_metrics(records, scores):
    pixels = np.array([[row['tiles'][camera]['crack_pixels'] for camera in ORDER] for row in records])
    values = torch.stack(scores).numpy()
    ranked = np.take_along_axis(pixels, np.argsort(-values, axis=1, kind='stable'), axis=1)
    differences = np.concatenate([(s[p > 0, None] - s[p == 0]).ravel()
                                  for s, p in zip(values, pixels, strict=True)])
    result = {'pairwise_win_rate': float(np.mean((differences > 0) + 0.5 * (differences == 0))),
              'pair_count': len(differences), 'budgets': {}}
    for k in (1, 2, 3, 4, 6):
        selected = ranked[:, :k]
        oracle = np.sort(pixels, axis=1)[:, -k:]
        result['budgets'][k] = dict(positive_camera_recall=float((selected > 0).sum() / (pixels > 0).sum()),
                                    pixel_coverage=float(selected.sum() / pixels.sum()),
                                    oracle_pixel_coverage=float(oracle.sum() / pixels.sum()),
                                    random_expected_coverage=k / len(ORDER),
                                    missed_positive_frames=int(((selected.sum(1) == 0) & (pixels.sum(1) > 0)).sum()))
    return result


def load_model(model, path, device):
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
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
    fit = [r for r in train if r not in calibration]
    training = [training_sample(row) for row in fit]
    model = CameraEvidenceRanker(pretrained=True).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00005)
    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(training)
        model.train()
        losses = []
        for images, counts in training:
            if rng.random() < .5:
                images, counts = images.flip(-1), counts.flip(-1)
            images = images.to(device).float().div_(255).contiguous(memory_format=torch.channels_last)
            counts = counts.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                dense, scores = model.evidence_and_scores(images.unsqueeze(0))
            loss = training_loss(dense, scores[0], counts)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        model.eval()
        metrics = rank_metrics(val, score_records(model, val, device))
        budgets = metrics['budgets']
        quality = float(np.mean([budgets[k]['positive_camera_recall'] for k in (2, 3, 4)]))
        score = (quality, metrics['pairwise_win_rate'], budgets[3]['pixel_coverage'])
        if best is None or score > best:
            best = score
            persist(save_checkpoint, args.output / 'best.pt', dict(model=model.state_dict(), epoch=epoch,
                    fit_groups=[row['group'] for row in fit], calibration_groups=[row['group'] for row in calibration]))
        row = dict(epoch=epoch, loss=float(np.mean(losses)), **metrics)
        history.append(row)
        persist(write_json, args.output / 'history.json', history)
        print(epoch, round(row['loss'], 4), round(quality, 4), metrics['pairwise_win_rate'], budgets[3], flush=True)

    model = load_model(model, args.output / 'best.pt', device)
    grid = load_model(MobileNetV3SmallGridRanker(False), ROOT / 'outputs/runs/legacy/dynamic_roi_grid_v1/best.pt', device)
    segmenter = load_model(MobileNetV3LargeRefineUNet(False),
                           ROOT / 'outputs/runs/stage2/tack_mobilenetv3_large_refine_v1/best.pt', device)
    report = {}
    for name, ranker in [('grid', grid), ('evidence', model)]:
        operating_point, sweep = calibrate(calibration, score_records(ranker, calibration, device))
        report[name] = dict(calibration=operating_point, calibration_sweep=sweep)
        for split, rows in [('val', val), ('test', test)]:
            scores = score_records(ranker, rows, device)
            report[name][split] = dict(ranking=rank_metrics(rows, scores),
                scores=[dict(group=row['group'], logits=logits.tolist())
                        for row, logits in zip(rows, scores, strict=True)],
                cascade=evaluate(rows, ranker, segmenter, device, operating_point['threshold']))
    persist(write_json, args.output / 'comparison.json', report)


if __name__ == '__main__':
    main()
