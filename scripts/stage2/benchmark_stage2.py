"""Standalone Stage-2 evaluation: size/distractor breakdown, latency, and export consistency."""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.stage2.crack_segmenter import CrackHybridUNet
from src.core.dataset import CrackDataset
from src.core.experiment import configure_training, write_json
from src.stage2.mobilenet_unet import MobileNetV3LargeRefineUNet


def load_segmenter(arch, checkpoint_path, device):
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    resolved_arch = arch or state.get('architecture') or 'refine_unet'
    if resolved_arch == 'crack_hybrid':
        model = CrackHybridUNet(pretrained=False)
    elif resolved_arch == 'refine_unet':
        model = MobileNetV3LargeRefineUNet(pretrained=False)
    else:
        raise ValueError(f'Unsupported arch: {resolved_arch}')
    model.load_state_dict(state['model'])
    return model.to(device).eval(), resolved_arch, state


@torch.inference_mode()
def evaluate_detailed(model, dataset, device, *, use_calibrated=True):
    buckets = {
        'all': {'tp': 0, 'fp': 0, 'fn': 0},
        'pos_1_300': {'tp': 0, 'fp': 0, 'fn': 0, 'tiles': 0},
        'pos_301_1000': {'tp': 0, 'fp': 0, 'fn': 0, 'tiles': 0},
        'pos_gt_1000': {'tp': 0, 'fp': 0, 'fn': 0, 'tiles': 0},
    }
    neg_pure0_tot = neg_pure0_fp = neg_pure0_fp_px = 0
    neg_dist_tot = neg_dist_fp = neg_dist_fp_px = 0
    neg_fp_on_160 = neg_fp_on_200 = neg_fp_on_0 = 0

    for idx in range(len(dataset)):
        x, y, dist, _ = dataset[idx]
        xb = x[None].to(device)
        if use_calibrated and hasattr(model, 'predict_masks'):
            pred = model.predict_masks(xb)[0].cpu().numpy()
        else:
            pred = (model(xb)[0, 0].float().sigmoid().cpu().numpy() >= 0.5)
        gt = (y[0].numpy() > 0.5)
        water = (dist[0].numpy() > 0.5)
        leach = (dist[1].numpy() > 0.5)
        tp = int((pred & gt).sum())
        fp = int((pred & ~gt).sum())
        fn = int((~pred & gt).sum())
        buckets['all']['tp'] += tp
        buckets['all']['fp'] += fp
        buckets['all']['fn'] += fn
        if gt.any():
            px = int(gt.sum())
            b = 'pos_1_300' if px <= 300 else ('pos_301_1000' if px <= 1000 else 'pos_gt_1000')
            buckets[b]['tp'] += tp
            buckets[b]['fp'] += fp
            buckets[b]['fn'] += fn
            buckets[b]['tiles'] += 1
        else:
            has_d = bool(water.any() or leach.any())
            if has_d:
                neg_dist_tot += 1
                neg_dist_fp_px += fp
                if fp > 0:
                    neg_dist_fp += 1
            else:
                neg_pure0_tot += 1
                neg_pure0_fp_px += fp
                if fp > 0:
                    neg_pure0_fp += 1
            neg_fp_on_160 += int((pred & water).sum())
            neg_fp_on_200 += int((pred & leach).sum())
            neg_fp_on_0 += int((pred & ~(water | leach)).sum())

    summary = {}
    for name, c in buckets.items():
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        row = {
            'dice': 2 * tp / max(2 * tp + fp + fn, 1),
            'iou': tp / max(tp + fp + fn, 1),
            'precision': tp / max(tp + fp, 1),
            'recall': tp / max(tp + fn, 1),
            'tp': tp, 'fp': fp, 'fn': fn,
        }
        if 'tiles' in c:
            row['tiles'] = c['tiles']
        summary[name] = row
    neg_tot = neg_pure0_tot + neg_dist_tot
    neg_fp = neg_pure0_fp + neg_dist_fp
    summary['negative'] = {
        'tiles': neg_tot,
        'fp_tiles': neg_fp,
        'image_fp_rate': neg_fp / max(neg_tot, 1),
        'pure0_fp_tiles': neg_pure0_fp,
        'pure0_tiles': neg_pure0_tot,
        'pure0_image_fp_rate': neg_pure0_fp / max(neg_pure0_tot, 1),
        'pure0_fp_px': neg_pure0_fp_px,
        'dist_fp_tiles': neg_dist_fp,
        'dist_tiles': neg_dist_tot,
        'dist_image_fp_rate': neg_dist_fp / max(neg_dist_tot, 1),
        'dist_fp_px': neg_dist_fp_px,
        'fp_on_0': neg_fp_on_0,
        'fp_on_160': neg_fp_on_160,
        'fp_on_200': neg_fp_on_200,
    }
    return summary


@torch.inference_mode()
def benchmark_latency_and_export(model, dataset, device, batch_sizes=(1, 2, 6, 12), warmup=10, repeats=40):
    samples = torch.stack([dataset[i][0] for i in range(max(batch_sizes))]).to(device)
    latency = {}
    for bs in batch_sizes:
        xb = samples[:bs]
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            _ = model(xb)
        torch.cuda.synchronize(device)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = model(xb)
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        latency[f'bs_{bs}_fp32'] = {
            'mean_ms': float(np.mean(times)),
            'p95_ms': float(np.percentile(times, 95)),
            'peak_mem_mb': float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)),
        }

    # Check BF16 consistency on batch=2 real tiles
    xb2 = samples[:2]
    ref = model(xb2).float()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        bf16_out = model(xb2).float()
    bf16_diff = float((ref - bf16_out).abs().max().item())
    bf16_mask_match = float(((ref.sigmoid() >= 0.5) == (bf16_out.sigmoid() >= 0.5)).float().mean().item())

    # Check TorchScript trace save/reload consistency across batch=1 and batch=2
    traced = torch.jit.trace(model, xb2)
    with tempfile.TemporaryDirectory() as tmp:
        ts_path = Path(tmp) / 'model.ts'
        torch.jit.save(traced, str(ts_path))
        reloaded = torch.jit.load(str(ts_path), map_location=device).eval()
        ts_diffs = {}
        for bs in (1, 2, 6):
            xb = samples[:bs]
            e_out = model(xb)
            t_out = reloaded(xb)
            ts_diffs[f'bs_{bs}'] = {
                'max_abs_diff': float((e_out - t_out).abs().max().item()),
                'mask_match': float(((e_out.sigmoid() >= 0.5) == (t_out.sigmoid() >= 0.5)).float().mean().item()),
                'finite': bool(torch.isfinite(t_out).all().item()),
            }

    return {
        'latency': latency,
        'bf16': {'max_abs_diff': bf16_diff, 'mask_match': bf16_mask_match},
        'torchscript': ts_diffs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--arch', choices=['crack_hybrid', 'refine_unet'], default=None)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-calibrated', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    configure_training(42)
    device = torch.device('cuda')
    model, resolved_arch, _ = load_segmenter(args.arch, args.checkpoint, device)

    root = ROOT / 'data/TACK_Tunnel_Data'
    split_root = ROOT / 'data/processed/TACK_Tunnel_B'
    val_ds = CrackDataset(root, split_root, 'val', augment=False, return_aux_masks=True, preload=True)
    test_ds = CrackDataset(root, split_root, 'test', augment=False, return_aux_masks=True, preload=True)

    report = {
        'checkpoint': str(args.checkpoint),
        'arch': resolved_arch,
        'params': sum(p.numel() for p in model.parameters()),
        'val_plain_05': evaluate_detailed(model, val_ds, device, use_calibrated=False),
        'test_plain_05': evaluate_detailed(model, test_ds, device, use_calibrated=False),
        'export_and_latency': benchmark_latency_and_export(model, val_ds, device),
    }
    if not args.no_calibrated and hasattr(model, 'predict_masks'):
        report['val_calibrated'] = evaluate_detailed(model, val_ds, device, use_calibrated=True)
        report['test_calibrated'] = evaluate_detailed(model, test_ds, device, use_calibrated=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'export_and_latency'}, indent=2))
    print('export_and_latency:', json.dumps(report['export_and_latency'], indent=2))


if __name__ == '__main__':
    main()
