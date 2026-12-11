"""Compare fixed and movable original-resolution windows with a frozen segmenter."""

import argparse
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.legacy.benchmark_roi_cascade import predict_frame, sha256
from src.legacy import dynamic_windows as windows
from src.legacy.dynamic_roi import MobileNetV3SmallGridRanker
from src.core.experiment import configure_training, write_json
from src.stage2.mobilenet_unet import MobileNetV3LargeRefineUNet
from src.core.tile_geometry import ORDER


def load_weights(model, path, device):
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model'])
    return model.to(device).eval()


@torch.inference_mode()
def predict_windows(path, evidence, segmenter, policy, batch_size, device):
    with Image.open(path) as source:
        if source.size != (2048, 1536):
            raise ValueError(f'Expected 2048x1536, got {source.size}')
        rgb = np.array(source.convert('RGB'))
    image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    mass = windows.evidence_mass(evidence(image))[0]
    selected, fallback = windows.select_policy(mass, policy)
    prediction = np.zeros(rgb.shape[:2], dtype=bool)
    size = windows.WINDOW
    for start in range(0, len(selected), batch_size):
        coords = selected[start:start + batch_size]
        crops = torch.cat([image[:, :, y:y+size, x:x+size] for x, y in coords])
        masks = (segmenter(crops.float().div(255))[:, 0].sigmoid() >= 0.5).cpu().numpy()
        for (x, y), mask in zip(coords, masks):
            # Thresholding max probability equals the union of thresholded masks.
            prediction[y:y+size, x:x+size] |= mask
    return prediction, selected, fallback


def frame_metrics(group, truth, prediction, selected, fallback):
    size = windows.WINDOW
    covered = np.zeros_like(truth)
    new_pixels = []
    empty = 0
    for x, y in selected:
        region = np.s_[y:y+size, x:x+size]
        crack = truth[region]
        empty += int(not crack.any())
        new_pixels.append(int((crack & ~covered[region]).sum()))
        covered[region] = True
    tp = int((truth & prediction).sum())
    total = int(truth.sum())
    predicted = int(prediction.sum())
    return dict(group=group, selected_xy=selected, fallback=fallback, windows=len(selected),
                crack_pixels=total, candidate_crack_pixels=sum(new_pixels), new_crack_pixels=new_pixels,
                empty_windows=empty, duplicate_area_px=len(selected)*size*size-int(covered.sum()),
                tp=tp, fp=predicted-tp, fn=total-tp)


def summarize(rows, timings):
    tp, fp, fn = (sum(row[key] for row in rows) for key in ('tp', 'fp', 'fn'))
    positives = [r for r in rows if r['crack_pixels']]
    negatives = [r for r in rows if not r['crack_pixels']]
    coverage = [r['candidate_crack_pixels'] / r['crack_pixels'] for r in positives]
    costs = [r['windows'] for r in rows]
    times = [r['seconds'] for r in timings]
    calls = sum(costs)
    return dict(frames=rows, timing_samples=timings, totals=dict(tp=tp, fp=fp, fn=fn),
                dice=2*tp/max(2*tp+fp+fn, 1), recall=tp/max(tp+fn, 1),
                precision=tp/max(tp+fp, 1), iou=tp/max(tp+fp+fn, 1),
                candidate_pixel_coverage=sum(r['candidate_crack_pixels'] for r in rows)/max(tp+fn, 1),
                positive_frames=len(positives), macro_positive_coverage=float(np.mean(coverage)) if coverage else None,
                worst_positive_coverage=min(coverage, default=None), missed_positive_frames=coverage.count(0),
                positive_frames_at_95pct=sum(v >= 0.95 for v in coverage),
                negative_frames=len(negatives), negative_fp_frames=sum(r['fp'] > 0 for r in negatives),
                negative_fp_pixels=sum(r['fp'] for r in negatives),
                empty_window_rate=sum(r['empty_windows'] for r in rows)/calls if calls else None,
                duplicate_area_fraction=sum(r['duplicate_area_px'] for r in rows)/(calls*windows.WINDOW**2) if calls else None,
                window_histogram=dict(sorted(Counter(costs).items())), mean_windows=float(np.mean(costs)),
                p95_windows=float(np.percentile(costs, 95)),
                mean_windows_positive=sum(r['windows'] for r in positives)/len(positives) if positives else None,
                mean_windows_negative=sum(r['windows'] for r in negatives)/len(negatives) if negatives else None,
                fallback_rate=sum(r['fallback'] for r in rows)/len(rows),
                mean_end_to_end_seconds=float(np.mean(times)), p95_end_to_end_seconds=float(np.percentile(times, 95)))


def paired_recall(rows, baseline):
    if [row['group'] for row in rows] != [row['group'] for row in baseline]:
        raise ValueError('Paired frames must match in order')
    truth = np.array([row['crack_pixels'] for row in rows])
    tp_delta = np.array([row['tp'] - reference['tp']
                         for row, reference in zip(rows, baseline, strict=True)])
    groups = np.random.default_rng(42).integers(0, len(rows), size=(10000, len(rows)))
    denominator = truth[groups].sum(1)
    nonempty = denominator > 0
    intervals = (np.percentile(tp_delta[groups].sum(1)[nonempty] / denominator[nonempty],
                               [2.5, 97.5]).tolist() if nonempty.any() else None)
    return dict(delta=float(tp_delta.sum() / truth.sum()) if truth.any() else None,
                bootstrap_95=intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--policies', type=Path, required=True)
    parser.add_argument('--ranker', type=Path, default=ROOT / 'outputs/runs/legacy/dynamic_roi_grid_v1/best.pt')
    parser.add_argument('--segmenter', type=Path, default=ROOT / 'outputs/runs/stage2/tack_mobilenetv3_large_refine_v1/best.pt')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--frame-root', type=Path,
                        default=ROOT / 'data/processed/TACK_Tunnel_B/full_frames')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup, args.repeats, args.batch_size) < 1:
        parser.error('warmup, repeats and batch-size must be positive')
    if args.output.exists():
        raise FileExistsError(args.output)
    calibration = json.loads(args.policies.read_text(encoding='utf-8'))
    policies = {'grid_top6': {'mode': 'grid'}, 'full': {'mode': 'full'}}
    for mode in ('fixed', 'shifted'):
        for count in (2, 3, 4, 6):
            policies[f'{mode}_k{count}'] = {'mode': mode, 'count': count}
    for mode in ('dynamic', 'threshold'):
        if calibration[mode]['mode'] != mode:
            raise ValueError(f'Mismatched calibrated {mode} policy')
        policies[mode] = calibration[mode]

    frame_root = args.frame_root
    manifest_path = frame_root / 'manifest.json'
    records = [r for r in json.loads(manifest_path.read_text())['records'] if r['split'] == args.split]
    if not records:
        raise ValueError(f'Empty split {args.split}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    configure_training(42)
    # Variable frame budgets change the segmenter's batch shape during measurement.
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    checkpoint_hash = sha256(args.checkpoint)
    if calibration['checkpoint_sha256'] != checkpoint_hash:
        raise ValueError('Calibration belongs to a different checkpoint')
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    evidence = windows.CrackEvidence(context=checkpoint.get('context', False))
    evidence.load_state_dict(checkpoint['model'])
    evidence.to(device).eval()
    grid = load_weights(MobileNetV3SmallGridRanker(False), args.ranker, device)
    segmenter = load_weights(MobileNetV3LargeRefineUNet(False), args.segmenter, device)
    tile_xy = dict(zip(ORDER, windows.FIXED))

    def predict(path, policy):
        if policy['mode'] in ('full', 'grid'):
            ranker = grid if policy['mode'] == 'grid' else None
            mask, tiles = predict_frame(path, ranker, segmenter, 6, args.batch_size, device)
            return mask, [tile_xy[tile] for tile in tiles], False
        return predict_windows(path, evidence, segmenter, policy, args.batch_size, device)

    rows = {name: [] for name in policies}
    timings = {name: [] for name in policies}
    names = list(policies)
    for name in names:
        for _ in range(args.warmup):
            predict(frame_root / records[0]['image'], policies[name])
    for repeat in range(args.repeats):
        # Rotate the paired execution order to distribute cache and clock effects.
        for i, record in enumerate(records):
            shift = (i + repeat) % len(names)
            if repeat == 0:
                with Image.open(frame_root / record['mask']) as mask:
                    values = np.asarray(mask)
                    if values.shape != (1536, 2048):
                        raise ValueError(f"Invalid mask shape for {record['group']}: {values.shape}")
                    truth = values == 40
            for name in names[shift:] + names[:shift]:
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                pred, selected, fallback = predict(frame_root / record['image'], policies[name])
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                timings[name].append(dict(group=record['group'], repeat=repeat+1, seconds=elapsed))
                if repeat == 0:
                    rows[name].append(frame_metrics(record['group'], truth, pred, selected, fallback))
        print(f'Completed repeat {repeat+1}/{args.repeats} on {len(records)} frames', flush=True)

    variants = {name: summarize(rows[name], timings[name]) for name in names}
    for name in names:
        variants[name]['paired_recall_vs_grid_top6'] = paired_recall(rows[name], rows['grid_top6'])
    report = dict(protocol='paired-dynamic-windows-v1', split=args.split, warmup=args.warmup,
                  repeats=args.repeats, batch_size=args.batch_size, policies=policies,
                  checkpoint_sha256=checkpoint_hash, segmenter_sha256=sha256(args.segmenter),
                  ranker_sha256=sha256(args.ranker), manifest_sha256=sha256(manifest_path),
                  policies_sha256=sha256(args.policies), window_size=windows.WINDOW,
                  coordinate_convention='original pixel (x, y) at top left',
                  timing_scope='decode, input preparation and transfer, first-stage inference and policy, segmenter and CPU reconstruction',
                  environment=dict(python=platform.python_version(), torch=torch.__version__,
                                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                                   cpu_threads=torch.get_num_threads(), cudnn_benchmark=False,
                                   precision='eager FP32, TF32 allowed'),
                  variants=variants)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    for name, metrics in variants.items():
        print(f"{name}: windows={metrics['mean_windows']:.2f}, coverage={metrics['candidate_pixel_coverage']:.4f}, "
              f"recall={metrics['recall']:.4f}, latency={1000*metrics['mean_end_to_end_seconds']:.1f} ms")


if __name__ == '__main__':
    main()
