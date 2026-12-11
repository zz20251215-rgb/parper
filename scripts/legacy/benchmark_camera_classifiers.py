"""Compare frozen camera classifiers with grid top-six on the same original images."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.cascade.benchmark_camera_cascade import MANIFEST, ROOT, SOURCE, coverage_row, load_frame, summarize
from scripts.legacy.train_camera_classifier import counts, partitions, quality
from src.cascade.camera_cascade import segment_cameras
from src.legacy.camera_classifier import CameraClassifier
from src.legacy.dynamic_roi import MobileNetV3SmallGridRanker
from src.core.experiment import configure_training, write_json
from src.stage2.mobilenet_unet import MobileNetV3LargeRefineUNet
from src.core.tile_geometry import ORDER


def load_weights(model, path, device):
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    return model.to(device).eval()


def timed(device, run):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = run()
    torch.cuda.synchronize(device)
    return value, (time.perf_counter() - start) * 1000


def timings(values):
    return {'mean_ms': float(np.mean(values)), 'p95_ms': float(np.percentile(values, 95))}


def paired_recall(rows, baseline):
    truth = np.array([row['crack_pixels'] for row in rows])
    differences = np.array([row['tp'] - ref['tp'] for row, ref in zip(rows, baseline, strict=True)])
    indices = np.random.default_rng(42).integers(len(rows), size=(10000, len(rows)))
    totals = truth[indices].sum(1)
    present = totals > 0
    distribution = differences[indices].sum(1)[present] / totals[present]
    return {'delta': float(differences.sum() / truth.sum()),
            'bootstrap_95': np.percentile(distribution, [2.5, 97.5]).tolist()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, nargs='+', required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    configure_training(42)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    device = torch.device('cuda')
    records = partitions(json.loads(MANIFEST.read_text())['records'])[args.split]
    pixels = counts(records)
    grid = load_weights(MobileNetV3SmallGridRanker(False), ROOT / 'outputs/runs/legacy/dynamic_roi_grid_v1/best.pt', device)
    segmenter = load_weights(MobileNetV3LargeRefineUNet(False),
                             ROOT / 'outputs/runs/stage2/tack_mobilenetv3_large_refine_v1/best.pt', device)
    variants = {'grid_top6': (grid, {'topk': 6}), 'full': (None, {})}
    metadata = {}
    for path in args.checkpoint:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['groups'][args.split] != [r['group'] for r in records]:
            raise ValueError(f'Evaluation split differs from checkpoint: {path}')
        model = CameraClassifier(checkpoint['architecture'], checkpoint['size']).to(
            device, memory_format=torch.channels_last).eval()
        model.load_state_dict(checkpoint['model'])
        name = path.parent.name + '_' + path.stem
        metadata[name] = dict(checkpoint=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              parameters=sum(p.numel() for p in model.parameters()),
                              checkpoint_bytes=path.stat().st_size, epoch=checkpoint['epoch'])
        for target, threshold in checkpoint['thresholds'].items():
            variants[name + '_r' + target] = (model, {'threshold': threshold})

    def run(record, model, options):
        images = load_frame(record, device)
        return segment_cameras(images, model, segmenter, **options)

    names = list(variants)
    rows = {name: [] for name in names}
    elapsed = {name: [] for name in names}
    for model, options in variants.values():
        for _ in range(3):
            run(records[0], model, options)
    for repeat in range(3):
        for i, record in enumerate(records):
            roll = (i + repeat) % len(names)
            if repeat == 0:
                truth = {}
                for camera in ORDER:
                    with Image.open(SOURCE / '3_mask' / f"{record['group']}_fuse_{camera}_1band.png") as mask:
                        truth[camera] = torch.from_numpy(np.array(mask) == 40)
            for name in names[roll:] + names[:roll]:
                model, options = variants[name]
                masks, duration = timed(device, lambda: run(record, model, options))
                elapsed[name].append(duration)
                if repeat == 0:
                    row = coverage_row(record, masks)
                    row['tp'] = sum(int((mask & truth[camera]).sum()) for camera, mask in masks.items())
                    row['fp'] = sum(int((mask & ~truth[camera]).sum()) for camera, mask in masks.items())
                    rows[name].append(row)
        print(f'{args.split} repeat {repeat + 1}/3', flush=True)

    resident_images = [load_frame(record, device).unsqueeze(0) for record in records]
    stage1 = {}
    for name, (model, _) in variants.items():
        key = name.rsplit('_r', 1)[0]
        if model is None or key in stage1:
            continue
        torch.cuda.synchronize(device)
        starting = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        durations = [timed(device, lambda: model(image))[1] for image in resident_images * 3]
        stage1[key] = dict(**timings(durations),
                           peak_extra_cuda_bytes=torch.cuda.max_memory_allocated(device) - starting)

    results = {}
    for name, frames in rows.items():
        selected = np.array([[camera in row['cameras'] for camera in ORDER] for row in frames])
        results[name] = dict(**summarize(frames), **timings(elapsed[name]),
                             negative_fp_pixels=sum(row['fp'] for row in frames if not row['crack_pixels']),
                             routing=quality(selected, pixels, True),
                             paired_recall=paired_recall(frames, rows['grid_top6']), frames=frames,
                             timing_samples_ms=elapsed[name])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(split=args.split, repeats=3, warmup=3, stage1=stage1,
                                 checkpoints=metadata, variants=results,
                                 environment=dict(gpu=torch.cuda.get_device_name(device),
                                                  torch=torch.__version__, cudnn_benchmark=False,
                                                  precision='eager FP32 with TF32')))


if __name__ == '__main__':
    main()
