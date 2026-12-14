"""Measure frozen cascade latency in GPU-only, serial-decode, and threaded-prefetch scopes."""

import argparse
import concurrent.futures
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cascade.benchmark_camera_cascade import (
    EXTERNAL_MANIFEST, EXTERNAL_SOURCE, MANIFEST, SOURCE, V4_CHECKPOINT, V10_CHECKPOINT,
    load_manifest, load_ranker, load_segmenter_checkpoint,
)
from src.cascade.camera_cascade import select_cameras
from src.core.experiment import configure_training, write_json
from src.core.tile_geometry import ORDER

SPLITS = {
    'B-val': ('val', MANIFEST, SOURCE),
    'B-test': ('test', MANIFEST, SOURCE),
    'A': ('tunnel_a', EXTERNAL_MANIFEST, EXTERNAL_SOURCE),
    'C': ('tunnel_c', EXTERNAL_MANIFEST, EXTERNAL_SOURCE),
}
SCOPES = ('gpu_only', 'serial_decode', 'threaded_prefetch')
SHARED_STAGE2 = Path(r'D:\Desktop\Tunnel\writeparper\outputs\runs\stage2')
STAGE2_MODELS = {
    'crack_hybrid_v1': SHARED_STAGE2 / 'stage2_crack_hybrid_v1/last_ema.pt',
    'crack_hybrid_v2': SHARED_STAGE2 / 'stage2_crack_hybrid_v2/last_ema.pt',
    'crack_hybrid_v3': SHARED_STAGE2 / 'stage2_crack_hybrid_v3_oof/last_ema.pt',
    'crack_hybrid_v4': V4_CHECKPOINT,
    'refine_unet': SHARED_STAGE2 / 'tack_mobilenetv3_large_refine_v1/best.pt',
    'resnet34_unet': SHARED_STAGE2 / 'tack_resnet34_20261115_222833/best.pt',
}


def distribution(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        'mean_ms': float(array.mean()),
        'p50_ms': float(np.percentile(array, 50)),
        'p95_ms': float(np.percentile(array, 95)),
        'min_ms': float(array.min()),
        'max_ms': float(array.max()),
    }


def image_paths(record, source):
    return [source / '3_img' / f"{record['tiles'][camera]['key']}.png" for camera in ORDER]


def decode(paths):
    arrays = []
    for path in paths:
        with Image.open(path) as image:
            arrays.append(np.asarray(image.convert('RGB'), dtype=np.uint8))
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)


def select(ranker, images, operating_point):
    ranks, probs = ranker.rank_and_prob(images.unsqueeze(0))
    return select_cameras(
        ranks[0].cpu(),
        probs=probs[0].cpu(),
        prob_threshold=operating_point['prob_threshold'],
        gap_threshold=operating_point['gap_threshold'],
        gap_mode=operating_point['gap_mode'],
        max_cameras=operating_point['max_cameras'],
    )


@torch.inference_mode()
def segment(segmenter, images, selected, batch_size):
    for start in range(0, len(selected), batch_size):
        indices = selected[start:start + batch_size]
        if indices:
            masks = segmenter.predict_masks(images[indices])
            _ = masks.cpu()


@torch.inference_mode()
def warmup(ranker, segmenter, records, source, device, *, repeats, batch_size, operating_point):
    ranker_frames = [decode(image_paths(record, source)).to(device).float().div_(255) for record in records]
    frame_batches = sorted({1, len(ranker_frames)})
    for batch in frame_batches:
        ranker.rank_and_prob(torch.stack(ranker_frames[:batch]))
    segmenter_batches = sorted({1, 2, 4, 6, batch_size})
    warm_images = ranker_frames[0]
    for batch in segmenter_batches:
        selected = select(ranker, warm_images, operating_point)
        cameras = selected[:min(batch, len(selected))]
        if cameras:
            segment(segmenter, warm_images, cameras, batch)
    torch.cuda.synchronize(device)
    for _ in range(repeats):
        selected = select(ranker, warm_images, operating_point)
        segment(segmenter, warm_images, selected, batch_size)
        torch.cuda.synchronize(device)


@torch.inference_mode()
def measure(ranker, segmenter, records, source, device, scope, *, repeats, workers, batch_size, operating_point):
    totals, stage1, stage2, cameras = [], [], [], []
    for _ in range(repeats):
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers) if scope == 'threaded_prefetch' else None
        cached = {}
        if scope == 'gpu_only':
            cached = {
                record['group']: decode(image_paths(record, source)).to(device).float().div_(255)
                for record in records
            }
        future = executor.submit(decode, image_paths(records[0], source)) if executor else None
        try:
            for index, record in enumerate(records):
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                if scope == 'gpu_only':
                    images = cached[record['group']]
                elif scope == 'serial_decode':
                    images = decode(image_paths(record, source)).to(device).float().div_(255)
                else:
                    cpu_images = future.result()
                    if index + 1 < len(records):
                        future = executor.submit(decode, image_paths(records[index + 1], source))
                    images = cpu_images.to(device).float().div_(255)
                point = time.perf_counter()
                selected = select(ranker, images, operating_point)
                torch.cuda.synchronize(device)
                stage1.append((time.perf_counter() - point) * 1000)
                point = time.perf_counter()
                segment(segmenter, images, selected, batch_size)
                torch.cuda.synchronize(device)
                stage2.append((time.perf_counter() - point) * 1000)
                cameras.append(len(selected))
                totals.append((time.perf_counter() - started) * 1000)
        finally:
            if executor:
                executor.shutdown(wait=True)
    return {
        'frames': len(records),
        'samples': len(totals),
        'mean_selected_cameras': float(np.mean(cameras)),
        'total': distribution(totals),
        'stage1': distribution(stage1),
        'stage2': distribution(stage2),
    }


@torch.inference_mode()
def flops_report(ranker, device):
    from torch.utils.flop_counter import FlopCounterMode

    stage1_input = torch.rand(1, 12, 3, 256, 256, device=device)
    with FlopCounterMode(display=False) as counter:
        ranker.rank_and_prob(stage1_input)
    result = {
        'v10_12cam_256': int(counter.get_total_flops()),
        'v11_shufflenet': {
            'status': 'unavailable',
            'reason': 'current camera_ranker.py lacks shufflenet_x1_0 branch',
        },
        'stage2_models': {},
    }
    sample = decode(image_paths(load_manifest(MANIFEST)[0], SOURCE)).to(device).float().div_(255)
    for name, path in STAGE2_MODELS.items():
        model, arch, state = load_segmenter_checkpoint(path, device)
        with FlopCounterMode(display=False) as counter:
            model.predict_probs(sample[:1]) if hasattr(model, 'predict_probs') else model(sample[:1])
        for _ in range(3):
            model.predict_probs(sample[:1]) if hasattr(model, 'predict_probs') else model(sample[:1])
        torch.cuda.synchronize(device)
        times = []
        for _ in range(20):
            started = time.perf_counter()
            model.predict_probs(sample[:1]) if hasattr(model, 'predict_probs') else model(sample[:1])
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - started) * 1000)
        operating_point = state.get('oof_operating_point', {})
        result['stage2_models'][name] = {
            'architecture': arch,
            'params': sum(parameter.numel() for parameter in model.parameters()),
            'flops_single_512': int(counter.get_total_flops()),
            't2_single_512': distribution(times),
            'pixel_threshold': operating_point.get('pixel_threshold', 0.5),
            'tile_threshold': operating_point.get('tile_threshold', 0.0),
        }
        del model
        torch.cuda.empty_cache()
    result['stage2_full_frame_expected_flops'] = {
        name: int(12 * model['flops_single_512']) for name, model in result['stage2_models'].items()
    }
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', choices=tuple(SPLITS), default=tuple(SPLITS))
    parser.add_argument('--scopes', nargs='+', choices=SCOPES, default=SCOPES)
    parser.add_argument('--prob-threshold', type=float, default=0.30)
    parser.add_argument('--gap-threshold', type=float, default=5.0)
    parser.add_argument('--gap-mode', choices=['first', 'largest'], default='first')
    parser.add_argument('--max-cameras', type=int, default=6)
    parser.add_argument('--decode-workers', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--skip-flops', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    if min(args.decode_workers, args.batch_size, args.repeats) < 1:
        parser.error('decode-workers, batch-size, and repeats must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')

    configure_training(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    ranker, _ = load_ranker(V10_CHECKPOINT, device)
    segmenter, arch, _ = load_segmenter_checkpoint(V4_CHECKPOINT, device)
    operating_point = {
        'prob_threshold': args.prob_threshold,
        'gap_threshold': args.gap_threshold,
        'gap_mode': args.gap_mode,
        'max_cameras': args.max_cameras,
    }
    warmup_records = [row for row in load_manifest(MANIFEST) if row['split'] == 'val'][:2]
    warmup(ranker, segmenter, warmup_records, SOURCE, device, repeats=max(args.repeats, 2),
           batch_size=args.batch_size, operating_point=operating_point)
    torch.cuda.empty_cache()
    output = {
        'protocol': 'P0-5 latency and FLOPs',
        'warmup': {'ranker_frame_batch_sizes': sorted({1, len(warmup_records)}),
                   'segmenter_batch_sizes': sorted({1, 2, 4, 6, args.batch_size}),
                   'full_route_iterations': max(args.repeats, 2), 'cuda_synchronized': True},
        'environment': {
            'python': platform.python_version(),
            'gpu': torch.cuda.get_device_name(device),
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'precision': 'eager FP32',
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
            'tf32_cudnn': torch.backends.cudnn.allow_tf32,
        },
        'operating_point': operating_point,
        'stage2_architecture': arch,
        'timing_method': 'CUDA-synchronized wall clock; GPU-only excludes PNG decode and transfer; serial decode and threaded prefetch include them; t2 is a single 512x512 tile',
        'decode_workers': args.decode_workers,
        'batch_size': args.batch_size,
        'repeats': args.repeats,
        'scopes': {},
        'flops': {},
    }
    for label in args.splits:
        split, manifest, source = SPLITS[label]
        records = [record for record in load_manifest(manifest) if record['split'] == split]
        output['scopes'][label] = {}
        for scope in args.scopes:
            print(label, scope, flush=True)
            output['scopes'][label][scope] = measure(
                ranker, segmenter, records, source, device, scope,
                repeats=args.repeats, workers=args.decode_workers,
                batch_size=args.batch_size, operating_point=operating_point,
            )
            torch.cuda.empty_cache()
    if not args.skip_flops:
        output['flops'] = flops_report(ranker, device)
        t1 = output['scopes']['B-val']['gpu_only']['stage1']['p50_ms']
        t2 = output['flops']['stage2_models']['crack_hybrid_v4']['t2_single_512']['p50_ms']
        output['compute_condition'] = {'formula': 't1 < (12 - k_bar) * t2', 't1_ms': t1,
                                     't1_mean_ms': output['scopes']['B-val']['gpu_only']['stage1']['mean_ms'],
                                     't2_ms': t2,
                                     't2_mean_ms': output['flops']['stage2_models']['crack_hybrid_v4']['t2_single_512']['mean_ms'],
                                     'domains': {}}
        for label in args.splits:
            k_bar = output['scopes'][label]['gpu_only']['mean_selected_cameras']
            output['compute_condition']['domains'][label] = {
                'k_bar': k_bar,
                'right_hand_ms': (12 - k_bar) * t2,
                'met': t1 < (12 - k_bar) * t2,
                'marginal_ratio': (12 - k_bar) * t2 / t1,
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, output)
    print(args.output)


if __name__ == '__main__':
    main()
