"""Measure paired end-to-end and per-stage latency for Stage-1+2 versus direct Stage-2."""

import argparse
import json
import platform
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cascade.benchmark_camera_cascade import MANIFEST, SOURCE, _build_ranker_from_checkpoint
from scripts.stage2.benchmark_stage2 import load_segmenter
from src.cascade.camera_cascade import select_cameras
from src.core.experiment import configure_training, write_json
from src.core.tile_geometry import ORDER


STAGES = ('decode', 'h2d_preprocess', 'stage1', 'route', 'stage2', 'mask_to_cpu')
STAGE_LABELS = {
    'decode': 'Local PNG read/decode and CPU tensor construction',
    'h2d_preprocess': 'CPU to GPU transfer, float conversion, and normalization',
    'stage1': '12-camera Stage-1 inference',
    'route': 'Ranking/probability transfer to CPU and camera selection',
    'stage2': 'Selected-camera Stage-2 inference',
    'mask_to_cpu': 'Predicted mask transfer to CPU',
    'other': 'Remaining Python orchestration overhead',
}


def image_paths(record):
    return [SOURCE / '3_img' / f"{record['tiles'][camera]['key']}.png" for camera in ORDER]


def decode_tiles(payloads):
    images = []
    for payload, camera in zip(payloads, ORDER, strict=True):
        with Image.open(BytesIO(payload)) as image:
            if image.size != (512, 512):
                raise ValueError(f'Unexpected camera image size for {camera}: {image.size}')
            images.append(np.asarray(image.convert('RGB')))
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)


@torch.inference_mode()
def warmup_segmenter_batches(segmenter, payloads, max_batch, device):
    cpu_images = decode_tiles(payloads)
    images = cpu_images.to(device).float().div_(255)
    for size in range(1, max_batch + 1):
        _ = segmenter.predict_masks(images[:size]).cpu()
    torch.cuda.synchronize(device)


def distribution(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        'mean_ms': float(array.mean()),
        'p50_ms': float(np.percentile(array, 50)),
        'p95_ms': float(np.percentile(array, 95)),
        'min_ms': float(array.min()),
        'max_ms': float(array.max()),
    }


def summarize_samples(samples, repeats):
    stages = {stage: distribution([sample['stages'][stage] for sample in samples]) for stage in STAGES}
    stages['other'] = distribution([sample['stages']['other'] for sample in samples])
    stages['total'] = distribution([sample['total_ms'] for sample in samples])
    return {
        'detections': len(samples),
        'mean_selected_cameras': float(np.mean([len(sample['selected_cameras']) for sample in samples])),
        'stages': stages,
        'mean_total_fps': 1000.0 / stages['total']['mean_ms'],
        'per_repeat_mean_total_ms': [
            float(np.mean([sample['total_ms'] for sample in samples if sample['repeat'] == repeat]))
            for repeat in range(1, repeats + 1)
        ],
        'timing_samples': samples,
    }


@torch.inference_mode()
def measure_detection(rank_and_prob, segmenter, payloads, device, mode, *,
                      batch_size, operating_point, repeat, record):
    stages = {}
    torch.cuda.synchronize(device)
    started = time.perf_counter()

    point = time.perf_counter()
    cpu_images = decode_tiles(payloads)
    stages['decode'] = time.perf_counter() - point

    point = time.perf_counter()
    images = cpu_images.to(device).float().div_(255)
    torch.cuda.synchronize(device)
    stages['h2d_preprocess'] = time.perf_counter() - point

    if mode == 'cascade':
        point = time.perf_counter()
        rank_scores, probs = rank_and_prob(images.unsqueeze(0))
        torch.cuda.synchronize(device)
        stages['stage1'] = time.perf_counter() - point

        point = time.perf_counter()
        scores = rank_scores[0].cpu()
        camera_probs = probs[0].cpu()
        selected = select_cameras(
            scores,
            probs=camera_probs,
            prob_threshold=operating_point['prob_threshold'],
            gap_threshold=operating_point['gap_threshold'],
            gap_mode=operating_point.get('gap_mode', 'first'),
            max_cameras=operating_point.get('max_cameras', 6),
        )
        stages['route'] = time.perf_counter() - point
    else:
        selected = list(range(len(ORDER)))
        stages['stage1'] = 0.0
        stages['route'] = 0.0

    point = time.perf_counter()
    mask_to_cpu = 0.0
    for start in range(0, len(selected), batch_size):
        indices = selected[start:start + batch_size]
        predictions = segmenter.predict_masks(images[indices])
        torch.cuda.synchronize(device)
        copy_started = time.perf_counter()
        _ = predictions.cpu()
        mask_to_cpu += time.perf_counter() - copy_started
    stages['stage2'] = max(0.0, time.perf_counter() - point - mask_to_cpu)
    stages['mask_to_cpu'] = mask_to_cpu

    total_ms = (time.perf_counter() - started) * 1000.0
    stages = {stage: stages[stage] * 1000.0 for stage in STAGES}
    stages['other'] = max(0.0, total_ms - sum(stages.values()))
    return {
        'group': record['group'],
        'repeat': repeat,
        'mode': mode,
        'selected_cameras': selected,
        'stages': stages,
        'total_ms': total_ms,
    }


def compare_modes(mode_results):
    cascade = mode_results['cascade']['stages']
    full = mode_results['full']['stages']
    delta = {
        stage: cascade[stage]['mean_ms'] - full[stage]['mean_ms']
        for stage in (*STAGES, 'other', 'total')
    }
    saving_pct = {
        stage: 100.0 * (full[stage]['mean_ms'] - cascade[stage]['mean_ms']) / full[stage]['mean_ms']
        if full[stage]['mean_ms'] > 0.0 else None
        for stage in (*STAGES, 'other', 'total')
    }
    return {
        'mean_delta_ms_cascade_minus_full': delta,
        'mean_saving_pct': saving_pct,
        'total_speedup_full_over_cascade': full['total']['mean_ms'] / cascade['total']['mean_ms'],
        'stage2_speedup_full_over_cascade': full['stage2']['mean_ms'] / cascade['stage2']['mean_ms'],
        'selected_camera_reduction': (
            mode_results['full']['mean_selected_cameras']
            - mode_results['cascade']['mean_selected_cameras']
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranker-checkpoint', type=Path, required=True)
    parser.add_argument('--segmenter-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', choices=['val', 'test'], default=['val', 'test'])
    parser.add_argument('--prob-threshold', type=float, default=0.30)
    parser.add_argument('--gap-threshold', type=float, default=5.0)
    parser.add_argument('--gap-mode', choices=['first', 'largest'], default='first')
    parser.add_argument('--max-cameras', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    if min(args.batch_size, args.warmup, args.repeats) < 1:
        parser.error('batch-size, warmup and repeats must be positive')
    if not 0 <= args.prob_threshold <= 1:
        parser.error('prob-threshold must be in [0, 1]')
    if args.gap_threshold < 0:
        parser.error('gap-threshold must be non-negative')
    if not 1 <= args.max_cameras <= len(ORDER):
        parser.error(f'max-cameras must be in [1, {len(ORDER)}]')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')

    configure_training(42)
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    ranker_state = torch.load(args.ranker_checkpoint, map_location='cpu', weights_only=True)
    ranker = _build_ranker_from_checkpoint(ranker_state, device)
    ranker.load_state_dict(ranker_state['model'])
    segmenter, segmenter_arch, _ = load_segmenter(None, args.segmenter_checkpoint, device)

    records = json.loads(MANIFEST.read_text(encoding='utf-8'))['records']
    operating_point = {
        'prob_threshold': args.prob_threshold,
        'gap_threshold': args.gap_threshold,
        'gap_mode': args.gap_mode,
        'max_cameras': args.max_cameras,
    }
    output = {
        'protocol': 'paired-cascade-latency-v1',
        'timing_scope': (
            'PNG decode from preloaded bytes, CPU tensor construction, H2D/preprocess, Stage-1, routing, '
            'selected Stage-2, mask transfer to CPU, and Python orchestration'
        ),
        'excluded': 'Local file read and disk-cache effects, network acquisition, annotation I/O, scoring, model loading, and process startup',
        'timing_method': 'CUDA-synchronized wall clock with alternating mode order per frame and repeat',
        'ranker_checkpoint': str(args.ranker_checkpoint),
        'segmenter_checkpoint': str(args.segmenter_checkpoint),
        'segmenter_arch': segmenter_arch,
        'operating_point': operating_point,
        'batch_size': args.batch_size,
        'warmup': args.warmup,
        'repeats': args.repeats,
        'stage_labels': STAGE_LABELS,
        'environment': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(device),
            'cpu_threads': torch.get_num_threads(),
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
            'tf32_cudnn': torch.backends.cudnn.allow_tf32,
        },
        'splits': {},
    }

    modes = ('cascade', 'full')
    for split in args.splits:
        split_records = [record for record in records if record['split'] == split]
        if not split_records:
            raise ValueError(f'No frames in split: {split}')
        image_paths_by_group = {record['group']: image_paths(record) for record in split_records}
        payloads = {
            group: [path.read_bytes() for path in paths]
            for group, paths in image_paths_by_group.items()
        }
        warmup_segmenter_batches(
            segmenter, payloads[split_records[0]['group']], args.batch_size, device,
        )
        for _ in range(args.warmup):
            for mode in modes:
                measure_detection(
                    ranker.rank_and_prob, segmenter, payloads[split_records[0]['group']], device,
                    mode, batch_size=args.batch_size, operating_point=operating_point,
                    repeat=0, record=split_records[0],
                )

        samples = {mode: [] for mode in modes}
        for repeat in range(1, args.repeats + 1):
            for frame_index, record in enumerate(split_records):
                order = modes if (frame_index + repeat) % 2 == 0 else tuple(reversed(modes))
                for mode in order:
                    samples[mode].append(measure_detection(
                        ranker.rank_and_prob, segmenter, payloads[record['group']], device,
                        mode, batch_size=args.batch_size, operating_point=operating_point,
                        repeat=repeat, record=record,
                    ))
            print(f'{split}: completed repeat {repeat}/{args.repeats}', flush=True)

        mode_results = {mode: summarize_samples(samples[mode], args.repeats) for mode in modes}
        output['splits'][split] = {
            'frames': len(split_records),
            'modes': mode_results,
            'comparison': compare_modes(mode_results),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, output)
    for split, result in output['splits'].items():
        print(f'=== {split} ===')
        for mode in modes:
            total = result['modes'][mode]['stages']['total']
            print(
                f"{mode}: mean={total['mean_ms']:.2f} ms, p50={total['p50_ms']:.2f} ms, "
                f"p95={total['p95_ms']:.2f} ms, cameras={result['modes'][mode]['mean_selected_cameras']:.2f}"
            )
        comparison = result['comparison']
        print(
            f"total saving={comparison['mean_saving_pct']['total']:.1f}%, "
            f"speedup={comparison['total_speedup_full_over_cascade']:.2f}x, "
            f"stage2 saving={comparison['mean_saving_pct']['stage2']:.1f}%"
        )


if __name__ == '__main__':
    main()
