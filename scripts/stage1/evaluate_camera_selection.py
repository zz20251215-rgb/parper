"""Evaluate a frozen camera classifier under the five-camera, one-error rule."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.cascade.benchmark_camera_cascade import MANIFEST, ROOT, load_frame
from scripts.legacy.train_camera_classifier import counts, partitions
from src.cascade.camera_cascade import bounded_camera_mask, select_cameras
from src.legacy.camera_classifier import CameraClassifier
from src.core.experiment import configure_training, write_json
from src.core.tile_geometry import ORDER


MAX_CAMERAS = 5
ALLOWED_ERRORS = 1
TIMING_REPEATS = 3
WATER_STATS = ROOT / 'outputs/reports/data_audit/tack_dataset_validation/samples.csv'


def selected_cameras(scores, threshold):
    """Select the highest-scoring eligible cameras, with ties in input order."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != len(ORDER) or not np.isfinite(scores).all():
        raise ValueError('Expected a matrix of 12 finite camera scores per frame')
    return bounded_camera_mask(torch.from_numpy(scores), threshold, MAX_CAMERAS).numpy()


def selection_metrics(selected, truth):
    true_positives = (selected & truth).sum(axis=1)
    false_positives = (selected & ~truth).sum(axis=1)
    false_negatives = (truth & ~selected).sum(axis=1)
    passing = false_positives + false_negatives <= ALLOWED_ERRORS
    positive_frames = truth.any(axis=1)
    frame_misses = positive_frames & (true_positives == 0)
    num_positives = int(truth.sum())
    return dict(
        frames=int(len(truth)),
        passing_frames=int(passing.sum()),
        frame_pass_rate=float(passing.mean()),
        fully_missed_positive_frames=int(frame_misses.sum()),
        positive_frames=int(positive_frames.sum()),
        true_positives=int(true_positives.sum()),
        false_positives=int(false_positives.sum()),
        false_negatives=int(false_negatives.sum()),
        positive_cameras=num_positives,
        positive_camera_recall=float(true_positives.sum() / num_positives) if num_positives else None,
        mean_selected_cameras=float(selected.sum(axis=1).mean()),
        empty_frames=int((~selected.any(axis=1)).sum()),
    )


def calibrate_threshold(scores, truth):
    observed = np.unique(np.asarray(scores, dtype=np.float64))
    # Midpoints preserve the eligible set while avoiding a cutoff at an observed score.
    thresholds = [*np.nextafter(observed[[0]], -np.inf),
                  *((observed[:-1] + observed[1:]) / 2),
                  *np.nextafter(observed[[-1]], np.inf)]
    best_key = None
    for threshold in thresholds:
        metrics = selection_metrics(selected_cameras(scores, threshold), truth)
        key = (metrics['passing_frames'], -metrics['fully_missed_positive_frames'],
               metrics['true_positives'], -metrics['false_positives'], threshold)
        if best_key is None or key > best_key:
            best_key = key
            best = dict(threshold=float(threshold), **metrics)
    return best


def water_marked_keys():
    if not WATER_STATS.is_file():
        return None
    with WATER_STATS.open(encoding='utf-8-sig', newline='') as source:
        return {row['id'] for row in csv.DictReader(source) if int(row['water_pixels'])}


def evaluate_scores(records, scores, truth, threshold, water_keys):
    selected = selected_cameras(scores, threshold)
    metrics = selection_metrics(selected, truth)
    frames = []
    for row, logits, sent, positive in zip(records, scores, selected, truth, strict=True):
        false_positives = sent & ~positive
        false_negatives = positive & ~sent
        errors = int(false_positives.sum() + false_negatives.sum())
        frames.append(dict(
            group=row['group'],
            scores=dict(zip(ORDER, map(float, logits), strict=True)),
            selected_cameras=[camera for camera, used in zip(ORDER, sent, strict=True) if used],
            positive_cameras=[camera for camera, yes in zip(ORDER, positive, strict=True) if yes],
            false_positive_cameras=[camera for camera, yes in zip(ORDER, false_positives, strict=True) if yes],
            false_negative_cameras=[camera for camera, yes in zip(ORDER, false_negatives, strict=True) if yes],
            errors=errors,
            passes=errors <= ALLOWED_ERRORS,
            fully_missed_positive_frame=bool(positive.any() and not (sent & positive).any()),
        ))
    if water_keys is not None:
        water = np.array([[row['tiles'][camera]['key'] in water_keys for camera in ORDER] for row in records])
        water_negatives = water & ~truth
        metrics.update(water_marked_negative_cameras=int(water_negatives.sum()),
                       selected_water_marked_negative_cameras=int((selected & water_negatives).sum()))
    return dict(**metrics, per_frame=frames)


@torch.inference_mode()
def gpu_scores(model, records, device, threshold=None):
    if threshold is None:
        return np.stack([model(load_frame(row, device).unsqueeze(0))[0].cpu().numpy()
                         for row in records]), None
    frames = [load_frame(row, device).unsqueeze(0) for row in records]
    for _ in range(TIMING_REPEATS):
        scores = model(frames[0])[0]
        select_cameras(scores, threshold=threshold, max_cameras=MAX_CAMERAS)
    first_pass = []
    duration_ms = []
    for repeat in range(TIMING_REPEATS):
        for images in frames:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            scores = model(images)[0]
            select_cameras(scores, threshold=threshold, max_cameras=MAX_CAMERAS)
            duration_ms.append((time.perf_counter() - start) * 1000)
            if repeat == 0:
                first_pass.append(scores.cpu().numpy())
    return np.stack(first_pass), dict(
        samples=len(duration_ms), mean_ms=float(np.mean(duration_ms)),
        p95_ms=float(np.percentile(duration_ms, 95)),
        scope='12 resident GPU images, model forward and runtime camera selection',
    )


def checkpoint_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--frozen', type=Path, help='Validation report containing the chosen checkpoint and cutoff')
    args = parser.parse_args()
    if args.split == 'test' and (not args.frozen or len(args.checkpoint) != 1):
        parser.error('Test requires --frozen and exactly one validation checkpoint')
    if args.split == 'val' and args.frozen:
        parser.error('--frozen is only used for test')
    if args.output.exists():
        raise FileExistsError(args.output)

    policy = dict(max_selected_cameras=MAX_CAMERAS, allowed_errors=ALLOWED_ERRORS)
    manifest_sha = checkpoint_hash(MANIFEST)
    frozen = json.loads(args.frozen.read_text(encoding='utf-8')) if args.frozen else None
    if frozen is not None and (frozen.get('split') != 'val' or frozen.get('policy') != policy
                               or frozen.get('manifest_sha256') != manifest_sha):
        raise ValueError('Frozen report differs in split, selection policy or data manifest')

    configure_training(42)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    device = torch.device('cuda')
    records = partitions(json.loads(MANIFEST.read_text(encoding='utf-8'))['records'])
    evaluation = records[args.split]
    truth = counts(evaluation) > 0
    water_keys = water_marked_keys()
    results = []
    for path in args.checkpoint:
        sha256 = checkpoint_hash(path)
        state = torch.load(path, map_location='cpu', weights_only=True)
        for split in ('calibration', args.split):
            if state['groups'][split] != [row['group'] for row in records[split]]:
                raise ValueError(f'{split} split differs from checkpoint: {path}')
        model = CameraClassifier(state['architecture'], state['size']).to(
            device, memory_format=torch.channels_last).eval()
        model.load_state_dict(state['model'])
        if frozen is not None:
            reference = next((item for item in frozen['models'] if item['sha256'] == sha256), None)
            if reference is None:
                raise ValueError(f'Checkpoint was not evaluated in frozen validation report: {path}')
            calibration = reference['calibration']
        else:
            scores, _ = gpu_scores(model, records['calibration'], device)
            calibration = calibrate_threshold(scores, counts(records['calibration']) > 0)
        threshold = calibration['threshold']
        scores, latency = gpu_scores(model, evaluation, device, threshold)
        metrics = evaluate_scores(evaluation, scores, truth, threshold, water_keys)
        results.append(dict(checkpoint=str(path), sha256=sha256, architecture=state['architecture'],
                            epoch=state['epoch'], parameters=sum(p.numel() for p in model.parameters()),
                            calibration=calibration, metrics=metrics, stage1_timing=latency))
        print(args.split, path, {k: v for k, v in metrics.items() if k != 'per_frame'}, latency, flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(split=args.split, policy=policy, manifest_sha256=manifest_sha,
                                 frozen_validation=str(args.frozen) if frozen is not None else None,
                                 gpu=torch.cuda.get_device_name(device), models=results))


if __name__ == '__main__':
    main()
