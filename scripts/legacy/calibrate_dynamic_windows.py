"""Fit prefix risk and select cost-matched operating points on reserved training frames."""

import argparse
import hashlib
import io
import json
import math
import operator
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.legacy.train_dynamic_windows import DATA
from src.legacy.dynamic_windows import (CrackEvidence, SHIFTED, WINDOW, evidence_mass, prefix_features,
                                 residual_mass, select_policy, window_scores)
from src.core.experiment import configure_training, write_json

LIMIT = 6


def split_reserved(records, fit_groups):
    train = {r['group']: r for r in records if r['split'] == 'train'}
    if not fit_groups or set(fit_groups) - train.keys():
        raise ValueError('Checkpoint must identify the groups used for dense-model fitting')
    held = sorted(train.keys() - set(fit_groups))
    fit, calibration = [], []
    rng = random.Random(42)
    for positive in (False, True):
        groups = [g for g in held if bool(train[g]['positive']) == positive]
        if len(groups) < 2:
            raise ValueError('Both reserved subsets need positive and negative frames')
        rng.shuffle(groups)
        cut = len(groups) // 2
        fit.extend(groups[:cut])
        calibration.extend(groups[cut:])
    return [train[g] for g in fit], [train[g] for g in calibration]


def significant_components(mask):
    """Return the pixels of each 8-connected component with at least 16 pixels."""
    points = set(zip(*[axis.tolist() for axis in mask.nonzero()]))
    regions = []
    while points:
        region = [points.pop()]
        for y, x in region:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    point = (y + dy, x + dx)
                    if point in points:
                        points.remove(point)
                        region.append(point)
        if len(region) >= 16:
            regions.append(tuple(np.asarray(region).T))
    return regions


@torch.inference_mode()
def trace(model, record, device, next_window_features):
    with Image.open(DATA / record['image']) as image:
        frame = torch.from_numpy(np.array(image.convert('RGB'))).permute(2, 0, 1)
    with Image.open(DATA / record['mask']) as image:
        truth = np.array(image) == 40
    mass = evidence_mass(model(frame[None].to(device)))[0]
    windows, _ = select_policy(mass, {'mode': 'shifted', 'count': LIMIT})
    coords = torch.tensor(SHIFTED, device=device)
    regions = significant_components(truth)
    total = int(truth.sum())
    covered = np.zeros_like(truth)
    prefixes = []
    for k, (x, y) in enumerate(windows, 1):
        covered[y:y+WINDOW, x:x+WINDOW] = True
        hit = int(truth[covered].sum())
        missed_region = any(not covered[region].any() for region in regions)
        unsafe = total - hit > .05 * total or missed_region
        scores = window_scores(residual_mass(mass, windows[:k]), coords)
        scores[[SHIFTED.index(w) for w in windows[:k]]] = -torch.inf
        next_mass = float(scores.max())
        prefixes.append({'features': prefix_features(mass, windows[:k], next_mass if next_window_features else None),
                         'next_mass': next_mass,
                         'unsafe': unsafe, 'hit': hit, 'cost': k})
    full, fallback = select_policy(mass, {'mode': 'dynamic', 'weights': [0.] * (8 if next_window_features else 6),
                                          'next_window_features': next_window_features,
                                          'fallback_to_grid': next_window_features,
                                          'threshold': -1., 'max_windows': LIMIT})
    assert fallback
    prefixes.append({'unsafe': False, 'hit': total, 'cost': len(full)})
    return {'group': record['group'], 'total': total, 'prefixes': prefixes,
            'mass': mass, 'windows': windows, 'full': full}


def fit_risk(rows):
    samples = [p for row in rows for p in row['prefixes'][:LIMIT]]
    x = np.array([p['features'] for p in samples])
    y = np.array([p['unsafe'] for p in samples], dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError('Reserved prefixes must contain examples of both safe and unsafe stopping')
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-6)
    design = np.column_stack(((x - mean) / scale, np.ones(len(y))))
    weights = np.zeros(design.shape[1])
    ridge = np.diag([.03] * x.shape[1] + [0.])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(design @ weights, -40., 40.)))
        grad = design.T @ (p - y) / len(y) + ridge @ weights
        hessian = (design.T * (p * (1 - p))) @ design / len(y) + ridge
        step = np.linalg.solve(hessian, grad)
        weights -= step
        if np.max(abs(step)) < 1e-8:
            break
    weights[:-1] /= scale
    weights[-1] -= mean @ weights[:-1]
    return weights.tolist()


def evaluate_thresholds(rows, weights, mode):
    dynamic = mode == 'dynamic'
    should_stop = operator.le if dynamic else operator.lt
    keys = []
    for row in rows:
        if dynamic:
            keys.append([sum(v*w for v, w in zip(p['features'] + [1.], weights, strict=True))
                         for p in row['prefixes'][:LIMIT]])
        else:
            keys.append([p['next_mass'] for p in row['prefixes'][:LIMIT-1]])
    scores = sorted({v for frame in keys for v in frame})
    thresholds = [math.nextafter(scores[0], -math.inf)]
    thresholds.extend((a + b) / 2 for a, b in zip(scores, scores[1:]))
    thresholds.append(math.nextafter(scores[-1], math.inf))
    trials = []
    for threshold in thresholds:
        indices = [next((i for i, value in enumerate(frame) if should_stop(value, threshold)), len(frame))
                   for frame in keys]
        states = [row['prefixes'][i] for row, i in zip(rows, indices)]
        trials.append({'threshold': threshold, 'indices': indices,
                       'mean_windows': sum(s['cost'] for s in states) / len(rows),
                       'unsafe_frames': sum(s['unsafe'] for s in states),
                       'complete_misses': sum(s['hit'] == 0 and r['total'] > 0 for r, s in zip(rows, states)),
                       'pixel_coverage': sum(s['hit'] for s in states) / sum(r['total'] for r in rows),
                       'fallbacks': indices.count(LIMIT)})
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--next-window-features', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    configure_training(42)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location='cpu', weights_only=True)
    model = CrackEvidence(context=checkpoint.get('context', False)).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    records = json.loads((DATA / 'manifest.json').read_text())['records']
    fit, calibrate = split_reserved(records, checkpoint['train_groups'])
    fit_rows = [trace(model, r, device, args.next_window_features) for r in fit]
    weights = fit_risk(fit_rows)
    rows = [trace(model, r, device, args.next_window_features) for r in calibrate]
    risk_trials = evaluate_thresholds(rows, weights, 'dynamic')
    def quality(t):
        return t['complete_misses'], t['unsafe_frames'], -t['pixel_coverage'], t['mean_windows']
    risk = min((t for t in risk_trials if t['mean_windows'] <= 4), key=quality)
    scalar = min(evaluate_thresholds(rows, weights, 'threshold'),
                 key=lambda t: (abs(t['mean_windows'] - risk['mean_windows']), quality(t)))
    report = {'checkpoint_sha256': hashlib.sha256(checkpoint_bytes).hexdigest(),
              'risk_fit_groups': [r['group'] for r in fit], 'calibration_groups': [r['group'] for r in rows],
              'target': 'residual >5% of original crack pixels or a wholly missed 8-connected region of >=16 pixels',
              'split_scope': 'Both subsets were held out from dense fine-tuning.',
              'initialization': checkpoint.get('initialization', 'unspecified in checkpoint'),
              'selection': 'Dynamic: <=4 mean windows including fallback, then fewest complete misses, unsafe stops, highest coverage, lowest cost. Scalar: closest calibration mean cost, then same quality tie breaks.',
              'calibration': {}}
    for mode, best in [('dynamic', risk), ('threshold', scalar)]:
        policy = {'mode': mode, 'threshold': best['threshold'], 'max_windows': LIMIT}
        if mode == 'dynamic':
            policy['weights'] = weights
            if args.next_window_features:
                policy.update(next_window_features=True, fallback_to_grid=True)
        for row, index in zip(rows, best['indices']):
            windows, fallback = select_policy(row['mass'], policy)
            expected = row['full'] if index == LIMIT else row['windows'][:index+1]
            if windows != expected or fallback != (index == LIMIT):
                raise RuntimeError('Calibrated stopping trace differs from inference')
        report[mode] = policy
        report['calibration'][mode] = {k: v for k, v in best.items() if k != 'indices'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report['calibration'], indent=2))


if __name__ == '__main__':
    main()
