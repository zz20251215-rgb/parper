"""Evaluate camera selection cascades using frozen OOF-calibrated operating points."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.cascade.camera_cascade import segment_cameras, select_cameras
from src.stage1.camera_ranker import CrossCameraEvidenceRanker
from src.stage2.crack_segmenter import CrackHybridUNet
from src.legacy.dynamic_roi import MobileNetV3SmallGridRanker
from src.core.experiment import configure_training, write_json
from src.stage2.mobilenet_unet import MobileNetV3LargeRefineUNet
from src.core.tile_geometry import ORDER


SOURCE = ROOT / 'data/TACK_Tunnel_Data'
MANIFEST = ROOT / 'data/processed/TACK_Tunnel_B/full_frames/manifest.json'


def load_frame(record, device):
    images = []
    for camera in ORDER:
        key = record['tiles'][camera]['key']
        with Image.open(SOURCE / '3_img' / f'{key}.png') as image:
            if image.size != (512, 512):
                raise ValueError(f'Unexpected camera image size for {key}: {image.size}')
            images.append(np.array(image.convert('RGB')))
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device).float().div_(255)


def summarize(rows):
    positive = [row for row in rows if row['crack_pixels']]
    negative = [row for row in rows if not row['crack_pixels']]
    total = sum(row['crack_pixels'] for row in positive)
    result = dict(mean_cameras=sum(len(row['cameras']) for row in rows) / len(rows),
                  candidate_coverage=sum(row['covered'] for row in rows) / max(total, 1),
                  missed_positive_frames=sum(row['covered'] == 0 for row in positive),
                  positive_frames=len(positive),
                  worst_positive_coverage=min((r['covered'] / r['crack_pixels'] for r in positive), default=None),
                  zero_camera_frames=sum(not row['cameras'] for row in rows),
                  negative_frames=len(negative),
                  negative_triggered_frames=sum(len(row['cameras']) > 0 for row in negative),
                  negative_triggered_cameras=sum(len(row['cameras']) for row in negative))
    if 'tp' in rows[0]:
        tp, fp = (sum(r[k] for r in rows) for k in ('tp', 'fp'))
        result.update(recall=tp / max(total, 1), dice=2 * tp / max(total + tp + fp, 1),
                      negative_fp_frames=sum(not row['crack_pixels'] and row['fp'] > 0 for row in rows))
    return result


def coverage_row(record, cameras):
    return dict(group=record['group'], cameras=list(cameras),
                covered=sum(record['tiles'][camera]['crack_pixels'] for camera in cameras),
                crack_pixels=record['crack_pixels'])


def calibrate(records, scores):
    """Legacy single-threshold sweep. Must only be called on held-out calibration/OOF data, never val/test."""
    values = sorted({float(value) for row in scores for value in row})
    thresholds = values + [float(torch.nextafter(torch.tensor(values[-1]), torch.tensor(torch.inf)))]
    trials = []
    for threshold in thresholds:
        rows = [coverage_row(record, [ORDER[i] for i in select_cameras(score, threshold=threshold)])
                for record, score in zip(records, scores, strict=True)]
        trials.append(dict(threshold=threshold, **summarize(rows)))
    affordable = [trial for trial in trials if trial['mean_cameras'] <= 4]
    best = min(affordable, key=lambda trial: (trial['missed_positive_frames'],
               -trial['candidate_coverage'], trial['mean_cameras']))
    return best, trials


def calibration_metrics(probs, targets, bins=10):
    """Compute NLL, Brier score, ECE, and mean positive/negative predicted probabilities."""
    p = torch.as_tensor(probs, dtype=torch.float64).clamp(1e-6, 1.0 - 1e-6).flatten()
    y = torch.as_tensor(targets, dtype=torch.float64).flatten()
    nll = float(-(y * p.log() + (1.0 - y) * (1.0 - p).log()).mean().item())
    brier = float(((p - y) ** 2).mean().item())
    edges = torch.linspace(0.0, 1.0, bins + 1, dtype=torch.float64)
    ece = 0.0
    total = float(p.numel())
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        mask = (p >= left) & (p <= right if right == 1.0 else p < right)
        if mask.any():
            ece += float(mask.sum().item()) / total * abs(float(y[mask].mean().item()) - float(p[mask].mean().item()))
    pos_mask = y > 0.5
    return dict(
        nll=nll,
        brier=brier,
        ece=float(ece),
        pos_prob_mean=float(p[pos_mask].mean().item()) if pos_mask.any() else None,
        neg_prob_mean=float(p[~pos_mask].mean().item()) if (~pos_mask).any() else None,
    )


def fit_platt_scaling(logits, targets):
    """Fit positive scale and bias minimizing NLL on OOF logits vs binary camera targets."""
    x = torch.as_tensor(logits, dtype=torch.float64).flatten()
    y = torch.as_tensor(targets, dtype=torch.float64).flatten()
    before = calibration_metrics(torch.sigmoid(x), y)

    log_scale = torch.zeros((), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_scale, bias], lr=0.5, max_iter=50, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        scaled = x * torch.exp(log_scale.clamp(-4.0, 4.0)) + bias
        loss = F.binary_cross_entropy_with_logits(scaled, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    scale = float(torch.exp(log_scale.detach().clamp(-4.0, 4.0)).item())
    bias_val = float(bias.detach().item())
    after = calibration_metrics(torch.sigmoid(x * scale + bias_val), y)
    return dict(scale=scale, bias=bias_val, before=before, after=after)


def calibrate_dual_head_oof(records, rank_scores, probs, *, max_cameras=6, budget_limit=4.0,
                            prob_grid=(0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40),
                            gap_grid=(None, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0),
                            gap_modes=('first', 'largest')):
    """Sweep probability and gap truncation parameters on OOF predictions."""
    trials = []
    seen = set()
    for prob_th in prob_grid:
        for gap_th in gap_grid:
            modes = ('first',) if gap_th is None else gap_modes
            for mode in modes:
                key = (prob_th, gap_th, mode)
                if key in seen:
                    continue
                seen.add(key)
                rows = []
                for record, score, prob in zip(records, rank_scores, probs, strict=True):
                    chosen = select_cameras(
                        score,
                        probs=prob,
                        prob_threshold=prob_th,
                        gap_threshold=gap_th,
                        gap_mode=mode,
                        max_cameras=max_cameras,
                    )
                    rows.append(coverage_row(record, [ORDER[i] for i in chosen]))
                trials.append(dict(
                    prob_threshold=prob_th,
                    gap_threshold=gap_th,
                    gap_mode=mode,
                    max_cameras=max_cameras,
                    **summarize(rows),
                ))

    def objective(trial):
        return (
            trial['missed_positive_frames'],
            trial['negative_triggered_frames'],
            -trial['candidate_coverage'],
            trial['mean_cameras'],
        )

    affordable = [t for t in trials if t['mean_cameras'] <= budget_limit]
    pool = affordable or trials
    best = min(pool, key=objective)
    gap_trials = [t for t in pool if t['gap_threshold'] is not None]
    gap_best = min(gap_trials, key=objective) if gap_trials else None
    prob03_trials = [t for t in pool if abs(t['prob_threshold'] - 0.3) < 1e-9]
    prob03_gap_best = min(prob03_trials, key=objective) if prob03_trials else None
    prob03_plain = next((t for t in trials if abs(t['prob_threshold'] - 0.3) < 1e-9 and t['gap_threshold'] is None), None)
    return dict(best=best, gap_best=gap_best, prob03_gap_best=prob03_gap_best, prob03_plain=prob03_plain, trials=trials)


def evaluate(records, ranker, segmenter, device, threshold=None, *,
             operating_point=None, gap_operating_point=None):
    """Evaluate cascade modes on a split using a frozen operating point (never calibrated on this split)."""
    if getattr(ranker, 'dual_head', False) and operating_point is not None:
        max_cam = operating_point.get('max_cameras', 6)
        modes = {
            'top6': (ranker, {'topk': 6}),
            'top4': (ranker, {'topk': 4}),
            'prob_03': (ranker, {'prob_threshold': 0.3, 'max_cameras': max_cam}),
            'prob_gap': (ranker, {
                'prob_threshold': operating_point['prob_threshold'],
                'gap_threshold': operating_point['gap_threshold'],
                'gap_mode': operating_point.get('gap_mode', 'first'),
                'max_cameras': max_cam,
            }),
            'full': (None, {}),
        }
        if operating_point.get('gap_threshold') is None and gap_operating_point is not None:
            modes['prob_gap_forced'] = (ranker, {
                'prob_threshold': gap_operating_point['prob_threshold'],
                'gap_threshold': gap_operating_point['gap_threshold'],
                'gap_mode': gap_operating_point.get('gap_mode', 'first'),
                'max_cameras': gap_operating_point.get('max_cameras', max_cam),
            })
        if operating_point.get('gap_threshold') is not None and abs(operating_point['prob_threshold'] - 0.3) >= 1e-9:
            modes['prob_03_gap'] = (ranker, {
                'prob_threshold': 0.3,
                'gap_threshold': operating_point['gap_threshold'],
                'gap_mode': operating_point.get('gap_mode', 'first'),
                'max_cameras': max_cam,
            })
    else:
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


def _build_ranker_from_checkpoint(state, device):
    arch = state.get('architecture', {})
    if not arch:
        return MobileNetV3SmallGridRanker(False).to(device).eval()
    return CrossCameraEvidenceRanker(
        pretrained=False,
        deep=arch.get('deep', False),
        context_block=arch.get('context_block', False),
        backbone=arch.get('backbone', 'small'),
        freeze_shallow=arch.get('freeze_shallow', False),
        strip_context=arch.get('strip_context', False),
        distractor_head=arch.get('distractor_head', False),
        dual_head=arch.get('dual_head', False),
    ).to(device).eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--segmenter-arch', choices=['refine_unet', 'crack_hybrid'], default=None)
    parser.add_argument('--segmenter-checkpoint', type=Path,
                        default=ROOT / 'outputs/runs/stage2/tack_mobilenetv3_large_refine_v1/best.pt')
    parser.add_argument('--oof-report', type=Path, default=None)
    parser.add_argument('--prob-threshold', type=float, default=None)
    parser.add_argument('--gap-threshold', type=float, default=None)
    parser.add_argument('--gap-mode', choices=['first', 'largest'], default=None)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    configure_training(42)
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')

    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    ranker = _build_ranker_from_checkpoint(state, device)
    ranker.load_state_dict(state['model'])

    seg_state = torch.load(args.segmenter_checkpoint, map_location='cpu', weights_only=True)
    seg_arch = args.segmenter_arch or seg_state.get('architecture') or 'refine_unet'
    if seg_arch == 'crack_hybrid':
        segmenter = CrackHybridUNet(False).to(device).eval()
    else:
        segmenter = MobileNetV3LargeRefineUNet(False).to(device).eval()
    segmenter.load_state_dict(seg_state['model'])

    operating_point = None
    gap_operating_point = None
    if args.oof_report is not None:
        oof_data = json.loads(args.oof_report.read_text(encoding='utf-8'))
        operating_point = dict(oof_data['operating_points']['best'])
        if oof_data['operating_points'].get('gap_best') is not None:
            gap_operating_point = dict(oof_data['operating_points']['gap_best'])
    elif 'oof_operating_point' in state:
        operating_point = dict(state['oof_operating_point'])
        if 'oof_gap_operating_point' in state:
            gap_operating_point = dict(state['oof_gap_operating_point'])

    if getattr(ranker, 'dual_head', False):
        if operating_point is None:
            operating_point = {'prob_threshold': 0.3, 'gap_threshold': 2.0, 'gap_mode': 'first', 'max_cameras': 6}
        if args.prob_threshold is not None:
            operating_point['prob_threshold'] = args.prob_threshold
        if args.gap_threshold is not None:
            operating_point['gap_threshold'] = args.gap_threshold
        if args.gap_mode is not None:
            operating_point['gap_mode'] = args.gap_mode
        legacy_threshold = None
    else:
        legacy_threshold = args.threshold if args.threshold is not None else state.get('threshold')
        if legacy_threshold is None:
            raise ValueError('Single-head checkpoint requires --threshold (refusing to calibrate on val/test)')

    records = json.loads(MANIFEST.read_text())['records']
    val = [record for record in records if record['split'] == 'val']
    test = [record for record in records if record['split'] == 'test']
    report = dict(
        checkpoint=str(args.checkpoint),
        segmenter_arch=seg_arch,
        segmenter_checkpoint=str(args.segmenter_checkpoint),
        operating_point=operating_point,
        gap_operating_point=gap_operating_point,
        legacy_threshold=legacy_threshold,
        val=evaluate(val, ranker, segmenter, device, legacy_threshold,
                     operating_point=operating_point, gap_operating_point=gap_operating_point),
        test=evaluate(test, ranker, segmenter, device, legacy_threshold,
                      operating_point=operating_point, gap_operating_point=gap_operating_point),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    for split in ('val', 'test'):
        print(split, {mode: {k: v for k, v in result.items() if k != 'frames'}
                      for mode, result in report[split].items()})


if __name__ == '__main__':
    main()
