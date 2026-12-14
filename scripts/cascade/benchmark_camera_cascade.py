"""Evaluate camera selection cascades with frozen thresholds and registered Stage-2 models."""

import argparse
import hashlib
import json
import os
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
from src.core.metrics import _binary_mask, _component_areas, _component_summary, compute_cldice, compute_tolerance_f1
from src.stage2.mobilenet_unet import MobileNetV3LargeRefineUNet, MobileNetV3LargeUNet
from src.stage2.resnet_unet import ResNet34UNet
from src.stage2.unet import UNet
from src.core.tile_geometry import ORDER


DATA_ROOT = Path(os.environ.get('TACK_DATA_ROOT', ROOT)).resolve()
SOURCE = DATA_ROOT / 'data/TACK_Tunnel_Data'
def distribution(values):
    array = np.asarray(values, dtype=np.float64)
    return {'mean_ms': float(array.mean()), 'p50_ms': float(np.percentile(array, 50)),
            'p95_ms': float(np.percentile(array, 95)), 'min_ms': float(array.min()),
            'max_ms': float(array.max())}

MANIFEST = DATA_ROOT / 'data/processed/TACK_Tunnel_B/full_frames/manifest.json'
EXTERNAL_SOURCE = DATA_ROOT / 'data/external/TACK_Tunnel_AC'
EXTERNAL_MANIFEST = EXTERNAL_SOURCE / 'manifest.json'
SHARED_RUNS = DATA_ROOT / 'outputs/runs'
V10_CHECKPOINT = SHARED_RUNS / 'stage1/cross_camera_ranker_v10_oof/last_ema.pt'
V4_CHECKPOINT = SHARED_RUNS / 'stage2/stage2_crack_hybrid_v4_oof/last_ema.pt'
GRID_CHECKPOINT = SHARED_RUNS / 'legacy/dynamic_roi_grid_v1/best.pt'
V10_OPERATING_POINT = {'prob_threshold': 0.30, 'gap_threshold': 5.0, 'gap_mode': 'first', 'max_cameras': 6}
REPORT_V10_OPERATING_POINT = {'prob_threshold': 0.03, 'gap_threshold': 5.0, 'gap_mode': 'first', 'max_cameras': 6}


def mask_path(source, record, camera):
    key = record['tiles'][camera]['key']
    return source / '3_mask' / f'{key.rsplit("_", 1)[0]}_fuse_{camera}_1band.png'


def read_mask(source, record, camera):
    with Image.open(mask_path(source, record, camera)) as mask:
        return torch.from_numpy(np.array(mask) == 40)


def load_frame(record, device, source=SOURCE):
    images = []
    for camera in ORDER:
        key = record['tiles'][camera]['key']
        with Image.open(source / '3_img' / f'{key}.png') as image:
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
        keys = ('tp', 'fp', 'fn')
        sums = {key: sum(r[key] for r in rows) for key in keys}
        result.update(recall=sums['tp'] / max(total, 1),
                      dice=2 * sums['tp'] / max(2 * sums['tp'] + sums['fp'] + sums['fn'], 1),
                      negative_fp_frames=sum(not row['crack_pixels'] and row['fp'] > 0 for row in rows))
    return result


def coverage_row(record, cameras):
    return dict(group=record['group'], cameras=list(cameras),
                covered=sum(record['tiles'][camera]['crack_pixels'] for camera in cameras),
                crack_pixels=record['crack_pixels'])


def calibrate(records, scores):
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
    return dict(nll=nll, brier=brier, ece=float(ece),
                pos_prob_mean=float(p[pos_mask].mean().item()) if pos_mask.any() else None,
                neg_prob_mean=float(p[~pos_mask].mean().item()) if (~pos_mask).any() else None)


def fit_platt_scaling(logits, targets):
    x = torch.as_tensor(logits, dtype=torch.float64).flatten()
    y = torch.as_tensor(targets, dtype=torch.float64).flatten()
    raw = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    bias = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.LBFGS([raw, bias], lr=1.0, max_iter=100, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x * raw.exp() + bias, y)
        loss.backward()
        return loss
    optimizer.step(closure)
    return {'scale': float(raw.exp().item()), 'bias': float(bias.item())}


def calibrate_dual_head_oof(records, rank_scores, probs, *, prob_thresholds=(0.0, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
                            gap_thresholds=(None, 2.0, 3.0, 4.0, 5.0, 6.0),
                            gap_modes=('first', 'largest'), max_cameras_values=(6,), budget_limit=4):
    trials = []
    seen = set()
    for max_cameras in max_cameras_values:
        for prob_th in prob_thresholds:
            for gap_th in gap_thresholds:
                modes = gap_modes if gap_th is not None else (None,)
                for mode in modes:
                    key = (prob_th, gap_th, mode, max_cameras)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows = []
                    for record, score, prob in zip(records, rank_scores, probs, strict=True):
                        chosen = select_cameras(score, probs=prob, prob_threshold=prob_th,
                                                gap_threshold=gap_th, gap_mode=mode or 'first',
                                                max_cameras=max_cameras)
                        rows.append(coverage_row(record, [ORDER[i] for i in chosen]))
                    trials.append(dict(prob_threshold=prob_th, gap_threshold=gap_th,
                                       gap_mode=mode, max_cameras=max_cameras, **summarize(rows)))
    def objective(trial):
        return (trial['missed_positive_frames'], trial['negative_triggered_frames'],
                -trial['candidate_coverage'], trial['mean_cameras'])
    affordable = [t for t in trials if t['mean_cameras'] <= budget_limit]
    pool = affordable or trials
    best = min(pool, key=objective)
    gap_trials = [t for t in pool if t['gap_threshold'] is not None]
    gap_best = min(gap_trials, key=objective) if gap_trials else None
    prob03_trials = [t for t in pool if abs(t['prob_threshold'] - 0.3) < 1e-9]
    prob03_gap_best = min(prob03_trials, key=objective) if prob03_trials else None
    prob03_plain = next((t for t in trials if abs(t['prob_threshold'] - 0.3) < 1e-9 and t['gap_threshold'] is None), None)
    return dict(best=best, gap_best=gap_best, prob03_gap_best=prob03_gap_best, prob03_plain=prob03_plain, trials=trials)


def _routing_options(mode, operating_point=V10_OPERATING_POINT):
    if mode in ('full', 'full_tile_gate', 'full_no_tile_gate'):
        return 'full', {}
    if mode == 'prob_03':
        return 'dual', {'prob_threshold': 0.3, 'max_cameras': operating_point.get('max_cameras', 6)}
    if mode == 'prob_gap':
        return 'dual', {'prob_threshold': 0.3, 'max_cameras': operating_point.get('max_cameras', 6)}
    if mode in ('prob_gap_forced', 'prob_03_gap'):
        return 'dual', {'prob_threshold': 0.3, 'gap_threshold': operating_point.get('gap_threshold', 5.0),
                        'gap_mode': operating_point.get('gap_mode', 'first'),
                        'max_cameras': operating_point.get('max_cameras', 6)}
    if mode == 'v10_gate':
        return 'dual', dict(prob_threshold=operating_point['prob_threshold'],
                            gap_threshold=operating_point['gap_threshold'],
                            gap_mode=operating_point.get('gap_mode', 'first'),
                            max_cameras=operating_point.get('max_cameras', 6))
    if mode.startswith('rank_topk_'):
        return 'dual', {'topk': int(mode.rsplit('_', 1)[1])}
    if mode.startswith('top'):
        return 'dual', {'topk': int(mode[3:])}
    if mode == 'grid_top6':
        return 'grid', {'topk': 6}
    if mode == 'oracle':
        return 'oracle', {}
    raise ValueError(f'Unsupported route: {mode}')
def select_route(images, record, ranker, grid, mode, operating_point=V10_OPERATING_POINT):
    selector, options = _routing_options(mode, operating_point)
    if selector == 'oracle':
        cameras = [camera for camera in ORDER if record['tiles'][camera]['has_crack']]
        if not record['positive']:
            cameras = []
        return cameras
    if selector == 'full':
        return list(ORDER)
    if selector == 'grid':
        scores = grid(images.unsqueeze(0))[0]
        return [ORDER[i] for i in select_cameras(scores, **options)]
    rank_scores, probs = ranker.rank_and_prob(images.unsqueeze(0))
    return [ORDER[i] for i in select_cameras(rank_scores[0], probs=probs[0], **options)]


class LegacyCrackHybridUNet(CrackHybridUNet):
    class _BlockContainer(torch.nn.Module):
        def __init__(self, block):
            super().__init__()
            self.block = block

        def forward(self, value):
            return self.block(value)

    def __init__(self):
        super().__init__(pretrained=False)
        self.dec_2 = self._BlockContainer(torch.nn.Sequential(
            torch.nn.Conv2d(48 + 16 + 24, 32, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.GELU(),
            torch.nn.Conv2d(32, 32, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.GELU(),
        ))
        self.dec_1 = self._BlockContainer(torch.nn.Sequential(
            torch.nn.Conv2d(32 + 16, 20, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(20),
            torch.nn.GELU(),
            torch.nn.Conv2d(20, 20, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(20),
            torch.nn.GELU(),
        ))
        self.head = torch.nn.Conv2d(20, 1, 1)


def _is_legacy_crack_hybrid(state):
    key = 'dec_2.block.0.weight'
    weight = state['model'].get(key)
    return weight is not None and weight.ndim == 4 and weight.shape[-1] == 3 and weight.shape[0] == 32


def _build_segmenter(arch, device):
    if arch == 'crack_hybrid':
        return CrackHybridUNet(False).to(device).eval()
    if arch == 'refine_unet':
        return MobileNetV3LargeRefineUNet(False).to(device).eval()
    if arch == 'mobilenet_unet':
        return MobileNetV3LargeUNet(False).to(device).eval()
    if arch == 'resnet34_unet':
        return ResNet34UNet(False).to(device).eval()
    if arch == 'unet':
        return UNet().to(device).eval()
    raise ValueError(f'Unsupported segmenter arch: {arch}')


def _segmenter_arch_from_state(state, explicit=None):
    if explicit:
        return explicit
    model_name = str(state.get('model_name', '')).lower()
    if 'resnet34' in model_name:
        return 'resnet34_unet'
    if 'refine' in model_name:
        return 'refine_unet'
    if 'mobilenetv3' in model_name:
        return 'mobilenet_unet'
    if any(key.startswith('dec_16.') for key in state['model']):
        return 'crack_hybrid'
    if any(key.startswith('encoder.0.0.0.weight') for key in state['model']):
        return 'refine_unet' if any(key.startswith('refine.') for key in state['model']) else 'mobilenet_unet'
    return 'unet'


def load_segmenter_checkpoint(path, device, arch=None):
    state = torch.load(path, map_location='cpu', weights_only=True)
    resolved = _segmenter_arch_from_state(state, arch or state.get('architecture'))
    model = LegacyCrackHybridUNet().to(device).eval() if resolved == 'crack_hybrid' and _is_legacy_crack_hybrid(state) else _build_segmenter(resolved, device)
    model.load_state_dict(state['model'])
    return model, resolved, state


def segmenter_outputs(segmenter, images, tile_gate):
    if hasattr(segmenter, 'predict_probs'):
        pixel_probs, tile_probs = segmenter.predict_probs(images)
        masks = pixel_probs >= float(segmenter.calibrated_pixel_threshold.item())
        if tile_gate and float(segmenter.calibrated_tile_threshold.item()) > 0.0:
            masks = masks & (tile_probs >= float(segmenter.calibrated_tile_threshold.item()))[:, None, None]
        return masks, tile_probs
    return segmenter(images)[:, 0].sigmoid() >= 0.5, None

@torch.inference_mode()
def evaluate(records, ranker, segmenter, device, threshold=None, *, source=SOURCE,
             operating_point=None, gap_operating_point=None, grid=None,
             route_modes=('top6', 'top4', 'prob_03', 'prob_gap', 'full')):
    if getattr(ranker, 'dual_head', False) and operating_point is not None:
        if route_modes == ('top6', 'top4', 'prob_03', 'prob_gap', 'full') and operating_point.get('prob_threshold') == 0.30:
            route_modes = ('top6', 'top4', 'prob_03', 'prob_gap_forced', 'full')
    results = {}
    for mode in route_modes:
        rows = []
        for record in records:
            images = load_frame(record, device, source)
            route_point = operating_point if operating_point is not None else REPORT_V10_OPERATING_POINT
            selected = select_route(images, record, ranker, grid, mode, route_point)
            truth = {camera: read_mask(source, record, camera) for camera in ORDER}
            row = coverage_row(record, selected)
            for key in ('tp', 'fp', 'fn'):
                row[key] = 0
            indices = [ORDER.index(camera) for camera in selected]
            for start in range(0, len(indices), 6):
                batch_indices = indices[start:start + 6]
                masks, _ = segmenter_outputs(segmenter, images[batch_indices], True)
                for batch_index, model_index in enumerate(batch_indices):
                    camera = ORDER[model_index]
                    prediction = masks[batch_index].cpu()
                    row['tp'] += int((prediction & truth[camera]).sum())
                    row['fp'] += int((prediction & ~truth[camera]).sum())
                    row['fn'] += int((~prediction & truth[camera]).sum())
            row['selected_fn'] = row['fn']
            row['fn'] += row['crack_pixels'] - row['covered']
            results.setdefault(mode, []).append(row)
    return {mode: dict(**summarize(rows), frames=rows) for mode, rows in results.items()}


def _default_modes(operating_point):
    modes = ['full', 'v10_gate']
    modes.extend(f'rank_topk_{k}' for k in (1, 2, 3, 4, 6))
    modes.extend(('oracle', 'grid_top6', 'full_tile_gate', 'full_no_tile_gate'))
    return modes


def _record_mask_metrics(prediction, truth, distractor_present):
    tolerance = compute_tolerance_f1(prediction, truth, 2)
    cldice = compute_cldice(prediction, truth, 10)
    prediction_frame = _binary_mask(prediction)[0, 0]
    areas = _component_areas(prediction_frame)
    components = _component_summary(prediction_frame, areas, 50)
    components_1px = _component_summary(prediction_frame, areas, 1)
    tp = int((prediction & truth).sum())
    fp = int((prediction & ~truth).sum())
    fn = int((~prediction & truth).sum())
    return dict(tp=tp, fp=fp, fn=fn, tolerance=tolerance, cldice=cldice,
                components=components, components_1px=components_1px,
                negative_component_ge50=bool(not truth.any() and components['components_ge_threshold'] > 0),
                negative_component_ge1=bool(not truth.any() and components_1px['total_pixels'] >= 1),
                distractor_present=bool(distractor_present))


@torch.inference_mode()
def evaluate_routes(records, ranker, segmenter, grid, device, *, source, operating_point=V10_OPERATING_POINT,
                    modes=None):
    modes = list(modes or _default_modes(operating_point))
    results = {mode: [] for mode in modes}
    for record in records:
        unselected_tolerance_cache = {}
        images = load_frame(record, device, source)
        truth = {camera: read_mask(source, record, camera) for camera in ORDER}
        distractor_present = any(
            bool((read_raw_mask(source, record, camera) != 0).any()) and not bool(truth[camera].any())
            for camera in ORDER
        )
        selected_by_mode = {mode: select_route(images, record, ranker, grid, mode, operating_point) for mode in modes}
        cache = {}
        for use_tile_gate in (True, False):
            needed = sorted({camera for mode in modes if (mode != 'full_no_tile_gate') == use_tile_gate
                             for camera in selected_by_mode[mode]}, key=ORDER.index)
            for start in range(0, len(needed), 6):
                cameras = needed[start:start + 6]
                indices = [ORDER.index(camera) for camera in cameras]
                masks, tile_probs = segmenter_outputs(segmenter, images[indices], use_tile_gate)
                for batch_index, camera in enumerate(cameras):
                    prediction = masks[batch_index].cpu()
                    detail = _record_mask_metrics(prediction, truth[camera], distractor_present)
                    detail['tile_probability'] = float(tile_probs[batch_index].item()) if tile_probs is not None else None
                    cache[(use_tile_gate, camera)] = detail
        for mode in modes:
            selected = selected_by_mode[mode]
            use_tile_gate = mode != 'full_no_tile_gate'
            cameras_detail = {camera: cache[(use_tile_gate, camera)] for camera in selected}
            row = dict(group=record['group'], split=record['split'], cameras=selected,
                       covered=sum(record['tiles'][camera]['crack_pixels'] for camera in selected),
                       crack_pixels=record['crack_pixels'], positive=record['positive'],
                       distractor_present=distractor_present, cameras_detail=cameras_detail)
            totals = {key: sum(detail[key] for detail in cameras_detail.values()) for key in ('tp', 'fp', 'fn')}
            totals['selected_fn'] = totals['fn']
            totals['fn'] += row['crack_pixels'] - row['covered']
            totals['predicted_pixels'] = sum(detail['components']['total_pixels'] for detail in cameras_detail.values())
            totals['dice'] = 2 * totals['tp'] / max(2 * totals['tp'] + totals['fp'] + totals['fn'], 1)
            unselected_tolerance = []
            for camera in ORDER:
                if camera in selected:
                    continue
                if camera not in unselected_tolerance_cache:
                    unselected_tolerance_cache[camera] = compute_tolerance_f1(
                        torch.zeros_like(truth[camera]), truth[camera], 2)
                unselected_tolerance.append(unselected_tolerance_cache[camera])
            tolerance_details = [detail['tolerance'] for detail in cameras_detail.values()] + unselected_tolerance
            totals['tolerance_tp_pred'] = sum(detail['tp_pred'] for detail in tolerance_details)
            totals['tolerance_tp_gt'] = sum(detail['tp_gt'] for detail in tolerance_details)
            totals['tolerance_pred_pixels'] = sum(detail['pred_pixels'] for detail in tolerance_details)
            totals['tolerance_gt_pixels'] = sum(detail['gt_pixels'] for detail in tolerance_details)
            totals['positive_cldice'] = []
            for camera in ORDER:
                if not bool(truth[camera].any()):
                    continue
                if camera in cameras_detail:
                    totals['positive_cldice'].append(cameras_detail[camera]['cldice']['cldice'])
                else:
                    totals['positive_cldice'].append(compute_cldice(torch.zeros_like(truth[camera]), truth[camera], 10)['cldice'])

            totals['negative_component_ge50'] = any(detail['negative_component_ge50'] for detail in cameras_detail.values())
            totals['negative_component_ge1'] = any(detail['negative_component_ge1'] for detail in cameras_detail.values())
            row.update(totals)
            results[mode].append(row)
        del selected_by_mode
        del images, truth, cache
        unselected_tolerance_cache.clear()
        torch.cuda.empty_cache()
    return results
def read_raw_mask(source, record, camera):
    with Image.open(mask_path(source, record, camera)) as mask:
        return torch.from_numpy(np.array(mask))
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
        use_cross_camera=arch.get('use_cross_camera', True),
    ).to(device).eval()


def load_ranker(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = _build_ranker_from_checkpoint(state, device)
    model.load_state_dict(state['model'])
    return model, state


def load_manifest(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))['records']


def manifest_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=V10_CHECKPOINT)
    parser.add_argument('--segmenter-arch', choices=['crack_hybrid', 'refine_unet', 'mobilenet_unet', 'resnet34_unet', 'unet'], default=None)
    parser.add_argument('--segmenter-checkpoint', type=Path, default=V4_CHECKPOINT)
    parser.add_argument('--oof-report', type=Path, default=None)
    parser.add_argument('--prob-threshold', type=float, default=None)
    parser.add_argument('--gap-threshold', type=float, default=None)
    parser.add_argument('--gap-mode', choices=['first', 'largest'], default=None)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--splits', nargs='+', default=['val', 'test'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    configure_training(42)
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')

    ranker, state = load_ranker(args.checkpoint, device)
    segmenter, seg_arch, seg_state = load_segmenter_checkpoint(args.segmenter_checkpoint, device, args.segmenter_arch)
    operating_point = None
    gap_operating_point = None
    if args.oof_report is not None:
        oof_data = json.loads(args.oof_report.read_text(encoding='utf-8'))
        operating_point = dict(oof_data['operating_points']['best'])
        if oof_data['operating_points'].get('gap_best') is not None:
            gap_operating_point = dict(oof_data['operating_points']['gap_best'])
    elif 'oof_operating_point' in state:
        operating_point = dict(state['oof_operating_point'])
        gap_operating_point = dict(state['oof_gap_operating_point']) if 'oof_gap_operating_point' in state else None

    if getattr(ranker, 'dual_head', False):
        operating_point = operating_point or dict(V10_OPERATING_POINT)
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
            raise ValueError('Single-head checkpoint requires --threshold')

    records = load_manifest(args.manifest)
    report = dict(
        checkpoint=str(args.checkpoint), segmenter_arch=seg_arch,
        segmenter_checkpoint=str(args.segmenter_checkpoint), operating_point=operating_point,
        gap_operating_point=gap_operating_point, legacy_threshold=legacy_threshold,
        source=str(args.source), manifest=str(args.manifest), manifest_sha256=manifest_sha256(args.manifest),
    )
    for split in args.splits:
        split_records = [record for record in records if record['split'] == split]
        report[split] = evaluate(split_records, ranker, segmenter, device, legacy_threshold,
                                 source=args.source, operating_point=operating_point,
                                 gap_operating_point=gap_operating_point, grid=ranker if not hasattr(ranker, 'dual_head') else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    for split in args.splits:
        print(split, {mode: {k: v for k, v in result.items() if k != 'frames'} for mode, result in report[split].items()})


if __name__ == '__main__':
    main()
