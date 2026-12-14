"""Run the frozen P0 external evaluation, C2 verification, and latency/FLOPs study."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cascade.benchmark_camera_cascade import (
    EXTERNAL_MANIFEST, EXTERNAL_SOURCE, GRID_CHECKPOINT, MANIFEST, SOURCE, V10_CHECKPOINT,
    V4_CHECKPOINT, V10_OPERATING_POINT, REPORT_V10_OPERATING_POINT,
    _default_modes, evaluate_routes, load_manifest, load_ranker, load_segmenter_checkpoint,
    read_mask, select_route, segmenter_outputs, distribution, load_frame, summarize, evaluate,
)
from src.core.experiment import configure_training, write_json
from src.core.tile_geometry import ORDER
from src.cascade.camera_cascade import segment_cameras

DATA_ROOT = Path(os.environ.get('TACK_DATA_ROOT', ROOT)).resolve()
SHARED_RUNS = DATA_ROOT / 'outputs/runs'
REGRESSION_REFERENCE = DATA_ROOT / 'outputs/reports/cascade/camera_cascade_v10_p030_stage2_v4_oof_20261208.json'
REGRESSION_V10_CHECKPOINT = SHARED_RUNS / 'stage1/cross_camera_ranker_v10_oof/last_ema.pt'
REGRESSION_V4_CHECKPOINT = SHARED_RUNS / 'stage2/stage2_crack_hybrid_v4_oof/last_ema.pt'
STAGE2 = SHARED_RUNS / 'stage2'
REGISTRY = {
    'crack_hybrid_v1': STAGE2 / 'stage2_crack_hybrid_v1/last_ema.pt',
    'crack_hybrid_v2': STAGE2 / 'stage2_crack_hybrid_v2/last_ema.pt',
    'crack_hybrid_v3': STAGE2 / 'stage2_crack_hybrid_v3_oof/last_ema.pt',
    'crack_hybrid_v4': STAGE2 / 'stage2_crack_hybrid_v4_oof/last_ema.pt',
    'refine_unet': STAGE2 / 'tack_mobilenetv3_large_refine_v1/best.pt',
    'resnet34_unet': STAGE2 / 'tack_resnet34_20261115_222833/best.pt',
}
EXTRAS = {
    'unet': STAGE2 / 'tack_baseline/best.pt',
    'unet_standard': STAGE2 / 'tack_standard_20261115_214038/best.pt',
    'unet_repro': STAGE2 / 'tack_repro_20261115_211623/best.pt',
    'mobilenet_unet': STAGE2 / 'tack_mobilenetv3_large/best.pt',
}
SPLITS = {'B-val': ('val', MANIFEST, SOURCE), 'B-test': ('test', MANIFEST, SOURCE),
          'A': ('tunnel_a', EXTERNAL_MANIFEST, EXTERNAL_SOURCE),
          'C': ('tunnel_c', EXTERNAL_MANIFEST, EXTERNAL_SOURCE)}
BOOTSTRAP = 10000
SEED = 20261214


def _mean(values):
    return float(np.mean(values)) if values else None


def _frame_metric(row, name):
    if name == 'dice':
        denominator = 2 * row['tp'] + row['fp'] + row['fn']
        return 2 * row['tp'] / denominator if denominator else float(row['crack_pixels'] == 0)
    if name == 'iou':
        denominator = row['tp'] + row['fp'] + row['fn']
        return row['tp'] / denominator if denominator else float(row['crack_pixels'] == 0)
    if name == 'candidate_coverage':
        return row['covered'] / max(row['crack_pixels'], 1)
    if name == 'mean_cameras':
        return len(row['cameras'])
    if name == 'cldice':
        details = list(row['cameras_detail'].values())
        return float(np.mean([detail['cldice']['cldice'] for detail in details])) if details else 1.0
    if name == 'tolerance_f1':
        details = list(row['cameras_detail'].values())
        return float(np.mean([detail['tolerance']['f1'] for detail in details])) if details else 1.0
    raise ValueError(name)


def summarize_route(rows):
    positive = [row for row in rows if row['crack_pixels'] > 0]
    negative = [row for row in rows if row['crack_pixels'] == 0]
    tp = sum(row['tp'] for row in rows)
    fp = sum(row['fp'] for row in rows)
    fn = sum(row['fn'] for row in rows)
    total = tp + fn
    details = [detail for row in rows for detail in row['cameras_detail'].values()]
    tolerance = [detail['tolerance'] for detail in details]
    tp_pred = sum(item['tp_pred'] for item in tolerance)
    tp_gt = sum(item['tp_gt'] for item in tolerance)
    pred_pixels = sum(item['pred_pixels'] for item in tolerance)
    gt_pixels = sum(item['gt_pixels'] for item in tolerance)
    precision = tp_pred / pred_pixels if pred_pixels else (1.0 if gt_pixels == 0 else 0.0)
    recall = tp_gt / gt_pixels if gt_pixels else (1.0 if pred_pixels == 0 else 0.0)
    positive_cldice = [value for row in positive for value in row.get('positive_cldice', [])]
    tolerance_gt_pixels = sum(row.get('tolerance_gt_pixels', 0) for row in rows)
    tolerance_tp_gt = sum(row.get('tolerance_tp_gt', 0) for row in rows)
    tolerance_tp_pred = sum(row.get('tolerance_tp_pred', 0) for row in rows)
    tolerance_pred_pixels = sum(row.get('tolerance_pred_pixels', 0) for row in rows)
    tolerance_precision = tolerance_tp_pred / tolerance_pred_pixels if tolerance_pred_pixels else (1.0 if tolerance_gt_pixels == 0 else 0.0)
    tolerance_recall = tolerance_tp_gt / tolerance_gt_pixels if tolerance_gt_pixels else (1.0 if tolerance_pred_pixels == 0 else 0.0)
    distractor_negative = [row for row in negative if row['distractor_present']]
    clean_negative = [row for row in negative if not row['distractor_present']]
    return {
        'frames': len(rows), 'positive_frames': len(positive), 'negative_frames': len(negative),
        'tp': tp, 'fp': fp, 'fn': fn,
        'dice': 2 * tp / max(2 * tp + fp + fn, 1),
        'iou': tp / max(tp + fp + fn, 1),
        'recall': tp / max(total, 1),
        'candidate_coverage': sum(row['covered'] for row in rows) / max(sum(row['crack_pixels'] for row in rows), 1),
        'missed_positive_frames': sum(row['covered'] == 0 for row in positive),
        'mean_cameras': _mean([len(row['cameras']) for row in rows]),
        'zero_camera_frames': sum(not row['cameras'] for row in rows),
        'negative_zero_camera_skip_rate': sum(not row['cameras'] for row in negative) / max(len(negative), 1),
        'negative_triggered_frames': sum(bool(row['cameras']) for row in negative),
        'macro_dice': _mean([_frame_metric(row, 'dice') for row in rows]),
        'macro_cldice': _mean(positive_cldice),
        'tolerance_f1': 2 * tolerance_precision * tolerance_recall / max(tolerance_precision + tolerance_recall, 1e-12),
        'tolerance_precision': tolerance_precision, 'tolerance_recall': tolerance_recall,
        'neg_fpr_ge50': sum(row['negative_component_ge50'] for row in negative) / max(len(negative), 1),
        'neg_fpr_ge1': sum(row['negative_component_ge1'] for row in negative) / max(len(negative), 1),
        'neg_fpr_ge50_distractor': sum(row['negative_component_ge50'] for row in distractor_negative) / max(len(distractor_negative), 1),
        'neg_fpr_ge1_distractor': sum(row['negative_component_ge1'] for row in distractor_negative) / max(len(distractor_negative), 1),
        'neg_fpr_ge50_clean': sum(row['negative_component_ge50'] for row in clean_negative) / max(len(clean_negative), 1),
        'neg_fpr_ge1_clean': sum(row['negative_component_ge1'] for row in clean_negative) / max(len(clean_negative), 1),
        'worst_positive_coverage': min((row['covered'] / max(row['crack_pixels'], 1) for row in positive), default=None),
    }


def _frame_counts(row):
    return np.asarray([row['tp'], row['fp'], row['fn']], dtype=np.int64)


def paired_bootstrap(rows_a, rows_b, metric='micro_dice', *, draws=BOOTSTRAP, seed=SEED):
    if metric != 'micro_dice':
        raise ValueError(f'Unsupported bootstrap metric: {metric}')
    counts_a = np.stack([_frame_counts(row) for row in rows_a])
    counts_b = np.stack([_frame_counts(row) for row in rows_b])
    if counts_a.shape != counts_b.shape:
        raise ValueError(f'Frame counts differ: {counts_a.shape} and {counts_b.shape}')
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(counts_a), size=(draws, len(counts_a)))
    sampled_a = counts_a[indices].sum(axis=1)
    sampled_b = counts_b[indices].sum(axis=1)
    dice_a = 2 * sampled_a[:, 0] / np.maximum(2 * sampled_a[:, 0] + sampled_a[:, 1] + sampled_a[:, 2], 1)
    dice_b = 2 * sampled_b[:, 0] / np.maximum(2 * sampled_b[:, 0] + sampled_b[:, 1] + sampled_b[:, 2], 1)
    samples = dice_a - dice_b
    total_a = counts_a.sum(axis=0)
    total_b = counts_b.sum(axis=0)
    mean = 2 * total_a[0] / max(2 * total_a[0] + total_a[1] + total_a[2], 1)
    mean -= 2 * total_b[0] / max(2 * total_b[0] + total_b[1] + total_b[2], 1)
    macro_differences = np.asarray([_frame_metric(a, 'dice') - _frame_metric(b, 'dice')
                                    for a, b in zip(rows_a, rows_b, strict=True)])
    macro_samples = macro_differences[indices].mean(axis=1)
    ci95 = [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]
    macro_ci95 = [float(np.quantile(macro_samples, .025)), float(np.quantile(macro_samples, .975))]
    return {'metric': 'micro_dice', 'mean': float(mean), 'ci95': ci95, 'ci': ci95,
            'macro_dice': {'mean': float(macro_differences.mean()), 'ci95': macro_ci95},
            'draws': draws, 'seed': seed,
            'ci_crosses_zero': bool(ci95[0] <= 0 <= ci95[1]),
            'macro_dice_ci_crosses_zero': bool(macro_ci95[0] <= 0 <= macro_ci95[1])}

def route_records(records, ranker, segmenter, grid, device, *, source, modes):
    return evaluate_routes(records, ranker, segmenter, grid, device, source=source,
                           operating_point=V10_OPERATING_POINT, modes=modes)


def report_from_frames(frames_by_domain):
    summary = {domain: {mode: summarize_route(rows) for mode, rows in modes.items()}
               for domain, modes in frames_by_domain.items()}
    combined = {mode: frames_by_domain['A'][mode] + frames_by_domain['C'][mode]
                for mode in frames_by_domain['A']}
    summary['A+C'] = {mode: summarize_route(rows) for mode, rows in combined.items()}
    comparisons = {}
    for domain in (*SPLITS, 'A+C'):
        rows = combined if domain == 'A+C' else frames_by_domain[domain]
        comparisons[domain] = {
            'v10_gate_minus_full_tile_gate': paired_bootstrap(rows['v10_gate'], rows['full_tile_gate']),
            'v10_gate_minus_full': paired_bootstrap(rows['v10_gate'], rows['full']),
            'v10_gate_minus_grid_top6': paired_bootstrap(rows['v10_gate'], rows['grid_top6']),
        }
    return summary, comparisons


def _normalize_old_frames(frames):
    return [{key: row.get(key) for key in ('group', 'cameras', 'covered', 'crack_pixels', 'tp', 'fp')} for row in frames]


def regression_check(device):
    ranker, _ = load_ranker(REGRESSION_V10_CHECKPOINT, device)
    segmenter, _, _ = load_segmenter_checkpoint(REGRESSION_V4_CHECKPOINT, device)
    old = json.loads(REGRESSION_REFERENCE.read_text(encoding='utf-8'))
    records = load_manifest(MANIFEST)
    report = {'reference': str(REGRESSION_REFERENCE),
              'checkpoint_ranker': str(REGRESSION_V10_CHECKPOINT),
              'checkpoint_segmenter': str(REGRESSION_V4_CHECKPOINT),
              'splits': {}, 'passed': True}
    for label, split in (('B-val', 'val'), ('B-test', 'test')):
        split_records = [row for row in records if row['split'] == split]
        split_report = {'frames': len(split_records), 'modes': {}}
        route_options = (
            ('top6', 'top6', {'topk': 6}),
            ('rank_topk_4', 'top4', {'topk': 4}),
            ('prob_03', 'prob_03', {'prob_threshold': 0.3, 'max_cameras': 6}),
            ('prob_gap', 'prob_gap', {'prob_threshold': 0.3, 'gap_threshold': 5.0, 'gap_mode': 'first', 'max_cameras': 6}),
            ('full', 'full', {}),
        )
        for mode, old_mode, options in route_options:
            rows = []
            for record in split_records:
                images = load_frame(record, device, SOURCE)
                truth = {camera: read_mask(SOURCE, record, camera) for camera in ORDER}
                masks = segment_cameras(images, None if mode == 'full' else ranker, segmenter, **options)
                row = {'group': record['group'], 'cameras': list(masks),
                       'covered': sum(record['tiles'][camera]['crack_pixels'] for camera in masks),
                       'crack_pixels': record['crack_pixels'], 'tp': 0, 'fp': 0, 'fn': 0}
                for camera, prediction in masks.items():
                    row['tp'] += int((prediction & truth[camera]).sum())
                    row['fp'] += int((prediction & ~truth[camera]).sum())
                    row['fn'] += int((~prediction & truth[camera]).sum())
                row['selected_fn'] = row['fn']
                row['fn'] += row['crack_pixels'] - row['covered']
                rows.append(row)
            new = dict(summarize(rows), frames=rows)
            gt_total = sum(row['crack_pixels'] for row in rows)
            tp_total = sum(row['tp'] for row in rows)
            fp_total = sum(row['fp'] for row in rows)
            values = dict(mean_cameras=new['mean_cameras'], candidate_coverage=new['candidate_coverage'],
                          missed_positive_frames=new['missed_positive_frames'],
                          dice=2 * tp_total / max(gt_total + tp_total + fp_total, 1),
                          tp=tp_total, fp=fp_total)
            expected = {key: old[split][old_mode][key] for key in ('mean_cameras', 'candidate_coverage', 'missed_positive_frames', 'dice')}
            expected['tp'] = sum(row['tp'] for row in old[split][old_mode]['frames'])
            expected['fp'] = sum(row['fp'] for row in old[split][old_mode]['frames'])
            errors = {key: abs(values[key] - expected[key]) for key in values}
            frame_equal = _normalize_old_frames(old[split][old_mode]['frames']) == _normalize_old_frames(new['frames'])
            passed = all(errors[key] <= 1e-4 for key in ('mean_cameras', 'candidate_coverage', 'missed_positive_frames', 'dice'))
            split_report['modes'][mode] = {'report_mode': old_mode, 'actual': values, 'expected': expected,
                                           'absolute_error': errors, 'frame_fields_exact': frame_equal, 'passed': passed}
            report['passed'] &= passed
        split_report['passed'] = all(mode['passed'] for mode in split_report['modes'].values())
        report['splits'][label] = split_report
    report['max_absolute_error'] = max(
        value for split in report['splits'].values() for mode in split['modes'].values()
        for value in mode['absolute_error'].values()
    )
    report['frame_fields_exact'] = all(
        mode['frame_fields_exact'] for split in report['splits'].values() for mode in split['modes'].values()
    )
    return report
@torch.inference_mode()
def zero_shot_report(ranker, segmenter, grid, device):
    modes = _default_modes(V10_OPERATING_POINT)
    all_results = {}
    records_by_split = {}
    reports = {}
    for label, (split, manifest, source) in SPLITS.items():
        records = load_manifest(manifest)
        selected = [record for record in records if record['split'] == split]
        records_by_split[label] = selected
        for record in selected:
            record['_source'] = str(source)
        reports[label] = route_records(selected, ranker, segmenter, grid, device, source=source, modes=modes)
    ac = reports['A']['v10_gate'] + reports['C']['v10_gate']
    ac_full = reports['A']['full_tile_gate'] + reports['C']['full_tile_gate']
    all_results, comparisons = report_from_frames(reports)
    external = summarize_route(ac)
    external_full = summarize_route(ac_full)
    robust = (external['dice'] >= external_full['dice'] - .01 and external['candidate_coverage'] >= .85
              and external['missed_positive_frames'] <= 5 and external['negative_zero_camera_skip_rate'] >= 10 / 19)
    collapse = (external['candidate_coverage'] < .70 or external['missed_positive_frames'] > 10
                or external['dice'] < external_full['dice'] - .03)
    status = 'Robust' if robust else ('Collapse' if collapse else 'Intermediate')
    branch_evidence = {}
    for domain in (*SPLITS, 'A+C'):
        diff = comparisons[domain]['v10_gate_minus_full_tile_gate']
        branch_evidence[domain] = {'mean_pp': 100 * diff['mean'], 'ci95_pp': [100 * x for x in diff['ci95']],
                                    'ci': diff['ci95'], 'crosses_zero': diff['ci_crosses_zero']}
    significant_positive = [domain for domain in SPLITS if branch_evidence[domain]['mean_pp'] >= 1.0 and branch_evidence[domain]['ci95_pp'][0] > 0]
    significant_negative = [domain for domain in SPLITS if branch_evidence[domain]['ci95_pp'][1] < 0]
    if len(significant_positive) >= 2 and any(domain in ('A', 'C', 'B-val', 'B-test') for domain in significant_positive):
        branch = 'A'
    elif significant_negative:
        branch = 'C'
    else:
        branch = 'B'
    manifests = {'B-val': MANIFEST, 'B-test': MANIFEST, 'A': EXTERNAL_MANIFEST, 'C': EXTERNAL_MANIFEST}
    calibration = {}
    for label, path in manifests.items():
        split = SPLITS[label][0]
        if label in ('B-val', 'B-test'):
            records = []
            for record in load_manifest(path):
                if record['split'] == split:
                    record['_source'] = str(SOURCE)
                    records.append(record)
        else:
            records = []
            for record in load_manifest(path):
                if record['split'] == split:
                    record['_source'] = str(EXTERNAL_SOURCE)
                    records.append(record)
        probs, targets = [], []
        for record in records:
            images = torch.from_numpy(np.stack([np.asarray(Image.open(Path(record['_source']) / '3_img' / f"{record['tiles'][c]['key']}.png").convert('RGB')) for c in ORDER]))
            tensor = images.permute(0, 3, 1, 2).to(device).float().div_(255)
            _, prob = ranker.rank_and_prob(tensor.unsqueeze(0))
            probs.append(prob[0].cpu())
            targets.extend(record['tiles'][c]['has_crack'] for c in ORDER)
            del images, tensor
            torch.cuda.empty_cache()
        p = torch.cat(probs).double().numpy()
        y = np.asarray(targets, dtype=np.float64)
        bins = np.linspace(0, 1, 11)
        ece = 0.0
        for left, right in zip(bins[:-1], bins[1:], strict=True):
            mask = (p >= left) & (p <= right if right == 1 else p < right)
            if mask.any():
                ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
        calibration[label] = {'frames': len(records),
                               'ece': float(ece), 'nll': float(-np.mean(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))),
                               'brier': float(np.mean((p - y) ** 2)),
                               'positive_probability_mean': float(p[y > .5].mean()) if (y > .5).any() else None,
                               'negative_probability_mean': float(p[y < .5].mean()) if (y < .5).any() else None,
                               'positive_probability_p50': float(np.quantile(p[y > .5], .5)) if (y > .5).any() else None,
                               'negative_probability_p50': float(np.quantile(p[y < .5], .5)) if (y < .5).any() else None,
                               'positive_probability_p95': float(np.quantile(p[y > .5], .95)) if (y > .5).any() else None,
                               'negative_probability_p95': float(np.quantile(p[y < .5], .95)) if (y < .5).any() else None}
    return {'protocol': 'P0-3 frozen zero-shot', 'operating_point': V10_OPERATING_POINT,
            'regression_operating_point': REPORT_V10_OPERATING_POINT,
            'regression_reference': 'camera_cascade_v10_p030_stage2_v4_oof_20261208.json',
            'regression_contract': {'ranker_checkpoint': str(REGRESSION_V10_CHECKPOINT),
                                   'segmenter_checkpoint': str(REGRESSION_V4_CHECKPOINT),
                                   'reference_operating_point': REPORT_V10_OPERATING_POINT},
            'p0_3_checkpoint_policy': {'ranker_checkpoint': str(V10_CHECKPOINT),
                                       'segmenter_checkpoint': str(V4_CHECKPOINT),
                                       'ranker_source': 'last_ema.pt required because OOF calibration and official reports use epoch-65 EMA weights',
                                       'segmenter_source': 'last_ema.pt required because v4 directory has no best.pt'},
            'domains': all_results, 'paired_bootstrap': comparisons,
            'per_frame': {domain: rows for domain, rows in reports.items() if domain != 'A+C'},
            'branch_evidence': branch_evidence, 'branch': branch, 'robustness_status': status,
            'robust_criteria': {'dice_gap_pp': 100 * (external['dice'] - external_full['dice']),
                                'candidate_coverage': external['candidate_coverage'],
                                'missed_positive_frames': external['missed_positive_frames'],
                                'negative_zero_camera_skip_rate': external['negative_zero_camera_skip_rate'],
                                'robust': robust, 'collapse': collapse},
            'calibration_drift': calibration,
            'negative_distractor_summary': {domain: {'negative_frames': all_results[domain]['v10_gate']['negative_frames'],
                                                       'distractor_negative_frames': sum(row['distractor_present'] for row in reports[domain]['v10_gate'] if row['crack_pixels'] == 0)}
                                             for domain in SPLITS}}


def c2_improves(full, gate):
    delta_f = full['fp'] - gate['fp']
    delta_t = full['tp'] - gate['tp']
    if delta_t < 0 or delta_f < 0 or gate['fn'] - full['fn'] != delta_t:
        raise ValueError('C2 count identity failed')
    return delta_f * full['tp'] > delta_t * (full['tp'] + full['fp'] + full['fn'])


@torch.inference_mode()
def switching_report(segmenter_entries, records_by_split, sources, ranker, device):
    points = []
    for model_name, path in segmenter_entries.items():
        segmenter, arch, state = load_segmenter_checkpoint(path, device)
        pixel = state.get('oof_operating_point', {}).get('pixel_threshold', .5)
        tile = state.get('oof_operating_point', {}).get('tile_threshold', 0.0)
        for domain in SPLITS:
            output = evaluate_routes(records_by_split[domain], ranker, segmenter, None, device,
                                     source=sources[domain], operating_point=V10_OPERATING_POINT,
                                     modes=('full_tile_gate', 'v10_gate'))
            full = summarize_route(output['full_tile_gate'])
            gate = summarize_route(output['v10_gate'])
            df = full['fp'] - gate['fp']
            dt = full['tp'] - gate['tp']
            dn = gate['fn'] - full['fn']
            if dn != dt:
                raise ValueError(f'C2 identity failed for {model_name} on {domain}: delta_N={dn}, delta_T={dt}')
            dice_full = 2 * full['tp'] / max(2 * full['tp'] + full['fp'] + full['fn'], 1)
            dice_gate = 2 * gate['tp'] / max(2 * gate['tp'] + gate['fp'] + gate['fn'], 1)
            threshold = 2 / dice_full - 1 if dice_full > 0 else None
            ratio = df / dt if dt else (math.inf if df > 0 else None)
            log_norm = math.log10(ratio / threshold) if ratio is not None and math.isfinite(ratio) and ratio > 0 and threshold is not None else (math.inf if ratio == math.inf and threshold is not None else None)
            predicted = c2_improves(full, gate)
            observed = (2 * gate['tp'] * (2 * full['tp'] + full['fp'] + full['fn'])
                        > 2 * full['tp'] * (2 * gate['tp'] + gate['fp'] + gate['fn']))
            points.append({'model': model_name, 'architecture': arch, 'domain': domain, 'checkpoint': str(path),
                           'pixel_threshold': pixel, 'tile_threshold': tile,
                           'T_full': full['tp'], 'F_full': full['fp'], 'N_full': full['fn'],
                           'T_gate': gate['tp'], 'F_gate': gate['fp'], 'N_gate': gate['fn'],
                           'delta_F': df, 'delta_T': dt, 'delta_N': dn,
                           'Dice_full': dice_full, 'Dice_gate': dice_gate, 'delta_Dice': dice_gate - dice_full,
                           'ratio': ratio, 'threshold': threshold, 'log_norm_ratio': log_norm,
                           'identity_ok': dn == dt, 'predicted_improvement': predicted,
                           'observed_improvement': observed, 'sign_ok': predicted == observed})
        del segmenter
        gc.collect()
        torch.cuda.empty_cache()
    main_points = [point for point in points if point['model'] in REGISTRY]
    return {'protocol': 'P0-4 C2 switching condition', 'operating_point': V10_OPERATING_POINT,
            'points': points, 'main_points': len(main_points),
            'extra_points': len(points) - len(main_points),
            'all_identity_ok': all(point['identity_ok'] for point in points),
            'all_sign_ok': all(point['sign_ok'] for point in points),
            'main_all_sign_ok': all(point['sign_ok'] for point in main_points)}


@torch.inference_mode()
def flops_and_latency(ranker, v4, grid, device, records, source):
    results = {'protocol': 'P0-5 latency and FLOPs', 'models': {}, 'routes': {}, 'stage1': {}}
    from torch.utils.flop_counter import FlopCounterMode
    stage1_input = torch.rand(1, 12, 3, 256, 256, device=device)
    with torch.inference_mode():
        ranker.rank_and_prob(stage1_input)
    torch.cuda.synchronize(device)
    stage1_times = []
    for _ in range(20):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.inference_mode():
            ranker.rank_and_prob(stage1_input)
        torch.cuda.synchronize(device)
        stage1_times.append((time.perf_counter() - started) * 1000)
    with FlopCounterMode(display=False) as counter:
        with torch.inference_mode():
            ranker.rank_and_prob(stage1_input)
    results['stage1']['v10'] = {'params': sum(p.numel() for p in ranker.parameters()),
                                 'latency_ms': distribution(stage1_times),
                                 'flops_batch_1_12cam_256x256': int(counter.get_total_flops()),
                                 'input_shape': [1, 12, 3, 256, 256]}
    results['stage1']['v11_shufflenet'] = {'status': 'unavailable',
        'reason': 'current worktree camera_ranker.py lacks shufflenet_x1_0; shared checkpoint architecture requires it'}
    for name, path in REGISTRY.items():
        model, arch, state = load_segmenter_checkpoint(path, device)
        batch = torch.rand(1, 3, 512, 512, device=device)
        for _ in range(3):
            with torch.inference_mode():
                if hasattr(model, 'predict_probs'):
                    model.predict_probs(batch)
                else:
                    model(batch)
        torch.cuda.synchronize(device)
        times = []
        for _ in range(20):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            with torch.inference_mode():
                if hasattr(model, 'predict_probs'):
                    model.predict_probs(batch)
                else:
                    model(batch)
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - start) * 1000)
        flops = {'error': 'unsupported'}
        try:
            with FlopCounterMode(display=False) as counter:
                with torch.inference_mode():
                    if hasattr(model, 'predict_probs'):
                        model.predict_probs(batch)
                    else:
                        model(batch)
            flops = int(counter.get_total_flops())
        except Exception as error:
            flops = {'error': str(error)}
        results['models'][name] = {'architecture': arch, 'checkpoint': str(path),
                                   'params': sum(p.numel() for p in model.parameters()),
                                   'latency_ms': distribution(times), 'flops_single_512': flops,
                                   'pixel_threshold': float(state.get('oof_operating_point', {}).get('pixel_threshold', .5)),
                                   'tile_threshold': float(state.get('oof_operating_point', {}).get('tile_threshold', 0.0))}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    samples = []
    for record in records[:5]:
        images = []
        for camera in ORDER:
            with Image.open(source / '3_img' / f"{record['tiles'][camera]['key']}.png") as image:
                images.append(np.asarray(image.convert('RGB')))
        gpu_images = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device).float().div_(255)
        with torch.inference_mode():
            rank, _ = ranker.rank_and_prob(gpu_images.unsqueeze(0))
            selected = int(torch.topk(rank[0], 6).numel())
        for _ in range(3):
            with torch.inference_mode():
                ranker.rank_and_prob(gpu_images.unsqueeze(0))
                v4.predict_probs(gpu_images[:1])
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            ranker.rank_and_prob(gpu_images.unsqueeze(0))
        torch.cuda.synchronize(device)
        t1 = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        with torch.inference_mode():
            v4.predict_probs(gpu_images[:1])
        torch.cuda.synchronize(device)
        t2 = (time.perf_counter() - start) * 1000
        samples.append({'t1_ms': t1, 't2_single_ms': t2, 'mean_selected': selected,
                        'break_even_selected': 12 - t1 / max(t2, 1e-12),
                        'compute_condition_met': t1 < (12 - selected) * t2})
    results['routes']['summary'] = {key: distribution([sample[key] for sample in samples])
                                    for key in ('t1_ms', 't2_single_ms', 'mean_selected', 'break_even_selected')}
    results['routes']['compute_condition_rate'] = _mean([float(sample['compute_condition_met']) for sample in samples])
    return results
@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--regression-output', type=Path, default=None)
    parser.add_argument('--skip-regression', action='store_true')
    parser.add_argument('--skip-latency', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_training(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    regression = ({'passed': None, 'status': 'skipped'} if args.skip_regression
                  else regression_check(device))
    regression_path = args.regression_output or args.output_dir / 'p0_3_regression.json'
    write_json(regression_path, regression)
    if regression['passed'] is False:
        print(f'Regression warning: {regression_path}', flush=True)
    ranker, _ = load_ranker(V10_CHECKPOINT, device)
    grid, _ = load_ranker(GRID_CHECKPOINT, device)
    v4, _, _ = load_segmenter_checkpoint(V4_CHECKPOINT, device)
    zero = zero_shot_report(ranker, v4, grid, device)
    write_json(args.output_dir / 'p0_3_external_zeroshot.json', zero)
    del v4
    gc.collect()
    torch.cuda.empty_cache()
    del grid
    gc.collect()
    torch.cuda.empty_cache()
    records_by_split = {}
    sources = {}
    for label, (split, manifest, source) in SPLITS.items():
        records_by_split[label] = [record for record in load_manifest(manifest) if record['split'] == split]
        sources[label] = source
    switching = switching_report({**REGISTRY, **EXTRAS}, records_by_split, sources, ranker, device)
    write_json(args.output_dir / 'p0_4_switching_condition.json', switching)
    if not args.skip_latency:
        v4_latency, _, _ = load_segmenter_checkpoint(V4_CHECKPOINT, device)
        latency = flops_and_latency(ranker, v4_latency, None, device, records_by_split['B-val'], SOURCE)
        del v4_latency
        gc.collect()
        torch.cuda.empty_cache()
        write_json(args.output_dir / 'p0_5_latency_and_flops.json', latency)
    print(json.dumps({'regression': regression['passed'], 'status': zero['robustness_status'], 'branch': zero['branch'],
                      'switching_points': switching['main_points'], 'sign_ok': switching['all_sign_ok']}, indent=2))


if __name__ == '__main__':
    main()





