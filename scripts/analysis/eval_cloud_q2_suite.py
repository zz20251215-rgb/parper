import argparse
import json
import math
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cascade import benchmark_camera_cascade as cascade
from scripts.stage2.train_stage2 import build_stage2_model
from src.stage1.camera_ranker import CrossCameraEvidenceRanker
from src.core.tile_geometry import ORDER

THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30)
OPERATING_POINT = dict(prob_threshold=0.30, gap_threshold=5.0, gap_mode='first', max_cameras=6)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load_model(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    architecture = state.get('architecture')
    if isinstance(architecture, dict):
        model = CrossCameraEvidenceRanker(pretrained=False, **architecture)
        stage = 1
    elif state.get('model_config'):
        config = state['model_config']
        model = build_stage2_model(config.get('model_name', architecture), pretrained=False, model_config=config)
        stage = 2
    else:
        model, _, state = cascade.load_segmenter_checkpoint(path, device)
        return model, 2, state
    model.load_state_dict(state['model'], strict=True)
    return model.to(device).eval(), stage, state


class SegmenterAdapter(nn.Module):
    def __init__(self, model, pixel_threshold, tile_threshold):
        super().__init__()
        self.model = model
        self.calibrated_pixel_threshold = torch.tensor(pixel_threshold)
        self.calibrated_tile_threshold = torch.tensor(tile_threshold)

    def forward(self, images):
        return self.model(images)

    def predict_probs(self, images):
        if hasattr(self.model, 'predict_probs'):
            return self.model.predict_probs(images)
        probabilities = self.model(images)[:, 0].float().sigmoid()
        return probabilities, torch.ones(len(images), device=images.device)


class RankerAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def rank_and_prob(self, images):
        if self.model.dual_head:
            return self.model.rank_and_prob(images)
        scores = self.model(images)
        return scores, scores.sigmoid()


def summarize(rows):
    tp, fp, fn = (sum(row[key] for row in rows) for key in ('tp', 'fp', 'fn'))
    positive = [row for row in rows if row['crack_pixels']]
    negative = [row for row in rows if not row['crack_pixels']]
    pred = sum(row['tolerance_pred_pixels'] for row in rows)
    truth = sum(row['tolerance_gt_pixels'] for row in rows)
    precision = sum(row['tolerance_tp_pred'] for row in rows) / pred if pred else float(truth == 0)
    recall = sum(row['tolerance_tp_gt'] for row in rows) / truth if truth else float(pred == 0)
    cldice = [v for row in positive for v in row['positive_cldice']]
    return dict(frames=len(rows), positive_frames=len(positive), negative_frames=len(negative),
                tp=tp, fp=fp, fn=fn, dice=2*tp/max(2*tp+fp+fn, 1), iou=tp/max(tp+fp+fn, 1),
                cldice=sum(cldice)/len(cldice) if cldice else None,
                tolerance_f1=2*precision*recall/max(precision+recall, 1e-12),
                candidate_coverage=sum(row['covered'] for row in rows)/max(sum(row['crack_pixels'] for row in rows), 1),
                missed_positive_frames=sum(row['covered'] == 0 for row in positive),
                mean_cameras=sum(len(row['cameras']) for row in rows)/max(len(rows), 1),
                negative_skip_rate=sum(not row['cameras'] for row in negative)/len(negative) if negative else None,
                neg_fpr_ge50=sum(row['negative_component_ge50'] for row in negative)/len(negative) if negative else None,
                neg_fpr_ge1=sum(row['negative_component_ge1'] for row in negative)/len(negative) if negative else None)


def switching_point(model, domain, full, gate):
    t, f, n = (full[key] for key in ('tp', 'fp', 'fn'))
    tg, fg, ng = (gate[key] for key in ('tp', 'fp', 'fn'))
    dt, df = t-tg, f-fg
    if dt < 0 or df < 0 or ng-n != dt:
        raise ValueError(f'C2 计数恒等式失败: {model}/{domain}')
    polynomial = df*t - dt*(t+f+n)
    denominator_full, denominator_gate = 2*t+f+n, 2*tg+fg+ng
    numerator = 2*tg*denominator_full - 2*t*denominator_gate
    if numerator != 2*polynomial:
        raise ValueError(f'C2 精确切换恒等式失败: {model}/{domain}')
    predicted_sign = (polynomial > 0) - (polynomial < 0)
    observed_sign = (numerator > 0) - (numerator < 0)
    if predicted_sign != observed_sign:
        raise ValueError(f'C2 符号失败: {model}/{domain}')
    threshold = (t+f+n)/t if t else None
    ratio = df/dt if dt else None
    log_ratio = math.log10(ratio/threshold) if ratio and threshold else None
    return dict(model=model, domain=domain, T_full=t, F_full=f, N_full=n, T_gate=tg, F_gate=fg, N_gate=ng,
                delta_F=df, delta_T=dt, delta_N=ng-n, Dice_full=2*t/max(denominator_full, 1),
                Dice_gate=2*tg/max(denominator_gate, 1), threshold=threshold, ratio=ratio,
                log_norm_ratio=log_ratio, zero_delta_T=dt == 0, identity_ok=True, sign_ok=True,
                predicted_sign=predicted_sign, observed_sign=observed_sign)


def merge_history(path):
    if path is None:
        return []
    points = []
    seen = set()
    for row in read_json(path)['points']:
        key = row['model'], row['domain']
        if key in seen:
            raise ValueError(f'C2 重复历史点: {key}')
        seen.add(key)
        full = dict(zip(('tp', 'fp', 'fn'), (row['T_full'], row['F_full'], row['N_full'])))
        gate = dict(zip(('tp', 'fp', 'fn'), (row['T_gate'], row['F_gate'], row['N_gate'])))
        points.append(switching_point(*key, full, gate))
    return points


@torch.inference_mode()
def calibrate_bval(model, records, source, device):
    thresholds = [value/20 for value in range(1, 20)]
    totals = torch.zeros(len(thresholds), 3, dtype=torch.int64, device=device)
    adapter = SegmenterAdapter(model, .5, 0.)
    for record in records:
        images = cascade.load_frame(record, device, source)
        for index, camera in enumerate(ORDER):
            probability, _ = adapter.predict_probs(images[index:index+1])
            truth = cascade.read_mask(source, record, camera).to(device)
            prediction = probability[0][None] >= torch.tensor(thresholds, device=device)[:, None, None]
            totals[:, 0] += (prediction & truth).sum((1, 2))
            totals[:, 1] += (prediction & ~truth).sum((1, 2))
            totals[:, 2] += (~prediction & truth).sum((1, 2))
    dice = 2*totals[:, 0]/(2*totals[:, 0]+totals[:, 1]+totals[:, 2]).clamp_min(1)
    best = int(dice.argmax())
    return dict(pixel_threshold=thresholds[best], tile_threshold=0., source='B-val',
                frames=[r['group'] for r in records], dice=float(dice[best]))


def heldout_records(split_record, records):
    heldout = split_record['heldout_test_frames']
    training = split_record['train_frames']
    expected = [row['group'] for row in records if row['split'] == 'tunnel_c'][-23:]
    if len(heldout) != 23 or len(set(heldout)) != 23 or heldout != expected or set(heldout) & set(training):
        raise ValueError('Tunnel C 留出集必须为固定 23 帧，且与训练帧不重叠')
    by_group = {row['group']: row for row in records if row['split'] == 'tunnel_c'}
    return [by_group[group] for group in heldout]


def routes(model, ranker, records, source, device, pixel, tile, point, modes):
    result = cascade.evaluate_routes(records, RankerAdapter(ranker), SegmenterAdapter(model, pixel, tile),
                                     None, device, source=source, operating_point=point, modes=modes)
    summaries = {name: summarize(rows) for name, rows in result.items()}
    by_group = {record['group']: record for record in records}
    total_positive_cameras = sum(record['tiles'][camera]['crack_pixels'] > 0 for record in records for camera in ORDER)
    for name, rows in result.items():
        selected_positive_cameras = sum(by_group[row['group']]['tiles'][camera]['crack_pixels'] > 0
                                        for row in rows for camera in row['cameras'])
        summaries[name]['positive_camera_recall'] = selected_positive_cameras / max(total_positive_cameras, 1)
    return summaries


def recalibrate(ranker, segmenter, domains, device):
    scans = {}
    pixel = float(getattr(segmenter, 'calibrated_pixel_threshold', .5))
    tile = float(getattr(segmenter, 'calibrated_tile_threshold', 0.))
    for domain in ('A', 'C'):
        records, source = domains[domain]
        scans[domain] = []
        for threshold in THRESHOLDS:
            point = dict(OPERATING_POINT, prob_threshold=threshold)
            metrics = routes(segmenter, ranker, records, source, device, pixel, tile, point, ('v10_gate',))['v10_gate']
            scans[domain].append(dict(prob_threshold=threshold, **metrics))
    cross = {}
    for calibration, test in (('A', 'C'), ('C', 'A')):
        candidates = [row for row in scans[calibration] if row['neg_fpr_ge1'] == 0]
        status = 'zero_negative_fpr' if candidates else 'zero_negative_fpr_unavailable'
        selected = max(candidates or scans[calibration], key=lambda row: (row['candidate_coverage'], -row['mean_cameras']))
        tested = next(row for row in scans[test] if row['prob_threshold'] == selected['prob_threshold'])
        cross[f'{calibration}_to_{test}'] = dict(calibration_domain=calibration, test_domain=test,
                                                selection_status=status, calibration=selected, test=tested)
    return dict(scans=scans, cross_calibration=cross, training=False)


@torch.inference_mode()
def model_cost(model, device):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as counter:
        model(torch.zeros(1, 3, 512, 512, device=device))
    return dict(parameters=sum(p.numel() for p in model.parameters()), tile_flops=counter.get_total_flops(),
                input_shape=[1, 3, 512, 512])


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=cascade.SOURCE)
    parser.add_argument('--manifest', type=Path, default=cascade.MANIFEST)
    parser.add_argument('--external-source', type=Path, default=cascade.EXTERNAL_SOURCE)
    parser.add_argument('--external-manifest', type=Path, default=cascade.EXTERNAL_MANIFEST)
    parser.add_argument('--ranker-checkpoint', type=Path, default=cascade.V10_CHECKPOINT)
    parser.add_argument('--segmenter-checkpoint', type=Path, default=cascade.V4_CHECKPOINT)
    parser.add_argument('--history-c2', type=Path)
    parser.add_argument('--min-c2-points', type=int, default=52)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--require-complete', action='store_true', default=False)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    paths = sorted(args.runs_root.rglob('last_ema.pt'))
    points = merge_history(args.history_c2)
    summary = dict(smoke=args.smoke, complete=False, missing=[], stage1={}, stage2={}, fewshot={}, domains={})
    if not paths:
        summary['missing'].append('runs:last_ema.pt')
        finish_reports(args, summary, points)
        return summary
    for name, path in (('manifest', args.manifest), ('external_manifest', args.external_manifest)):
        if not path.is_file():
            summary['missing'].append(f'{name}:{path}')
    if summary['missing']:
        finish_reports(args, summary, points)
        return summary
    external = cascade.load_manifest(args.external_manifest)
    domains = {}
    for name, split, manifest, source in (
        ('B-val', 'val', args.manifest, args.source), ('B-test', 'test', args.manifest, args.source),
        ('A', 'tunnel_a', args.external_manifest, args.external_source), ('C', 'tunnel_c', args.external_manifest, args.external_source),
    ):
        records = [r for r in cascade.load_manifest(manifest) if r['split'] == split]
        if not records:
            summary['missing'].append(f'domain:{name}:empty')
            finish_reports(args, summary, points)
            return summary
        domains[name] = (records[:1] if args.smoke else records, source)
    ranker = frozen = None
    if args.ranker_checkpoint.is_file():
        ranker, stage, _ = load_model(args.ranker_checkpoint, device)
        if stage != 1 or not ranker.dual_head:
            raise ValueError('冻结 Stage 1 必须为双头模型')
    else:
        summary['missing'].append(f'ranker_checkpoint:{args.ranker_checkpoint}')
    if args.segmenter_checkpoint.is_file():
        frozen, stage, _ = load_model(args.segmenter_checkpoint, device)
        if stage != 2:
            raise ValueError('冻结 Stage 2 必须为分割模型')
    else:
        summary['missing'].append(f'segmenter_checkpoint:{args.segmenter_checkpoint}')
    summary['domains'] = {k: [r['group'] for r in v[0]] for k, v in domains.items()}
    fixed_pixel = float(getattr(frozen, 'calibrated_pixel_threshold', .5))
    fixed_tile = float(getattr(frozen, 'calibrated_tile_threshold', 0.))
    for path in paths:
        name = path.parent.relative_to(args.runs_root).as_posix()
        print(f'[评测] {name}', flush=True)
        model, stage, state = load_model(path, device)
        if (stage == 1 and frozen is None) or (stage == 2 and (ranker is None or frozen is None)):
            summary['missing'].append(f'evaluation:{name}:frozen_checkpoint')
            del model
            continue
        metadata = {key: state.get(key) for key in ('architecture', 'model_config', 'calibration_source')}
        for filename in ('split_record.json', 'metrics.json'):
            if (path.parent/filename).exists():
                metadata[filename] = read_json(path.parent/filename)
        result = dict(checkpoint=str(path), metadata=metadata, domains={})
        if stage == 1:
            mode = 'v10_gate' if model.dual_head else 'rank_topk_6'
            result['routing'] = mode
            for domain, (records, source) in domains.items():
                result['domains'][domain] = routes(frozen, model, records, source, device, fixed_pixel, fixed_tile,
                                                   OPERATING_POINT, (mode,))[mode]
            summary['stage1'][name] = result
        else:
            calibration = calibrate_bval(model, *domains['B-val'], device)
            result.update(calibration=calibration, cost=model_cost(model, device))
            split_record = metadata.get('split_record.json', {})
            if state.get('model_config', {}).get('fewshot_k') is not None or split_record.get('fewshot_k') is not None:
                records = heldout_records(split_record, external)
                result['heldout_test_frames'] = [r['group'] for r in records]
                if args.smoke:
                    records = records[:1]
                evaluation_domains = {'C-heldout23': (records, args.external_source)}
                baseline_calibration = calibrate_bval(frozen, *domains['B-val'], device)
                result['k0_frozen_v4'] = {
                    protocol: routes(frozen, ranker, records, args.external_source, device, pixel,
                                     0., OPERATING_POINT, ('full_tile_gate', 'v10_gate'))
                    for protocol, pixel in (('bval_calibrated', baseline_calibration['pixel_threshold']), ('fixed_05', .5))
                }
                target = summary['fewshot']
            else:
                evaluation_domains = domains
                target = summary['stage2']
            for domain, (records, source) in evaluation_domains.items():
                result['domains'][domain] = {}
                for protocol, pixel in (('bval_calibrated', calibration['pixel_threshold']), ('fixed_05', .5)):
                    metrics = routes(model, ranker, records, source, device, pixel, 0., OPERATING_POINT,
                                     ('full_tile_gate', 'v10_gate'))
                    result['domains'][domain][protocol] = metrics
                    if protocol == 'bval_calibrated' and target is summary['stage2']:
                        points = [p for p in points if (p['model'], p['domain']) != (name, domain)]
                        points.append(switching_point(name, domain, metrics['full_tile_gate'], metrics['v10_gate']))
            target[name] = result
        del model
        finish_reports(args, summary, points, enforce=False)
    if ranker is not None and frozen is not None:
        r1 = recalibrate(ranker, frozen, domains, device)
        write_json(args.output_dir/'r1_recalibration.json', dict(smoke=args.smoke, **r1))
    finish_reports(args, summary, points)
    return summary


def finish_reports(args, summary, points, *, enforce=True):
    missing = [item for item in summary['missing'] if not item.startswith(('c2:', 'baseline:', 'smoke:'))]
    required_count = max(52, args.min_c2_points)
    if len(points) < required_count:
        missing.append(f'c2:points:{len(points)}/{required_count}')
    for baseline in ('deepcrack', 'deeplabv3plus', 'segformer_b0'):
        evaluated = set()
        for result in summary['stage2'].values():
            metadata = result['metadata']
            config = metadata.get('model_config') or {}
            if config.get('model_name', metadata.get('architecture')) == baseline:
                evaluated.update(result['domains'])
        for domain in ('B-val', 'B-test', 'A', 'C'):
            if domain not in evaluated:
                missing.append(f'baseline:{baseline}/{domain}')
    if args.smoke:
        missing.append('smoke:partial_frames')
    summary.update(complete=not missing, missing=missing)
    write_json(args.output_dir/'cloud_q2_eval_summary.json', summary)
    write_json(args.output_dir/'c2_52pt_switching.json', dict(
        points=points, count=len(points), all_identity_ok=all(p['identity_ok'] for p in points),
        all_sign_ok=all(p['sign_ok'] for p in points), smoke=args.smoke,
        complete=summary['complete'], missing=missing,
    ))
    if enforce and args.require_complete and missing:
        raise ValueError(f'评测结果不完整: {missing}')


if __name__ == '__main__':
    main()
