"""Calibrate camera selection on Tunnel B validation and check the frozen threshold."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.camera_cascade import segment_cameras, select_cameras
from src.dynamic_roi import MobileNetV3SmallGridRanker
from src.experiment import configure_training, write_json
from src.mobilenet_unet import MobileNetV3LargeRefineUNet
from src.tile_geometry import ORDER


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
    total = sum(row['crack_pixels'] for row in positive)
    result = dict(mean_cameras=sum(len(row['cameras']) for row in rows) / len(rows),
                  candidate_coverage=sum(row['covered'] for row in rows) / max(total, 1),
                  missed_positive_frames=sum(row['covered'] == 0 for row in positive),
                  positive_frames=len(positive),
                  worst_positive_coverage=min((r['covered'] / r['crack_pixels'] for r in positive), default=None),
                  zero_camera_frames=sum(not row['cameras'] for row in rows))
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
    # The selected set changes only at an observed score.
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


def evaluate(records, ranker, segmenter, device, threshold):
    modes = {'top6': (ranker, {'topk': 6}), 'dynamic': (ranker, {'threshold': threshold}),
             'full': (None, {})}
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


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    configure_training(42)
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    ranker = MobileNetV3SmallGridRanker(False).to(device).eval()
    segmenter = MobileNetV3LargeRefineUNet(False).to(device).eval()
    for model, run in ((ranker, 'dynamic_roi_grid_v1'), (segmenter, 'tack_mobilenetv3_large_refine_v1')):
        path = ROOT / 'outputs/runs' / run / 'best.pt'
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    records = json.loads(MANIFEST.read_text())['records']
    val = [record for record in records if record['split'] == 'val']
    test = [record for record in records if record['split'] == 'test']
    scores = [ranker(load_frame(record, device).unsqueeze(0))[0].cpu() for record in val]
    best, trials = calibrate(val, scores)
    report = dict(calibration=best, sweep=trials,
                  val=evaluate(val, ranker, segmenter, device, best['threshold']),
                  test=evaluate(test, ranker, segmenter, device, best['threshold']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    for split in ('val', 'test'):
        print(split, {mode: {k: v for k, v in result.items() if k != 'frames'}
                      for mode, result in report[split].items()})


if __name__ == '__main__':
    main()
