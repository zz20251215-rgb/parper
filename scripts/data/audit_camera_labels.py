"""Build Tunnel B water-label review sheets and inspect component box geometry."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.cascade.benchmark_camera_cascade import MANIFEST, ROOT, SOURCE
from scripts.legacy.train_multibox_gate import connected_boxes
from src.core.experiment import write_json
from src.core.tile_geometry import ORDER


def mask_for(record, camera):
    with Image.open(SOURCE / '3_mask' / f"{record['group']}_fuse_{camera}_1band.png") as mask:
        return np.array(mask)


def pixel_boxes(truth, size):
    height, width = truth.shape
    for cx, cy, w, h in sorted(connected_boxes(truth, min_size=size)):
        yield (math.floor((cx - w / 2) * width), math.floor((cy - h / 2) * height),
               math.ceil((cx + w / 2) * width), math.ceil((cy + h / 2) * height))


def box_stats(truth, boxes):
    covered = np.zeros_like(truth)
    height, width = truth.shape
    for x0, y0, x1, y1 in boxes:
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f'Box outside original image: {(x0, y0, x1, y1)}')
        covered[y0:y1, x0:x1] = True
    if (truth & ~covered).any():
        raise ValueError('Component boxes dropped marked crack pixels')
    return {'count': len(boxes), 'max_span': max((max(x1-x0, y1-y0) for x0,y0,x1,y1 in boxes), default=0),
            'union_pixels': int(covered.sum()), 'fill': float(truth.sum() / max(1, covered.sum()))}


def draw_boxes(image, boxes):
    panel = image.copy()
    draw = ImageDraw.Draw(panel)
    for x0, y0, x1, y1 in boxes:
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline='#ffe052', width=2)
    return panel


def make_sheets(rows, records, output, name):
    rows_per_sheet = 3
    for offset in range(0, len(rows), rows_per_sheet):
        batch = rows[offset:offset + rows_per_sheet]
        sheet = Image.new('RGB', (4 * 512, len(batch) * 544), '#111827')
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(batch):
            with Image.open(SOURCE / '3_img' / f"{row['id']}.png") as original:
                image = original.convert('RGB')
            mask = mask_for(records[row['group']], row['camera'])
            overlay = np.array(image)
            for value, color in ((40, (255, 66, 76)), (160, (43, 195, 255)), (200, (255, 166, 54))):
                marked = mask == value
                overlay[marked] = .45 * overlay[marked] + .55 * np.array(color)
            panels = (image, Image.fromarray(overlay), draw_boxes(image, row['tight_boxes']),
                      draw_boxes(image, row['context_boxes']))
            labels = (f"{row['id']}  {row['split']}",
                      f"crack {row['crack']} / water {row['water']} / leaching {row['leaching']}",
                      f"Tight boxes: {row['tight']['count']}", f"Context boxes: {row['context']['count']}")
            for j, (panel, label) in enumerate(zip(panels, labels, strict=True)):
                x, y = 512 * j, 544 * i
                draw.text((x + 8, y + 9), label, fill='white', font_size=18)
                sheet.paste(panel, (x, y + 30))
        sheet.save(output / f'{name}_{offset // rows_per_sheet + 1:02d}.jpg', quality=88)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = {r['group']: r for r in json.loads(MANIFEST.read_text())['records']}
    rows = []
    for record in records.values():
        for camera in ORDER:
            tile = record['tiles'][camera]
            mask = mask_for(record, camera)
            truth = mask == 40
            if mask.shape != (512, 512) or int(truth.sum()) != tile['crack_pixels']:
                raise ValueError(f"Mask disagrees with manifest for {tile['key']}")
            tight, context = list(pixel_boxes(truth, 1)), list(pixel_boxes(truth, 32))
            rows.append(dict(id=tile['key'], group=record['group'], camera=camera, split=record['split'],
                             crack=int(truth.sum()), water=int((mask == 160).sum()),
                             leaching=int((mask == 200).sum()), tight_boxes=tight, context_boxes=context,
                             tight=box_stats(truth, tight), context=box_stats(truth, context)))

    saved = ROOT / 'outputs/runs/legacy/camera_classifier_mobile_512_s42/results.json'
    baseline = json.loads(saved.read_text())
    scores = dict(zip(baseline['groups']['val'], baseline['checkpoints']['best']['splits']['val']['scores'], strict=True))
    for row in rows:
        if row['split'] == 'val':
            row['baseline_score'] = scores[row['group']][ORDER.index(row['camera'])]
    water = sorted((r for r in rows if r['water']), key=lambda r: (r['split'] != 'val', r['group'], r['camera']))
    val_dry = [r for r in rows if r['split'] == 'val' and not r['water']]
    high_negative = sorted((r for r in val_dry if not r['crack']), key=lambda r: -r['baseline_score'])[:6]
    low_positive = sorted((r for r in val_dry if r['crack']), key=lambda r: r['baseline_score'])[:6]
    development_positive = [r for r in rows if r['crack'] and r['split'] != 'test']
    smallest = sorted(development_positive, key=lambda r: r['crack'])[:3]
    fragmented = sorted(development_positive, key=lambda r: -r['tight']['count'])[:3]
    loose = sorted((r for r in development_positive if r['tight']['max_span'] >= 96),
                   key=lambda r: r['tight']['fill'])[:3]
    cohorts = {'water': water, 'high_negative': high_negative, 'low_positive': low_positive,
               'smallest': smallest, 'fragmented': fragmented, 'loose': loose}
    write_json(args.output / 'geometry.json', {'samples': rows,
               'cohorts': {name: [r['id'] for r in cohort] for name, cohort in cohorts.items()}})
    for name, cohort in cohorts.items():
        make_sheets(cohort, records, args.output, name)


if __name__ == '__main__':
    main()
