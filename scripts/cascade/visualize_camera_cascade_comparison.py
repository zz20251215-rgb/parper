"""Render side-by-side 12-camera ranked routing sheets for grid, v8, v9_oof, and v10_oof."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cascade.benchmark_camera_cascade import MANIFEST, SOURCE, _build_ranker_from_checkpoint, load_frame
from src.cascade.camera_cascade import select_cameras
from src.core.experiment import configure_training, write_json
from src.core.tile_geometry import ORDER


BG = (15, 23, 42)
PANEL_LINE = (30, 41, 59)
TEXT_MAIN = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
GREEN = (52, 211, 153)
ORANGE = (245, 158, 11)
RED = (244, 63, 94)
CYAN = (56, 189, 248)
BORDER_IDLE = (51, 65, 85)


def load_fonts():
    bold_path = Path('C:/Windows/Fonts/msyhbd.ttc')
    reg_path = Path('C:/Windows/Fonts/msyh.ttc')
    if bold_path.exists() and reg_path.exists():
        return dict(
            title=ImageFont.truetype(str(bold_path), 28),
            sub=ImageFont.truetype(str(reg_path), 16),
            row=ImageFont.truetype(str(bold_path), 19),
            stat=ImageFont.truetype(str(reg_path), 16),
            tile=ImageFont.truetype(str(bold_path), 14),
            tiny=ImageFont.truetype(str(reg_path), 12),
        )
    default = ImageFont.load_default()
    return {k: default for k in ('title', 'sub', 'row', 'stat', 'tile', 'tiny')}


def load_model_specs(device):
    specs = [
        dict(
            key='grid_top4',
            label='grid (top4)',
            checkpoint=ROOT / 'outputs/runs/legacy/dynamic_roi_grid_v1/best.pt',
            arch_override=None,
            select_kwargs=dict(topk=4),
        ),
        dict(
            key='v8_median_0_6',
            label='v8 (median_0_6, m=1.5)',
            checkpoint=ROOT / 'outputs/runs/stage1/cross_camera_ranker_v8/best.pt',
            arch_override=dict(backbone='large', context_block=True, strip_context=True, distractor_head=True),
            select_kwargs=dict(median_margin=1.5, min_cameras=0, max_cameras=6),
        ),
        dict(
            key='v9_oof_prob_gap',
            label='v9_oof (p>=0.15)',
            checkpoint=ROOT / 'outputs/runs/stage1/cross_camera_ranker_v9_oof/best.pt',
            arch_override=None,
            select_kwargs=None,
        ),
        dict(
            key='v10_oof_prob_gap',
            label='v10_oof (p>=0.03, gap=5.0)',
            checkpoint=ROOT / 'outputs/runs/stage1/cross_camera_ranker_v10_oof/last_ema.pt',
            arch_override=None,
            select_kwargs=None,
        ),
        dict(
            key='v10_oof_prob_03_gap',
            label='v10_oof (p>=0.30, gap=5.0)',
            checkpoint=ROOT / 'outputs/runs/stage1/cross_camera_ranker_v10_oof/last_ema.pt',
            arch_override=None,
            select_kwargs=dict(prob_threshold=0.30, gap_threshold=5.0, gap_mode='first', max_cameras=6),
        ),
    ]
    loaded = []
    for spec in specs:
        state = torch.load(spec['checkpoint'], map_location='cpu', weights_only=True)
        if spec['arch_override'] is not None and not state.get('architecture'):
            state['architecture'] = spec['arch_override']
        model = _build_ranker_from_checkpoint(state, device)
        model.load_state_dict(state['model'])
        select_kwargs = spec['select_kwargs']
        if select_kwargs is None:
            op = state['oof_operating_point']
            select_kwargs = dict(
                prob_threshold=op['prob_threshold'],
                gap_threshold=op['gap_threshold'],
                gap_mode=op.get('gap_mode', 'first'),
                max_cameras=op.get('max_cameras', 6),
            )
        loaded.append(dict(key=spec['key'], label=spec['label'], model=model, select_kwargs=select_kwargs))
    return loaded


@torch.inference_mode()
def score_model(model, images):
    if getattr(model, 'dual_head', False):
        rank_scores, probs = model.rank_and_prob(images.unsqueeze(0))
        return rank_scores[0].cpu(), probs[0].cpu()
    return model(images.unsqueeze(0))[0].cpu(), None


def render_frame_sheet(record, row_results, fonts, output_path):
    tile_size = 152
    tile_gap = 10
    pad_x = 40
    header_h = 84
    row_header_h = 34
    tile_label_h = 36
    row_pad_bottom = 16
    row_h = row_header_h + tile_label_h + tile_size + row_pad_bottom
    width = pad_x * 2 + len(ORDER) * tile_size + (len(ORDER) - 1) * tile_gap
    height = header_h + len(row_results) * row_h + 16

    canvas = Image.new('RGB', (width, height), BG)
    draw = ImageDraw.Draw(canvas)

    pos_cams = [c for c in ORDER if record['tiles'][c]['crack_pixels'] > 0]
    truth_str = ' '.join(f"{c}({record['tiles'][c]['crack_pixels']}px)" for c in pos_cams) if pos_cams else '无裂纹（纯阴性帧）'
    split_cn = '测试集 (test)' if record['split'] == 'test' else '验证集 (val)'

    draw.text((pad_x, 16), record['group'], font=fonts['title'], fill=TEXT_MAIN)
    draw.text((pad_x, 52), f"{split_cn} · 12路原图按分数降序排列 · 真值阳性路: {truth_str}",
              font=fonts['sub'], fill=TEXT_MUTED)

    legend_items = [(GREEN, '正确送入'), (ORANGE, '误送'), (RED, '漏送')]
    lx = width - pad_x - 310
    for color, text in legend_items:
        draw.rectangle([lx, 48, lx + 14, 62], outline=color, width=3)
        draw.text((lx + 20, 44), text, font=fonts['sub'], fill=TEXT_MAIN)
        lx += 105

    tiles_img = {}
    for camera in ORDER:
        key = record['tiles'][camera]['key']
        with Image.open(SOURCE / '3_img' / f'{key}.png') as im:
            tiles_img[camera] = im.convert('RGB').resize((tile_size, tile_size), Image.Resampling.BILINEAR)

    for r_idx, res in enumerate(row_results):
        y0 = header_h + r_idx * row_h
        draw.line([(pad_x, y0), (width - pad_x, y0)], fill=PANEL_LINE, width=2)
        draw.text((pad_x, y0 + 8), res['label'], font=fonts['row'], fill=TEXT_MAIN)
        summary_txt = (
            f"送入 {res['selected_count']} 张 · 命中 {res['hits']}/{len(pos_cams)} · "
            f"误送 {res['fp_count']} 张 · 漏送 {res['fn_count']} 张"
        )
        draw.text((pad_x + 340, y0 + 10), summary_txt, font=fonts['stat'], fill=TEXT_MUTED)

        selected_set = set(res['selected_indices'])
        y_lbl = y0 + row_header_h
        y_img = y_lbl + tile_label_h
        scores = res['scores']
        probs = res['probs']

        for rank, cam_idx in enumerate(res['order']):
            camera = ORDER[cam_idx]
            x = pad_x + rank * (tile_size + tile_gap)
            is_sel = cam_idx in selected_set
            is_pos = record['tiles'][camera]['crack_pixels'] > 0

            if is_sel and is_pos:
                border, tag, tag_color = GREEN, '送入', GREEN
            elif is_sel and not is_pos:
                border, tag, tag_color = ORANGE, '误送', ORANGE
            elif not is_sel and is_pos:
                border, tag, tag_color = RED, '漏送', RED
            else:
                border, tag, tag_color = BORDER_IDLE, '', TEXT_MUTED

            draw.text((x, y_lbl), f"{rank + 1:02d} {camera}", font=fonts['tile'], fill=TEXT_MAIN)
            if tag:
                draw.text((x + tile_size - 34, y_lbl), tag, font=fonts['tile'], fill=tag_color)

            s_val = scores[cam_idx]
            sub_txt = f"s={s_val:.1f}" if probs is None else f"s={s_val:.1f} p={probs[cam_idx]:.2f}"
            draw.text((x, y_lbl + 18), sub_txt, font=fonts['tiny'], fill=CYAN if is_pos else TEXT_MUTED)

            canvas.paste(tiles_img[camera], (x, y_img))
            b_w = 4 if border != BORDER_IDLE else 1
            draw.rectangle([x, y_img, x + tile_size - 1, y_img + tile_size - 1], outline=border, width=b_w)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/reports/stage1/cross_camera_v10_compare')
    parser.add_argument('--splits', nargs='+', choices=('val', 'test'), default=['test', 'val'])
    args = parser.parse_args()

    configure_training(42)
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')

    fonts = load_fonts()
    models = load_model_specs(device)
    records = json.loads(MANIFEST.read_text())['records']
    selected_records = [r for r in records if r['split'] in set(args.splits)]
    # Order test frames first, then val frames.
    selected_records.sort(key=lambda r: (0 if r['split'] == 'test' else 1, r['group']))

    summary = {sp: {m['key']: dict(frames=0, selected=0, hits=0, truth=0, fp=0, fn=0,
                                   full_miss=0, pos_frames=0, neg_passes=0, neg_frames=0)
                    for m in models}
               for sp in args.splits}
    frame_records = []

    for rec in selected_records:
        images = load_frame(rec, device)
        truth_indices = {i for i, c in enumerate(ORDER) if rec['tiles'][c]['crack_pixels'] > 0}
        row_results = []
        for m in models:
            scores, probs = score_model(m['model'], images)
            order = torch.argsort(scores, descending=True, stable=True).tolist()
            sel = select_cameras(scores, probs=probs, **m['select_kwargs'])
            sel_set = set(sel)
            hits = len(sel_set & truth_indices)
            fp = len(sel_set - truth_indices)
            fn = len(truth_indices - sel_set)
            row_results.append(dict(
                key=m['key'],
                label=m['label'],
                scores=scores.tolist(),
                probs=probs.tolist() if probs is not None else None,
                order=order,
                selected_indices=sel,
                selected_cameras=[ORDER[i] for i in order if i in sel_set],
                selected_count=len(sel),
                hits=hits,
                fp_count=fp,
                fn_count=fn,
            ))
            st = summary[rec['split']][m['key']]
            st['frames'] += 1
            st['selected'] += len(sel)
            st['hits'] += hits
            st['truth'] += len(truth_indices)
            st['fp'] += fp
            st['fn'] += fn
            if truth_indices:
                st['pos_frames'] += 1
                if hits == 0:
                    st['full_miss'] += 1
            else:
                st['neg_frames'] += 1
                if len(sel) == 0:
                    st['neg_passes'] += 1

        img_name = f"{rec['split']}_{rec['group']}.jpg"
        render_frame_sheet(rec, row_results, fonts, args.output / img_name)
        frame_records.append(dict(
            group=rec['group'],
            split=rec['split'],
            image=img_name,
            truth_cameras=[ORDER[i] for i in sorted(truth_indices)],
            models={r['key']: {k: r[k] for k in ('selected_cameras', 'hits', 'fp_count', 'fn_count')} for r in row_results},
        ))

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'results.json', dict(summary=summary, frames=frame_records))

    lines = ['# 多模型候选路数与分级门控直观对比', '']
    for sp in args.splits:
        sp_title = '测试开发集 (test, 13帧)' if sp == 'test' else '验证集 (val, 25帧)'
        lines.extend([f'## {sp_title}', '', '| 模型与策略 | 阳性命中 | 整帧漏检 | 误送总路数 | 平均送入路数 | 阴性帧跳过 |', '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for m in models:
            st = summary[sp][m['key']]
            neg_str = f"{st['neg_passes']}/{st['neg_frames']}" if st['neg_frames'] else '-'
            lines.append(
                f"| {m['label']} | {st['hits']}/{st['truth']} | {st['full_miss']}/{st['pos_frames']} | "
                f"{st['fp']} | {st['selected'] / max(st['frames'], 1):.2f} | {neg_str} |"
            )
        lines.append('')
        for fr in [x for x in frame_records if x['split'] == sp]:
            lines.append(f"- [{fr['group']}]({fr['image']}) （真值: {' '.join(fr['truth_cameras']) or '阴性'}）")
        lines.append('')
    (args.output / 'index.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"Saved {len(frame_records)} images to {args.output}")


if __name__ == '__main__':
    main()
