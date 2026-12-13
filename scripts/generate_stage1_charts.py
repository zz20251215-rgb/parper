import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
CHART_DIR = ROOT / "docs/html/assets/charts"
IMAGE_DIR = ROOT / "docs/html/assets/images"
WIDTH = 960
FONT = "'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"
COLORS = ("#1d4ed8", "#0f766e", "#d97706", "#dc2626", "#475569")
SVG_NS = "http://www.w3.org/2000/svg"
SVG_STYLE = f"""<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/>
  </marker>
</defs>
<style>
  text {{ font-family: {FONT}; }}
  .title {{ font-size: 24px; font-weight: 700; fill: #0f172a; }}
  .subtitle {{ font-size: 13px; fill: #64748b; }}
  .label {{ font-size: 12px; fill: #334155; }}
  .small {{ font-size: 10.5px; fill: #64748b; }}
  .tiny {{ font-size: 9.5px; fill: #64748b; }}
  .axis {{ stroke: #94a3b8; stroke-width: 1; }}
  .grid {{ stroke: #e2e8f0; stroke-width: 1; }}
  .frame {{ fill: #ffffff; stroke: #e2e8f0; stroke-width: 1; }}
  .value {{ font-size: 11px; font-weight: 600; fill: #0f172a; }}
  .strong {{ font-weight: 700; }}
</style>"""


def load_json(relative_path):
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Missing data file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value, digits=2):
    return f"{value * 100:.{digits}f}%"


def fmt_num(value):
    return f"{value:,}"


def fmt_ms(value):
    return f"{value:.2f} ms"


def text_node(x, y, text, css="label", anchor="start", fill=None, extra=""):
    color = f" fill=\"{fill}\"" if fill else ""
    return f"<text x=\"{x:.2f}\" y=\"{y:.2f}\" class=\"{css}\" text-anchor=\"{anchor}\"{color}{extra}>{escape(str(text))}</text>"

def text_lines_node(x, y, lines, css="label", anchor="start", line_height=13):
    spans = []
    for index, line in enumerate(lines):
        dy = 0 if index == 0 else line_height
        spans.append(f"<tspan x=\"{x:.2f}\" dy=\"{dy}\">{escape(str(line))}</tspan>")
    return f"<text x=\"{x:.2f}\" y=\"{y:.2f}\" class=\"{css}\" text-anchor=\"{anchor}\">{''.join(spans)}</text>"

def line_node(x1, y1, x2, y2, css="grid", stroke=None, width=None):
    color = f" stroke=\"{stroke}\"" if stroke else ""
    thickness = f" stroke-width=\"{width}\"" if width else ""
    return f"<line x1=\"{x1:.2f}\" y1=\"{y1:.2f}\" x2=\"{x2:.2f}\" y2=\"{y2:.2f}\" class=\"{css}\"{color}{thickness}/>"

def rect_node(x, y, w, h, fill="#ffffff", stroke="#e2e8f0", radius=0, opacity=1.0):
    return f"<rect x=\"{x:.2f}\" y=\"{y:.2f}\" width=\"{max(w, 0):.2f}\" height=\"{max(h, 0):.2f}\" rx=\"{radius}\" fill=\"{fill}\" stroke=\"{stroke}\" opacity=\"{opacity}\"/>"

def circle_node(cx, cy, radius, fill, stroke="#ffffff", opacity=0.88, dashed=False):
    dash = " stroke-dasharray=\"4 3\"" if dashed else ""
    return f"<circle cx=\"{cx:.2f}\" cy=\"{cy:.2f}\" r=\"{max(radius, 0):.2f}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1.5\" opacity=\"{opacity}\"{dash}/>"

def polyline_node(points, stroke, width=2):
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f"<polyline points=\"{coords}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"{width}\"/>"

def svg_document(title, subtitle, body, height=460):
    header = [
        f"<svg xmlns=\"{SVG_NS}\" viewBox=\"0 0 {WIDTH} {height}\" role=\"img\" aria-label=\"{escape(title)}\">",
        SVG_STYLE,
        rect_node(0.5, 0.5, WIDTH - 1, height - 1, "#ffffff", "#e2e8f0"),
        text_node(32, 39, title, "title"),
        text_node(32, 61, subtitle, "subtitle"),
    ]
    return "\n".join(header + body + ["</svg>"])

def write_svg(filename, content):
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    path = CHART_DIR / filename
    path.write_text(content, encoding="utf-8")
    ET.fromstring(path.read_text(encoding="utf-8"))
    return path

def nice_ticks(low, high, count=5):
    if high <= low:
        high = low + 1.0
    raw = (high - low) / max(count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(abs(raw)))
    residual = raw / magnitude
    step = (1 if residual <= 1 else 2 if residual <= 2 else 5 if residual <= 5 else 10) * magnitude
    start = math.floor(low / step) * step
    end = math.ceil(high / step) * step
    ticks = []
    value = start
    while value <= end + step * 0.25:
        ticks.append(round(value, 10))
        value += step
    return ticks

def axis_y(ticks, top, bottom, suffix="", digits=0, left=92, right=922, percent=False):
    output = []
    for value in ticks:
        y = bottom - (value - ticks[0]) / (ticks[-1] - ticks[0]) * (bottom - top)
        label = f"{value * 100:.{digits}f}{suffix}" if percent else f"{value:.{digits}f}{suffix}"
        output.append(line_node(left, y, right, y, "grid"))
        output.append(text_node(left - 10, y + 4, label, "small", "end"))
    return output
def legend_node(items, x, y, columns=4, width=188):
    output = []
    for index, (label, color) in enumerate(items):
        col = index % columns
        row = index // columns
        px = x + col * width
        py = y + row * 22
        output.append(rect_node(px, py - 9, 12, 12, color, color, 2))
        output.append(text_node(px + 18, py + 1, label, "small"))
    return output

def grouped_bars(
    groups,
    series,
    area,
    colors,
    value_fmt,
    y_range,
    unit="",
    rotate_labels=False,
    percent=False,
    show_values=True,
):
    left, top, right, bottom = area
    low, high = y_range
    ticks = nice_ticks(low, high, 5)
    output = axis_y(ticks, top, bottom, unit, 0, left, right, percent)
    group_width = (right - left) / len(groups)
    bar_width = min(30.0, group_width * 0.68 / len(series))
    for group_index, group in enumerate(groups):
        center = left + group_width * (group_index + 0.5)
        if isinstance(group, (tuple, list)):
            output.append(text_lines_node(center, bottom + 18, group, "tiny", "middle", 12))
        elif rotate_labels:
            output.append(text_node(center + 3, bottom + 17, group, "tiny", "end", extra=f" transform=\"rotate(-35 {center + 3:.2f} {bottom + 17:.2f})\""))
        else:
            output.append(text_node(center, bottom + 19, group, "small", "middle"))
        for series_index, (_, values) in enumerate(series):
            value = values[group_index]
            x = center - bar_width * len(series) / 2 + series_index * bar_width + 2
            y = bottom - (value - ticks[0]) / (ticks[-1] - ticks[0]) * (bottom - top)
            height = max(bottom - y, 1.5)
            output.append(rect_node(x, y, bar_width - 4, height, colors[series_index], colors[series_index], 2))
            if show_values:
                output.append(text_node(x + (bar_width - 4) / 2, y - 5 if y - 5 > top + 8 else y + 13, value_fmt(value), "tiny", "middle"))
    output.append(line_node(left, bottom, right, bottom, "axis"))
    return output
def horizontal_bars(labels, values, total, area, color="#1d4ed8"):
    left, top, right, bottom = area
    output = []
    row_height = (bottom - top) / len(labels)
    max_value = max(values) if values else 1
    label_width = 212
    bar_left = left + label_width
    bar_width = right - bar_left - 128
    for index, (label, value) in enumerate(zip(labels, values)):
        y = top + index * row_height
        width = bar_width * value / max(max_value, 1)
        output.append(text_node(left, y + row_height * 0.62, label, "label"))
        output.append(rect_node(bar_left, y + row_height * 0.18, width, row_height * 0.58, color, color, 3, 0.9))
        output.append(text_node(bar_left + width + 8, y + row_height * 0.62, f"{value} ({fmt_pct(value / total, 1)})", "value"))
    return output

def footer_nodes(lines, height, top):
    output = [line_node(32, top, 928, top, "grid")]
    for index, line in enumerate(lines):
        output.append(text_node(32, top + 24 + index * 21, line, "small"))
    if top + 24 + max(len(lines) - 1, 0) * 21 > height - 18:
        raise ValueError("Footer exceeds SVG height")
    return output

def bubble_radius(params, values):
    low, high = min(values), max(values)
    ratio = (params - low) / max(high - low, 1)
    return 15 + ratio * 18

EVOLUTION_RUNS = (
    ('v1', 'cross_camera_ranker_v1'),
    ('v2', 'cross_camera_ranker_v2'),
    ('v3', 'cross_camera_ranker_v3'),
    ('v4', 'cross_camera_ranker_v4'),
    ('v5', 'cross_camera_ranker_v5'),
    ('v6', 'cross_camera_ranker_v6'),
    ('v7', 'cross_camera_ranker_v7'),
    ('v8', 'cross_camera_ranker_v8'),
    ('v9', 'cross_camera_ranker_v9_oof'),
    ('v10', 'cross_camera_ranker_v10_oof'),
    ('v11-L', 'cross_camera_ranker_v11_large_p9_oof'),
    ('v11-S', 'cross_camera_ranker_v11_small_p9_oof'),
    ('v11-Sh', 'cross_camera_ranker_v11_shufflenet_x1_0_oof'),
)


def evolution_rows():
    rows = []
    for label, directory in EVOLUTION_RUNS:
        data = load_json(f'outputs/runs/{directory}/comparison.json')['cross_camera']
        val = data['val']['ranking']
        test = data['test']['ranking']
        rows.append({
            'label': label,
            'val_win': val['pairwise_win_rate'],
            'test_win': test['pairwise_win_rate'],
            'val_k4': val['budgets']['4']['pixel_coverage'],
            'test_k4': test['budgets']['4']['pixel_coverage'],
        })
    return rows


def render_evolution():
    rows = evolution_rows()
    labels = [
        ('v11', {'L': 'large', 'S': 'small', 'Sh': 'shuffle'}[row['label'][4:]])
        if row['label'].startswith('v11-') else row['label']
        for row in rows
    ]
    body = [
        text_node(108, 101, '验证集 / 测试集成对胜率', 'label'),
        text_node(508, 101, 'k=4 像素覆盖率', 'label'),
    ]
    body.extend(legend_node([('验证集', COLORS[0]), ('测试集', COLORS[2])], 746, 76, 2, 96))
    body.extend(legend_node([('验证集', COLORS[1]), ('测试集', COLORS[3])], 746, 98, 2, 96))
    body.extend(grouped_bars(
        labels,
        [('验证集', [row['val_win'] for row in rows]), ('测试集', [row['test_win'] for row in rows])],
        (108, 124, 458, 342),
        (COLORS[0], COLORS[2]),
        lambda value: f'{value * 100:.1f}',
        (0.60, 1.00),
        '%',
        False,
        True,
        False,
    ))
    body.extend(grouped_bars(
        labels,
        [('验证集', [row['val_k4'] for row in rows]), ('测试集', [row['test_k4'] for row in rows])],
        (508, 124, 858, 342),
        (COLORS[1], COLORS[3]),
        lambda value: f'{value * 100:.1f}',
        (0.40, 1.00),
        '%',
        False,
        True,
        False,
    ))
    body.append(line_node(478, 92, 478, 361, 'grid'))
    peak = max(rows, key=lambda row: row['test_win'])
    body.extend(footer_nodes([
        f"共 {len(rows)} 个版本；v7 测试集成对胜率 {fmt_pct(rows[6]['test_win'])}，v10_oof 为 {fmt_pct(rows[9]['test_win'])}。",
        f"v10_oof 测试集成对胜率峰值 {fmt_pct(peak['test_win'])}；k=4 像素覆盖率 {fmt_pct(peak['test_k4'])}。",
    ], 520, 420))
    return svg_document('Stage 1 演进：排序胜率与像素覆盖率', '左：验证集 / 测试集成对胜率；右：k=4 像素覆盖率', body, 520)
def cascade_gap_item(path, split):
    data = load_json(path)
    return data[split].get('prob_03_gap', data[split].get('prob_gap'))


def render_pareto():
    specs = (
        ('v10_oof', 'cross_camera_ranker_v10_oof', 'camera_cascade_v10_oof.json'),
        ('v11_large', 'cross_camera_ranker_v11_large_p9_oof', 'camera_cascade_v11_large_p9_oof.json'),
        ('v11_small', 'cross_camera_ranker_v11_small_p9_oof', 'camera_cascade_v11_small_p9_oof.json'),
        ('v11_shuffle', 'cross_camera_ranker_v11_shufflenet_x1_0_oof', 'camera_cascade_v11_shufflenet_x1_0_oof.json'),
    )
    rows = []
    for label, run, report in specs:
        comparison = load_json(f'outputs/runs/{run}/comparison.json')['cross_camera']
        gate = cascade_gap_item(f'outputs/reports/{report}', 'test')
        rows.append({
            'label': label,
            'latency': comparison['stage1_latency']['mean_ms'],
            'params': comparison['params'],
            'win': comparison['test']['ranking']['pairwise_win_rate'],
            'dice': gate['dice'],
        })
    latencies = [row['latency'] for row in rows]
    wins = [row['win'] for row in rows]
    params = [row['params'] for row in rows]
    x_ticks = nice_ticks(min(latencies) * 0.9, max(latencies) * 1.06)
    y_ticks = nice_ticks(min(wins) - 0.02, max(wins) + 0.02)
    left, top, right, bottom = 112, 132, 626, 360
    body = axis_y(y_ticks, top, bottom, '%', 0, left, right, True)
    for tick in x_ticks:
        x = left + (tick - x_ticks[0]) / (x_ticks[-1] - x_ticks[0]) * (right - left)
        body.append(line_node(x, top, x, bottom, 'grid'))
        body.append(text_node(x, bottom + 18, f'{tick:.0f}', 'small', 'middle'))
    body.append(line_node(left, bottom, right, bottom, 'axis'))
    body.append(text_node((left + right) / 2, bottom + 42, 'Stage 1 平均耗时（ms）', 'small', 'middle'))
    body.append(text_node(32, (top + bottom) / 2, '测试集成对胜率（%）', 'small', 'middle', extra=f' transform="rotate(-90 32 {(top + bottom) / 2:.2f})"'))
    for index, row in enumerate(rows):
        x = left + (row['latency'] - x_ticks[0]) / (x_ticks[-1] - x_ticks[0]) * (right - left)
        y = bottom - (row['win'] - y_ticks[0]) / (y_ticks[-1] - y_ticks[0]) * (bottom - top)
        radius = bubble_radius(row['params'], params)
        color = COLORS[index]
        body.append(circle_node(x, y, radius, color, '#ffffff', 0.82))
        body.append(text_node(x, y + 4, row['label'], 'tiny', 'middle', '#ffffff'))
    body.extend(legend_node([(row['label'], COLORS[index]) for index, row in enumerate(rows)], 652, 132, 1, 160))
    for index, row in enumerate(rows):
        y = 196 + index * 44
        body.append(text_node(652, y, f"{row['label']}：{fmt_ms(row['latency'])}", 'tiny'))
        body.append(text_node(652, y + 12, f"参数量 {fmt_num(row['params'])}", 'tiny'))
        body.append(text_node(652, y + 24, f"Dice {fmt_pct(row['dice'])}", 'tiny'))
    body.extend(footer_nodes([
        '圆点面积表示参数量；横轴为跨相机 Stage 1 平均耗时；Dice 来自 p>=0.30、gap=5.0 的测试集门控结果。',
        f"v10_oof 测试集成对胜率 {fmt_pct(rows[0]['win'])}；v11_shuffle 使用 {fmt_num(rows[3]['params'])} 参数，耗时 {fmt_ms(rows[3]['latency'])}。",
    ], 520, 420))
    return svg_document('v10 / v11 速度与精度权衡', '横轴：Stage 1 平均耗时；纵轴：测试集成对胜率；圆点面积：参数量；右侧：门控后测试集 Dice', body, 520)
def gating_rows():
    specs = (
        ('v9_oof', 'camera_cascade_v9_oof.json', 'prob_gap'),
        ('v10_oof', 'camera_cascade_v10_oof.json', 'prob_03_gap'),
        ('v11_large', 'camera_cascade_v11_large_p9_oof.json', 'prob_03_gap'),
        ('v11_small', 'camera_cascade_v11_small_p9_oof.json', 'prob_03_gap'),
        ('v11_shuffle', 'camera_cascade_v11_shufflenet_x1_0_oof.json', 'prob_03_gap'),
        ('v10_p030+v4', 'camera_cascade_v10_p030_stage2_v4_oof_20261208.json', 'prob_gap'),
    )
    rows = []
    for label, filename, mode in specs:
        data = load_json(f'outputs/reports/{filename}')
        row = {'label': label}
        for split in ('val', 'test'):
            item = data[split][mode]
            row[f'{split}_coverage'] = item['candidate_coverage']
            row[f'{split}_dice'] = item['dice']
            row[f'{split}_cameras'] = item['mean_cameras']
            row[f'{split}_missed'] = item['missed_positive_frames']
        rows.append(row)
    return rows


def render_gating():
    rows = gating_rows()
    labels = [
        ('v9', 'OOF'),
        ('v10', 'OOF'),
        ('v11_L', 'large'),
        ('v11_S', 'small'),
        ('v11_Sh', 'shuffle'),
        ('v10_p030', '+ S2 v4'),
    ]
    body = [
        text_node(108, 101, '候选相机覆盖率', 'label'),
        text_node(508, 101, 'Dice', 'label'),
    ]
    body.extend(legend_node([('验证集', COLORS[0]), ('测试集', COLORS[2])], 756, 76, 2, 90))
    body.extend(grouped_bars(
        labels,
        [('验证集', [row['val_coverage'] for row in rows]), ('测试集', [row['test_coverage'] for row in rows])],
        (108, 126, 454, 326),
        (COLORS[0], COLORS[2]),
        lambda value: f'{value * 100:.1f}',
        (0.0, 1.0),
        '%',
        False,
        True,
        False,
    ))
    body.extend(grouped_bars(
        labels,
        [('验证集', [row['val_dice'] for row in rows]), ('测试集', [row['test_dice'] for row in rows])],
        (508, 126, 854, 326),
        (COLORS[1], COLORS[3]),
        lambda value: f'{value * 100:.1f}',
        (0.0, 0.80),
        '%',
        False,
        True,
        False,
    ))
    body.append(line_node(478, 92, 478, 346, 'grid'))
    for index, row in enumerate(rows):
        x = 108 + 346 * (index + 0.5) / len(rows)
        body.append(text_node(x, 375, f"路线 {row['val_cameras']:.2f}/{row['test_cameras']:.2f}", 'tiny', 'middle'))
        body.append(text_node(x, 389, f"漏检 {row['val_missed']}/{row['test_missed']}", 'tiny', 'middle'))
    body.extend(footer_nodes([
        '上：验证集 / 测试集的候选覆盖率与 Dice；下：每帧平均路线数及整帧漏检数。',
        'v10_p030+v4 使用 p>=0.30、gap=5.0；v9/v10/v11 使用各报告对应的运行点。',
    ], 500, 408))
    return svg_document('门控方案对比：候选覆盖率与 Dice', '左：候选相机覆盖率；右：最终 Dice；下方：平均路线数与漏检数', body, 500)
def render_latency():
    data = load_json('outputs/reports/cascade_latency_v10_p030_stage2_v4_20261208_preloaded.json')
    stage_keys = ('decode', 'h2d_preprocess', 'stage1', 'route', 'stage2', 'mask_to_cpu', 'other')
    stage_labels = ('解码', 'H2D / 预处理', 'Stage 1', '路由', 'Stage 2', '掩码回传 CPU', '其他')
    stage_colors = ('#64748b', '#94a3b8', '#1d4ed8', '#d97706', '#0f766e', '#dc2626', '#cbd5e1')
    groups = (
        ('验证集', '完整 12 路'),
        ('验证集', 'v10_p030 + Stage2 v4'),
        ('测试集', '完整 12 路'),
        ('测试集', 'v10_p030 + Stage2 v4'),
    )
    records = (
        data['splits']['val']['modes']['full'],
        data['splits']['val']['modes']['cascade'],
        data['splits']['test']['modes']['full'],
        data['splits']['test']['modes']['cascade'],
    )
    totals = [record['stages']['total']['mean_ms'] for record in records]
    ticks = nice_ticks(0, max(totals) * 1.18, 5)
    left, top, right, bottom = 108, 128, 854, 348
    body = axis_y(ticks, top, bottom, ' ms', 0, left, right)
    group_width = (right - left) / len(groups)
    bar_width = 74
    for group_index, group in enumerate(groups):
        center = left + group_width * (group_index + 0.5)
        body.append(text_lines_node(center, bottom + 24, group, 'tiny', 'middle', 12))
        y_cursor = bottom
        record = records[group_index]
        for stage_index, stage in enumerate(stage_keys):
            value = record['stages'][stage]['mean_ms']
            height = value / (ticks[-1] - ticks[0]) * (bottom - top)
            if height <= 0:
                continue
            y_cursor -= height
            body.append(rect_node(center - bar_width / 2, y_cursor, bar_width, height, stage_colors[stage_index], stage_colors[stage_index]))
        total = totals[group_index]
        body.append(text_node(center, y_cursor - 8, f'{total:.2f} ms', 'value', 'middle'))
        body.append(text_node(center, y_cursor - 23, f"{record['mean_total_fps']:.2f} FPS", 'tiny', 'middle'))
    body.extend(legend_node(list(zip(stage_labels, stage_colors)), 108, 92, 4, 180))
    val_comp = data['splits']['val']['comparison']
    test_comp = data['splits']['test']['comparison']
    body.extend(footer_nodes([
        f"验证集节省 {fmt_pct(val_comp['mean_saving_pct']['total'] / 100)}，加速 {val_comp['total_speedup_full_over_cascade']:.2f}x；测试集节省 {fmt_pct(test_comp['mean_saving_pct']['total'] / 100)}，加速 {test_comp['total_speedup_full_over_cascade']:.2f}x。",
        '总耗时包含解码、预处理、Stage 1、路由、Stage 2、掩码回传与编排开销。',
    ], 500, 410))
    return svg_document('级联延迟拆解：完整 12 路与 v10_p030 + Stage2 v4', '堆叠柱对比验证集 / 测试集各阶段耗时、总耗时、FPS 与节省比例', body, 500)
def classifier_precision(item):
    tp = sum(frame['tp'] for frame in item['frames'])
    fp = sum(frame['fp'] for frame in item['frames'])
    return tp / max(tp + fp, 1)


def render_routes():
    val_classifier = load_json('outputs/reports/camera_classifiers_b_val.json')['variants']['camera_classifier_mobile_512_s42_best_r0.95']
    test_classifier = load_json('outputs/reports/camera_classifiers_b_test.json')['variants']['camera_classifier_mobile_512_s42_best_r0.95']
    val_windows = load_json('outputs/reports/dynamic_windows_v2_val.json')['variants']['dynamic']
    test_windows = load_json('outputs/reports/dynamic_windows_v2_test.json')['variants']['dynamic']
    val_grid = load_json('outputs/reports/dynamic_roi_grid_v1_formal_val_top6.json')
    test_grid = load_json('outputs/reports/dynamic_roi_grid_v1_formal_test_top6.json')
    cascade_report = load_json('outputs/reports/camera_cascade_v10_p030_stage2_v4_oof_20261208.json')
    val_cascade = cascade_report['val']['prob_gap']
    test_cascade = cascade_report['test']['prob_gap']
    routes = (
        {
            'label': ('MobileNetV3', '相机分类器'),
            'val_dice': val_classifier['dice'],
            'test_dice': test_classifier['dice'],
            'val_recall': val_classifier['recall'],
            'test_recall': test_classifier['recall'],
            'val_route': f"{val_classifier['mean_cameras']:.2f} 路",
            'test_route': f"{test_classifier['mean_cameras']:.2f} 路",
        },
        {
            'label': ('动态窗口', 'v2'),
            'val_dice': val_windows['dice'],
            'test_dice': test_windows['dice'],
            'val_recall': val_windows['recall'],
            'test_recall': test_windows['recall'],
            'val_route': f"{val_windows['mean_windows']:.2f} 窗口",
            'test_route': f"{test_windows['mean_windows']:.2f} 窗口",
        },
        {
            'label': ('ROI 网格', 'Top-6'),
            'val_dice': val_grid['dice'],
            'test_dice': test_grid['dice'],
            'val_recall': val_grid['recall'],
            'test_recall': test_grid['recall'],
            'val_route': f"{val_grid['mean_selected_tiles']:.2f} 块",
            'test_route': f"{test_grid['mean_selected_tiles']:.2f} 块",
        },
        {
            'label': ('v10_p030', '+ Stage2 v4'),
            'val_dice': val_cascade['dice'],
            'test_dice': test_cascade['dice'],
            'val_recall': val_cascade['recall'],
            'test_recall': test_cascade['recall'],
            'val_route': f"{val_cascade['mean_cameras']:.2f} 路",
            'test_route': f"{test_cascade['mean_cameras']:.2f} 路",
        },
    )
    labels = [route['label'] for route in routes]
    body = [
        text_node(108, 101, 'Dice', 'label'),
        text_node(508, 101, 'Recall', 'label'),
    ]
    body.extend(legend_node([('验证集', COLORS[0]), ('测试集', COLORS[2])], 760, 78, 2, 88))
    body.extend(grouped_bars(
        labels,
        [('验证集', [route['val_dice'] for route in routes]), ('测试集', [route['test_dice'] for route in routes])],
        (108, 126, 454, 320),
        (COLORS[0], COLORS[2]),
        lambda value: f'{value * 100:.1f}',
        (0.0, 0.70),
        '%',
        False,
        True,
        False,
    ))
    body.extend(grouped_bars(
        labels,
        [('验证集', [route['val_recall'] for route in routes]), ('测试集', [route['test_recall'] for route in routes])],
        (508, 126, 854, 320),
        (COLORS[1], COLORS[3]),
        lambda value: f'{value * 100:.1f}',
        (0.0, 0.70),
        '%',
        False,
        True,
        False,
    ))
    body.append(line_node(478, 92, 478, 343, 'grid'))
    for index, route in enumerate(routes):
        x = 108 + 346 * (index + 0.5) / len(routes)
        body.append(text_node(x, 365, f"验证 {route['val_route']}", 'tiny', 'middle'))
        body.append(text_node(x, 378, f"测试 {route['test_route']}", 'tiny', 'middle'))
    body.extend(footer_nodes([
        '路线口径：分类器 mobile_512_s42_best_r0.95；动态窗口使用 dynamic 策略；ROI 网格为 Top-6。',
        '级联读取 camera_cascade_v10_p030_stage2_v4_oof_20261208.json 的 val.prob_gap / test.prob_gap，策略 p>=0.30、gap=5.0、gap_mode=first、max_cameras=6。',
        '下方数值为各报告记录的每帧平均相机数、窗口数或选中网格块数。',
    ], 500, 402))
    return svg_document('Stage 1 路线对比：Dice 与 Recall', '对比分类器、动态窗口、ROI 网格及当前级联；下方为每帧平均路线数与召回指标', body, 500)
def stage2_rows():
    specs = (
        ('v1', 'stage2_crack_hybrid_v1_bench.json', 'camera_cascade_v10_crack_hybrid_v1.json'),
        ('v2', 'stage2_crack_hybrid_v2_bench.json', 'camera_cascade_v10_crack_hybrid_v2.json'),
        ('v3 OOF', 'camera_cascade_v10_crack_hybrid_v3_oof.json', 'camera_cascade_v10_crack_hybrid_v3_oof.json'),
        ('v4 OOF', 'stage2_crack_hybrid_v4_oof_bench.json', 'camera_cascade_v10_p030_stage2_v4_oof_20261208.json'),
    )
    rows = []
    for label, bench_name, cascade_name in specs:
        bench = load_json(f'outputs/reports/{bench_name}')
        cascade = load_json(f'outputs/reports/{cascade_name}')
        cascade_mode = 'prob_gap' if 'prob_gap' in cascade['val'] else 'prob_03_gap'
        if 'val_plain_05' in bench:
            val_metric = bench['val_calibrated']['all']
            test_metric = bench['test_calibrated']['all']
            val_dice = val_metric['dice']
            test_dice = test_metric['dice']
            val_precision = val_metric['precision']
            test_precision = test_metric['precision']
            val_recall = val_metric['recall']
            test_recall = test_metric['recall']
        else:
            val_dice = cascade['val'][cascade_mode]['dice']
            test_dice = cascade['test'][cascade_mode]['dice']
            val_precision = None
            test_precision = None
            val_recall = cascade['val'][cascade_mode]['recall']
            test_recall = cascade['test'][cascade_mode]['recall']
        rows.append({
            'label': label,
            'val_dice': val_dice,
            'test_dice': test_dice,
            'val_precision': val_precision,
            'test_precision': test_precision,
            'val_recall': val_recall,
            'test_recall': test_recall,
            'val_cascade_dice': cascade['val'][cascade_mode]['dice'],
            'test_cascade_dice': cascade['test'][cascade_mode]['dice'],
            'val_cascade_recall': cascade['val'][cascade_mode]['recall'],
            'test_cascade_recall': cascade['test'][cascade_mode]['recall'],
        })
    return rows


def render_stage2():
    rows = stage2_rows()
    labels = [(row['label'].split(' ')[0], 'OOF' if 'OOF' in row['label'] else '') for row in rows]
    metric_specs = (
        ('Dice', 'dice'),
        ('Precision', 'precision'),
        ('Recall', 'recall'),
        ('级联 Dice', 'cascade_dice'),
        ('级联 Recall', 'cascade_recall'),
    )
    body = []
    for panel_index, (title, metric) in enumerate(metric_specs):
        x0 = 74 + panel_index * 176
        body.append(text_node(x0, 98, title, 'label'))
        series = []
        for split in ('val', 'test'):
            values = [row[f'{split}_{metric}'] if row[f'{split}_{metric}'] is not None else 0.0 for row in rows]
            if any(value > 0 for value in values):
                series.append(('验证集' if split == 'val' else '测试集', values))
        if not series:
            series = [('无数据', [0.0 for _ in rows])]
        body.extend(grouped_bars(
            labels,
            series,
            (x0, 120, x0 + 154, 312),
            (COLORS[0], COLORS[2]),
            lambda value: f'{value * 100:.1f}',
            (0.0, 0.75),
            '%',
            False,
            True,
            False,
        ))
    body.extend(legend_node([('验证集', COLORS[0]), ('测试集', COLORS[2])], 754, 74, 2, 88))
    body.extend(footer_nodes([
        'Stage 2 v1/v2/v4 使用校准后的 all；v3 无独立基准，读取 v10 + v3 OOF 级联报告。',
        '级联 Dice / Recall 为 Stage 1 v10_oof 门控后的最终输出；v4 使用 p>=0.30。',
        'Precision 来自独立基准；v3 无独立基准，其 Precision 面板显示“无数据”。',
    ], 500, 388))
    return svg_document('Stage 2 版本与级联端到端性能', '对比验证集 / 测试集的 Dice、Precision、Recall 及级联 Dice / Recall', body, 500)
def render_difficulty():
    data = load_json('outputs/reports/difficulty_set_v3/summary.json')
    labels = (
        '跨网格代理',
        '边缘接触代理',
        '低像素量',
        '排序器分歧',
        '排序器漏检',
        '分割器低召回',
    )
    keys = (
        'cross_tile_proxy',
        'edge_touch_proxy',
        'low_pixel_mass',
        'ranker_disagreement',
        'ranker_missed',
        'segmenter_low_recall',
    )
    values = [data['category_counts'][key] for key in keys]
    total = data['rows']
    body = [
        text_node(104, 100, '样本数', 'label'),
        text_node(782, 100, '占总数比例', 'label'),
    ]
    body.extend(horizontal_bars(labels, values, total, (104, 126, 900, 340), COLORS[0]))
    body.append(line_node(104, 360, 900, 360, 'axis'))
    body.extend(footer_nodes([
        f"共 {total} 行、{data['groups']} 组；验证集 {data['split_counts']['val']} 行，测试集 {data['split_counts']['test']} 行。",
        f"一个样本可同时命中多个困难标签；括号内为占 {total} 行的比例。",
        '标签覆盖跨网格、边缘接触、低像素量、排序器分歧、排序器漏检与分割器低召回。',
    ], 500, 390))
    return svg_document('困难样本集 v3 分布', '六类困难标签的水平柱图；括号内为占总数比例', body, 500)
def render_dynamic():
    val = load_json('outputs/reports/dynamic_windows_v2_val.json')['variants']['dynamic']
    test = load_json('outputs/reports/dynamic_windows_v2_test.json')['variants']['dynamic']
    cross = load_json('outputs/reports/dynamic_windows_v2_tunnel_ac.json')['variants']['dynamic']
    rows = (
        {'label': ('隧道 B', '验证集'), **val},
        {'label': ('隧道 B', '测试集'), **test},
        {'label': ('隧道 A/C', ''), **cross},
    )
    labels = [row['label'] for row in rows]
    body = [
        text_node(108, 101, 'Dice', 'label'),
        text_node(408, 101, 'Recall', 'label'),
        text_node(708, 101, 'Precision', 'label'),
    ]
    for panel_index, metric in enumerate(('dice', 'recall', 'precision')):
        x0 = 108 + panel_index * 300
        body.extend(grouped_bars(
            labels,
            [('值', [row[metric] for row in rows])],
            (x0, 126, x0 + 260, 332),
            (COLORS[2] if panel_index == 0 else COLORS[1] if panel_index == 1 else COLORS[0],),
            lambda value: f'{value * 100:.1f}',
            (0.0, 0.65),
            '%',
            False,
            True,
            False,
        ))
        for index, row in enumerate(rows):
            x = x0 + 130 * (index + 0.5) / len(rows)
            body.append(text_node(x, 384, f"{row['mean_windows']:.2f} 窗口", 'tiny', 'middle'))
    body.extend(footer_nodes([
        '隧道 B 验证集 / 测试集为域内结果；隧道 A/C 为冻结权重下的跨隧道压力测试。',
        f"跨隧道相对隧道 B 测试集的变化：Dice {fmt_pct(cross['dice'] - test['dice'])}，Recall {fmt_pct(cross['recall'] - test['recall'])}，Precision {fmt_pct(cross['precision'] - test['precision'])}。",
        f"隧道 A/C 平均 {cross['mean_windows']:.2f} 个窗口，正样本帧 {cross['positive_frames']}，漏检 {cross['missed_positive_frames']}。",
    ], 500, 406))
    return svg_document('动态窗口 v2：域内与跨隧道性能', '按 Dice / Recall / Precision 分组；下方为每帧平均窗口数', body, 500)
CHART_RENDERERS = (
    ('stage1_v1_v11_evolution.svg', render_evolution),
    ('v10_v11_pareto_tradeoff.svg', render_pareto),
    ('v9_v11_gating_comparison.svg', render_gating),
    ('cascade_latency_breakdown.svg', render_latency),
    ('stage1_routes_comparison.svg', render_routes),
    ('stage2_v1_v4_and_cascade.svg', render_stage2),
    ('difficulty_set_v3_distribution.svg', render_difficulty),
    ('dynamic_windows_cross_tunnel.svg', render_dynamic),
)


def copy_architecture_images():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    names = (
        'cross_camera_ranker_v10_architecture.png',
        'cascade_audit_v2_architecture.png',
    )
    copied = []
    for name in names:
        source = ROOT / 'outputs/reports/model_architecture' / name
        if not source.is_file():
            raise FileNotFoundError(f'Missing architecture image: {source}')
        target = IMAGE_DIR / name
        shutil.copy2(source, target)
        if target.stat().st_size == 0:
            raise ValueError(f'Empty architecture image: {target}')
        copied.append(target)
    return copied


def verify_outputs(paths):
    if len(paths) != 8:
        raise ValueError(f'Expected 8 SVG files, got {len(paths)}')
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing or empty SVG: {path}')
        ET.parse(path)


def main():
    paths = [write_svg(name, renderer()) for name, renderer in CHART_RENDERERS]
    copied = copy_architecture_images()
    verify_outputs(paths)
    print(f'Generated {len(paths)} SVG charts:')
    for path in paths:
        print(f'  {path.relative_to(ROOT)}')
    print(f'Copied {len(copied)} architecture PNG files:')
    for path in copied:
        print(f'  {path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
