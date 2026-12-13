# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tools.build_report_figures import (  # noqa: E402
    C,
    DPI,
    FigureSpec,
    close,
    figure_footer,
    figure_header,
    load_json,
    panel_title,
    pct,
    require,
    save_figure,
    setup_theme,
    spread_endpoint_labels,
    style_axis,
    subaxis_label,
)


export_figure = save_figure

LATENCY_PATH = "outputs/reports/cascade/cascade_latency_v10_p030_stage2_v4_20261208_preloaded.json"
DIFFICULTY_PATH = "outputs/reports/data_audit/difficulty_set_v3/manifest.json"
DOMAIN_PATHS = {
    "Tunnel B Val": "outputs/reports/legacy/dynamic_windows_v2_val.json",
    "Tunnel B Test": "outputs/reports/legacy/dynamic_windows_v2_test.json",
    "Tunnel A/C": "outputs/reports/legacy/dynamic_windows_v2_tunnel_ac.json",
}
DIFFICULTY_LABELS = [
    "cross_tile_proxy",
    "edge_touch_proxy",
    "low_pixel_mass",
    "ranker_disagreement",
    "ranker_missed",
    "segmenter_low_recall",
]
DIFFICULTY_SHORT_LABELS = [
    "跨块残片\ncross_tile",
    "边缘接触\nedge_touch",
    "低像素量\nlow_mass",
    "排序分歧\nranker_diff",
    "一级漏选\nranker_miss",
    "已选低召回\nseg_low_recall*",
]
LATENCY_SEGMENTS = [
    ("解码固定项", "decode", C["slate"]),
    ("预测前处理", "h2d_preprocess", C["light_slate"]),
    ("Stage 1", "stage1", C["steel_blue"]),
    ("Stage 2", "stage2", C["pine_green"]),
    ("路由/回传及其他", "auxiliary", C["amber"]),
]
DOMAIN_STYLES = {
    "dynamic": {"label": "dynamic", "color": C["deep_blue"], "marker": "o", "linestyle": "-"},
    "threshold": {"label": "threshold", "color": C["terracotta"], "marker": "D", "linestyle": "--"},
    "full": {"label": "full 12 路", "color": C["slate"], "marker": "s", "linestyle": ":"},
}


@dataclass(frozen=True)
class Figure7Data:
    splits: dict[str, dict]
    cascade_runs: list[dict]
    full_runs: list[dict]


@dataclass(frozen=True)
class Figure8Data:
    rows: list[dict]
    matrix: np.ndarray


@dataclass(frozen=True)
class Figure9Data:
    datasets: dict[str, dict]


def load_figure7_data() -> Figure7Data:
    data = load_json(LATENCY_PATH)
    require(data.get("protocol") == "paired-cascade-latency-v1", "Fig 7 数据协议不匹配")
    require(data.get("repeats") == 5 and data.get("batch_size") == 6, "Fig 7 重复次数或批大小不匹配")
    require(set(data.get("splits", {})) == {"val", "test"}, "Fig 7 必须包含 val 与 test")
    cascade_runs = []
    full_runs = []
    for split, split_data in data["splits"].items():
        expected_frames = 25 if split == "val" else 13
        require(split_data.get("frames") == expected_frames, f"Fig 7 {split} 帧数不匹配")
        require(set(split_data.get("modes", {})) == {"cascade", "full"}, f"Fig 7 {split} 模式缺失")
        for mode in ("cascade", "full"):
            mode_data = split_data["modes"][mode]
            stages = mode_data["stages"]
            require(set(stages) == {"decode", "h2d_preprocess", "stage1", "route", "stage2", "mask_to_cpu", "other", "total"}, "Fig 7 阶段字段不完整")
            require(len(mode_data["timing_samples"]) == expected_frames * 5, f"Fig 7 {split}/{mode} 计时样本数不匹配")
            require(close(sum(stages[key]["mean_ms"] for key in ("decode", "h2d_preprocess", "stage1", "route", "stage2", "mask_to_cpu", "other")), stages["total"]["mean_ms"]), "Fig 7 分段均值与总计不闭合")
            for run in mode_data["timing_samples"]:
                require(close(sum(run["stages"].values()), run["total_ms"], tolerance=1e-5), "Fig 7 单次分段与总计不闭合")
                enriched = {"split": split, "mode": mode, "k": len(run["selected_cameras"]), **run}
                (cascade_runs if mode == "cascade" else full_runs).append(enriched)
    require(len(cascade_runs) == 190 and len(full_runs) == 190, "Fig 7 计时样本总数必须为 190")
    require(all(run["k"] == 12 for run in full_runs), "Fig 7 全 12 路样本出现非 12 路记录")
    require(all(0 <= run["k"] <= 6 for run in cascade_runs), "Fig 7 级联样本选中路数超过 6")
    return Figure7Data(splits=data["splits"], cascade_runs=cascade_runs, full_runs=full_runs)


def load_figure8_data() -> Figure8Data:
    data = load_json(DIFFICULTY_PATH)
    rows = data.get("rows", [])
    require(data.get("version") == 1 and len(rows) == 60, "Fig 8 困难集必须为 60 行")
    require(all(set(DIFFICULTY_LABELS).issuperset(row["labels"]) for row in rows), "Fig 8 标签集合不匹配")
    require(all(row["pixels"] > 0 and 0.0 <= row["recall"] <= 1.0 for row in rows), "Fig 8 像素或召回值越界")
    require(sum(row["selected_grid"] for row in rows) == 52, "Fig 8 一级命中数不匹配")
    matrix = np.array(
        [
            [
                sum(label in row["labels"] and other in row["labels"] for row in rows)
                for other in DIFFICULTY_LABELS
            ]
            for label in DIFFICULTY_LABELS
        ],
        dtype=int,
    )
    require(all(matrix[i, i] == data["category_counts"][label] for i, label in enumerate(DIFFICULTY_LABELS)), "Fig 8 矩阵对角线与类别计数不一致")
    triple = sum(all(label in row["labels"] for label in ("cross_tile_proxy", "edge_touch_proxy", "low_pixel_mass")) for row in rows)
    low_recall = sum(row["recall"] < 0.30 for row in rows)
    joint_blind = sum(not row["selected_grid"] and row["recall"] < 0.30 for row in rows)
    require(triple == 27 and low_recall == 23 and joint_blind == 4, "Fig 8 复合难例、全量低召回或联合盲区计数不匹配")
    return Figure8Data(rows=rows, matrix=matrix)


def load_figure9_data() -> Figure9Data:
    datasets = {}
    for name, path in DOMAIN_PATHS.items():
        data = load_json(path)
        require(data.get("protocol") == "paired-dynamic-windows-v1", f"Fig 9 {name} 协议不匹配")
        require(set(DOMAIN_STYLES).issubset(data["variants"]), f"Fig 9 {name} 对照策略缺失")
        for policy in DOMAIN_STYLES:
            variant = data["variants"][policy]
            require(variant["positive_frames"] > 0, f"Fig 9 {name}/{policy} 阳性帧数无效")
            require(0 <= variant["missed_positive_frames"] <= variant["positive_frames"], f"Fig 9 {name}/{policy} 漏检计数无效")
            require(all(0.0 <= variant[metric] <= 1.0 for metric in ("dice", "recall", "precision")), f"Fig 9 {name}/{policy} 指标越界")
        datasets[name] = data
    require(datasets["Tunnel A/C"]["variants"]["dynamic"]["missed_positive_frames"] == 10, "Fig 9 Tunnel A/C dynamic 漏检数不匹配")
    return Figure9Data(datasets=datasets)


def _latency_rows(split_data: dict) -> list[dict]:
    rows = []
    for mode in ("full", "cascade"):
        mode_data = split_data["modes"][mode]
        stages = mode_data["stages"]
        auxiliary = sum(stages[key]["mean_ms"] for key in ("route", "mask_to_cpu", "other"))
        rows.append(
            {
                "mode": mode,
                "decode": stages["decode"]["mean_ms"],
                "h2d_preprocess": stages["h2d_preprocess"]["mean_ms"],
                "stage1": stages["stage1"]["mean_ms"],
                "stage2": stages["stage2"]["mean_ms"],
                "auxiliary": auxiliary,
                "total": stages["total"]["mean_ms"],
                "decode_share": stages["decode"]["mean_ms"] / stages["total"]["mean_ms"],
                "auxiliary_parts": (stages["route"]["mean_ms"], stages["mask_to_cpu"]["mean_ms"], stages["other"]["mean_ms"]),
            }
        )
    return rows


def _label_box(color: str) -> dict:
    return {"fc": "white", "ec": color, "lw": 0.65, "pad": 1.5, "alpha": 0.94, "boxstyle": "round,pad=0.18"}


def _annotate_total(ax: plt.Axes, x: float, row: dict, y_upper: float) -> None:
    label_y = min(row["total"] + 5.0, y_upper - 2.0)
    ax.annotate(
        f"总计 {row['total']:.2f} ms",
        xy=(x, row["total"]),
        xytext=(x, label_y),
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=C["ink"],
        arrowprops={"arrowstyle": "-", "color": C["slate"], "lw": 0.65},
        bbox=_label_box(C["slate"]),
        clip_on=False,
    )


def _render_fig07_panel_a(splits: dict[str, dict], ax: plt.Axes) -> None:
    positions = {"val_full": 3.0, "val_cascade": 2.42, "test_full": 1.38, "test_cascade": 0.80}
    labels = ["Val 全12路", "Val 级联", "Test 全12路", "Test 级联"]
    rows = {
        "val_full": _latency_rows(splits["val"])[0],
        "val_cascade": _latency_rows(splits["val"])[1],
        "test_full": _latency_rows(splits["test"])[0],
        "test_cascade": _latency_rows(splits["test"])[1],
    }
    y_upper = 3.88
    ax.axvspan(56.5, 60.5, color=C["slate"], alpha=0.10, zorder=1)
    ax.text(62.0, y_upper - 0.02, "≈58 ms\n解码墙", ha="left", va="top", fontsize=7.1, color=C["slate"], linespacing=1.05, bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.0})
    ax.axhline(1.88, color=C["grid"], lw=0.9, zorder=0)
    text_x = {"val_full": 134.0, "val_cascade": 94.0, "test_full": 135.0, "test_cascade": 102.0}
    for key, y in positions.items():
        row = rows[key]
        left = 0.0
        for _, segment, color in LATENCY_SEGMENTS:
            width = row[segment]
            ax.barh(y, width, left=left, height=0.28, color=color, edgecolor="white", linewidth=0.9, zorder=2)
            if segment == "decode":
                ax.text(left + width / 2.0, y, f"{row['decode']:.1f} ms · {row['decode_share']:.1%}", ha="center", va="center", fontsize=7.2, color="white", fontweight="bold", zorder=4)
            elif segment == "stage1" and width >= 8.0:
                ax.text(left + width / 2.0, y, f"{width:.1f}", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold", zorder=4)
            elif segment == "stage2" and width >= 8.0:
                ax.text(left + width / 2.0, y + 0.20, f"{width:.1f}", ha="center", va="bottom", fontsize=6.8, color=C["pine_green"], fontweight="bold", zorder=4)
            left += width
        ax.text(text_x[key], y, f"总计 {row['total']:.2f} ms", ha="left", va="center", fontsize=7.4, color=C["ink"], bbox=_label_box(C["slate"]), zorder=5)
    for full_key, cascade_key in (("val_full", "val_cascade"), ("test_full", "test_cascade")):
        full = rows[full_key]
        cascade = rows[cascade_key]
        ax.text(164.0, positions[cascade_key], f"Stage 2 节省 {full['stage2']-cascade['stage2']:.2f} ms\nStage 1 新增 {cascade['stage1']:.2f} ms\n净省 {full['total']-cascade['total']:.2f} ms · 提速 {full['total']/cascade['total']:.2f}×", ha="left", va="center", fontsize=6.3, color=C["ink"], linespacing=1.16, bbox={"fc": "white", "ec": C["light_slate"], "lw": 0.55, "pad": 1.4, "alpha": 0.96}, zorder=6)
    ax.set_yticks([positions[key] for key in positions])
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.set_xlim(0, 245)
    ax.set_ylim(0.45, y_upper)
    ax.set_xticks([0, 40, 80, 120, 160])
    ax.set_xlabel("平均耗时（ms）", fontsize=9.1)
    ax.tick_params(axis="y", pad=7)
    style_axis(ax, grid_axis="x")


def _latency_break_even(data: Figure7Data) -> tuple[float, float, float]:
    full_mean = float(np.mean([run["total_ms"] for run in data.full_runs]))
    k = np.array([run["k"] for run in data.cascade_runs], dtype=float)
    y = np.array([run["total_ms"] for run in data.cascade_runs], dtype=float)
    slope, intercept = np.polyfit(k, y, 1)
    return float(slope), float(intercept), float((full_mean - intercept) / slope)


def _binned_latency(data: Figure7Data) -> dict[int, list[float]]:
    return {k: [run["total_ms"] for run in data.cascade_runs if run["k"] == k] for k in range(7)}


def _render_fig07_panel_b(data: Figure7Data, ax: plt.Axes) -> tuple[float, float, float]:
    full_mean = float(np.mean([run["total_ms"] for run in data.full_runs]))
    binned = _binned_latency(data)
    for k in range(7):
        if not binned[k]:
            continue
        val = np.array([run["total_ms"] for run in data.cascade_runs if run["k"] == k and run["split"] == "val"])
        test = np.array([run["total_ms"] for run in data.cascade_runs if run["k"] == k and run["split"] == "test"])
        if len(val):
            ax.scatter(np.full(len(val), k) - 0.10, val, s=16, color=C["steel_blue"], alpha=0.55, edgecolor="white", linewidth=0.35, zorder=3)
        if len(test):
            ax.scatter(np.full(len(test), k) + 0.10, test, s=19, color=C["terracotta"], marker="D", alpha=0.62, edgecolor="white", linewidth=0.35, zorder=3)
        q1, median, q3 = np.percentile(binned[k], [25, 50, 75])
        ax.plot([k, k], [q1, q3], color=C["deep_blue"], lw=1.4, zorder=4)
        ax.plot([k - 0.12, k + 0.12], [median, median], color=C["deep_blue"], lw=1.8, zorder=5)
    medians = np.array([np.median(binned[k]) if binned[k] else np.nan for k in range(7)])
    valid = ~np.isnan(medians)
    ax.plot(np.arange(7)[valid], medians[valid], color=C["deep_blue"], lw=1.35, zorder=4)
    ax.axhline(full_mean, color=C["slate"], lw=1.0, ls=(0, (3, 3)), zorder=1)
    slope, intercept, break_even = _latency_break_even(data)
    k_extrap = np.linspace(0, 9.2, 100)
    ax.plot(k_extrap, intercept + slope * k_extrap, color=C["slate"], lw=0.9, ls=":", alpha=0.75, zorder=1)
    ax.axvline(break_even, color=C["brick_red"], lw=1.0, ls=(0, (3, 2)), zorder=1)
    ax.scatter([break_even], [full_mean], s=35, color=C["brick_red"], marker="X", edgecolor="white", linewidth=0.6, zorder=6)
    ax.annotate(
        f"线性盈亏平衡\nk≈{break_even:.2f}",
        xy=(break_even, full_mean),
        xytext=(7.30, full_mean - 13.5),
        fontsize=7.4,
        color=C["brick_red"],
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": C["brick_red"], "lw": 0.7},
        bbox=_label_box(C["brick_red"]),
    )
    ax.annotate(
        f"k=0 阴性跳过\n中位 {medians[0]:.1f} ms",
        xy=(0.0, medians[0]),
        xytext=(0.32, 68.8),
        fontsize=7.5,
        color=C["pine_green"],
        arrowprops={"arrowstyle": "-", "color": C["pine_green"], "lw": 0.8},
        bbox=_label_box(C["pine_green"]),
    )
    ax.text(0.02, 0.98, f"190 次级联计时样本\nOLS: {intercept:.1f} + {slope:.2f}k ms\nk=6 无实测样本", transform=ax.transAxes, ha="left", va="top", fontsize=7.4, color=C["muted"], linespacing=1.25, bbox={"fc": "white", "ec": C["light_slate"], "lw": 0.6, "pad": 2.5, "alpha": 0.94})
    ax.set_xlim(-0.45, 9.25)
    ax.set_ylim(64.0, full_mean * 1.15)
    ax.set_xticks(range(7))
    ax.set_xlabel("选中路数 k", fontsize=9.1)
    ax.set_ylabel("端到端耗时（ms）", fontsize=9.1)
    handles = [
        Line2D([], [], marker="o", color=C["steel_blue"], lw=0, ms=4.0, label="Val 单次计时"),
        Line2D([], [], marker="D", color=C["terracotta"], lw=0, ms=3.6, label="Test 单次计时"),
        Line2D([], [], color=C["deep_blue"], lw=1.5, label="分桶中位数"),
        Line2D([], [], color=C["slate"], lw=1.0, ls=(0, (3, 3)), label=f"全 12 路均值 {full_mean:.2f} ms"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.94, edgecolor=C["light_slate"], fontsize=7.0, ncol=2, columnspacing=1.0)
    style_axis(ax)
    subaxis_label(ax, "散点为 125 Val + 65 Test 次计时；k 由同帧选中相机列表计数")
    panel_title(ax, f"(b) 级联相对固定 12 路的盈亏平衡点位于 k≈{break_even:.2f}", y=1.13)
    return slope, intercept, break_even


def render_fig07() -> tuple[plt.Figure, dict[str, str]]:
    data = load_figure7_data()
    fig = plt.figure(figsize=(13.1, 5.75))
    grid = fig.add_gridspec(1, 2, left=0.070, right=0.985, bottom=0.285, top=0.750, width_ratios=[1.02, 0.98], wspace=0.28)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    _render_fig07_panel_a(data.splits, ax_a)
    panel_title(ax_a, "(a) Val/Test 级联解码占比 63.95%/63.00%，固定墙同步上升", y=1.14)
    subaxis_label(ax_a, "Val 25 帧 / Test 开发集 13 帧；每项为 5 次重复运行均值")
    slope, intercept, break_even = _render_fig07_panel_b(data, ax_b)
    val_rows = _latency_rows(data.splits["val"])
    test_rows = _latency_rows(data.splits["test"])
    handles = [Patch(color=color, label=label) for label, _, color in LATENCY_SEGMENTS]
    ax_a.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, -0.29), ncol=3, frameon=False, fontsize=6.8, columnspacing=1.0, handlelength=1.0)
    val_saving = data.splits["val"]["comparison"]["mean_saving_pct"]["total"]
    test_saving = data.splits["test"]["comparison"]["mean_saving_pct"]["total"]
    figure_header(
        fig,
        f"级联将 Val/Test 端到端耗时降低 {val_saving:.2f}%/{test_saving:.2f}%，约 58 ms 解码固定墙升至 63%",
        "同帧配对计时，CUDA 同步；预加载解码字节，不计磁盘读取、模型加载、评分与进程启动",
    )
    figure_footer(
        fig,
        f"数据来源：{LATENCY_PATH}。路由/回传及其他精确均值：Val {val_rows[1]['auxiliary_parts'][0]:.3f}+{val_rows[1]['auxiliary_parts'][1]:.3f}+{val_rows[1]['auxiliary_parts'][2]:.3f} ms，Test {test_rows[1]['auxiliary_parts'][0]:.3f}+{test_rows[1]['auxiliary_parts'][1]:.3f}+{test_rows[1]['auxiliary_parts'][2]:.3f} ms。OLS 外推不是 k=6 实测覆盖。",
    )
    return fig, {
        "val_full_ms": f"{val_rows[0]['total']:.3f}",
        "val_cascade_ms": f"{val_rows[1]['total']:.3f}",
        "val_decode_share": pct(val_rows[1]["decode_share"]),
        "test_full_ms": f"{test_rows[0]['total']:.3f}",
        "test_cascade_ms": f"{test_rows[1]['total']:.3f}",
        "test_decode_share": pct(test_rows[1]["decode_share"]),
        "val_mean_saving_pct": f"{val_saving:.2f}%",
        "test_mean_saving_pct": f"{test_saving:.2f}%",
        "samples": str(len(data.cascade_runs)),
        "break_even_k": f"{break_even:.4f}",
        "ols_slope_ms_per_k": f"{slope:.4f}",
    }


def _render_fig08_panel_a(fig: plt.Figure, data: Figure8Data, ax: plt.Axes) -> None:
    matrix = data.matrix
    cmap = LinearSegmentedColormap.from_list("difficulty_cooccurrence", ["#F8FAFC", "#DCE9F2", "#8FB8CC", C["deep_blue"]])
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=60, interpolation="nearest", aspect="auto")
    for i in range(6):
        for j in range(6):
            value = int(matrix[i, j])
            color = "white" if value >= 32 else C["ink"]
            ax.text(j, i - 0.10, str(value), ha="center", va="center", fontsize=8.5, fontweight="bold" if i == j else "normal", color=color)
            ax.text(j, i + 0.20, f"{100.0 * value / 60.0:.0f}%", ha="center", va="center", fontsize=6.8, color=color)
    ax.set_xticks(np.arange(6))
    ax.set_yticks(np.arange(6))
    ax.set_xticklabels(DIFFICULTY_SHORT_LABELS, fontsize=6.7, linespacing=1.05)
    ax.set_yticklabels(DIFFICULTY_SHORT_LABELS, fontsize=6.7, linespacing=1.05)
    ax.tick_params(axis="both", length=0, pad=3)
    ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(which="minor", length=0)
    colorbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
    colorbar.set_ticks([0, 20, 40, 60])
    colorbar.ax.tick_params(labelsize=6.8, length=2)
    colorbar.set_label("行数", fontsize=7.1, color=C["muted"], labelpad=3)
    subaxis_label(ax, "6 类标签两两共现行数，格内第二行为占 60 行百分比\n*seg_low_recall 仅对一级已选切块打标（n=19），不含一级漏选的 4 块联合盲区")
    panel_title(ax, "(a) edge_touch × cross_tile × low_mass 三标签共现 27 行（45.0%）", y=1.12)


def _render_fig08_panel_b(fig: Figure8Data, ax: plt.Axes) -> None:
    rows = fig.rows
    groups = {
        "一级命中 / 二级召回≥0.30": [row for row in rows if row["selected_grid"] and row["recall"] >= 0.30],
        "一级命中 / 二级召回<0.30": [row for row in rows if row["selected_grid"] and row["recall"] < 0.30],
        "一级漏选 / 二级召回≥0.30": [row for row in rows if not row["selected_grid"] and row["recall"] >= 0.30],
        "一级漏选 / 二级召回<0.30": [row for row in rows if not row["selected_grid"] and row["recall"] < 0.30],
    }
    styles = {
        "一级命中 / 二级召回≥0.30": {"color": C["steel_blue"], "marker": "o", "alpha": 0.72, "size": 23},
        "一级命中 / 二级召回<0.30": {"color": C["terracotta"], "marker": "^", "alpha": 0.82, "size": 28},
        "一级漏选 / 二级召回≥0.30": {"color": C["slate"], "marker": "s", "alpha": 0.78, "size": 25},
        "一级漏选 / 二级召回<0.30": {"color": C["brick_red"], "marker": "X", "alpha": 0.93, "size": 48},
    }
    for name, group in groups.items():
        style = styles[name]
        ax.scatter(
            [row["pixels"] for row in group],
            [row["recall"] for row in group],
            marker=style["marker"],
            color=style["color"],
            alpha=style["alpha"],
            s=style["size"],
            edgecolor="white",
            linewidth=0.55,
            zorder=4,
        )
    ax.set_xscale("log")
    ax.set_xlim(45, 23000)
    ax.set_ylim(-0.07, 1.15)
    ax.add_patch(Rectangle((45, -0.03), 23000 - 45, 0.33, facecolor=C["brick_red"], alpha=0.075, edgecolor="none", zorder=0))
    blind = groups["一级漏选 / 二级召回<0.30"]
    ax.text(0.97, 0.94, f"一级漏选且二级召回<0.30\n联合盲区 {len(blind)}/60 块\n像素 {min(row['pixels'] for row in blind)}–{max(row['pixels'] for row in blind)} px", transform=ax.transAxes, ha="right", va="top", fontsize=7.6, color=C["brick_red"], linespacing=1.25, bbox={"fc": "white", "ec": C["brick_red"], "lw": 0.65, "pad": 3.0, "alpha": 0.94})
    ax.axvline(1000, color=C["slate"], lw=0.9, ls=(0, (3, 3)), zorder=1)
    ax.text(1040, 1.09, "低像素量阈值 1,000 px", fontsize=7.0, color=C["slate"], va="top", bbox={"fc": "white", "ec": "none", "alpha": 0.86, "pad": 0.7})
    blind_label_offsets = {"M": (-7, -12), "N": (2, -19), "I": (-7, -26), "D": (9, -12)}
    for row in sorted(blind, key=lambda item: item["pixels"]):
        offset = blind_label_offsets[row["tile"]]
        arrow = {"arrowstyle": "-", "color": C["brick_red"], "lw": 0.55} if abs(offset[1]) > 12 else None
        ax.annotate(row["tile"], xy=(row["pixels"], row["recall"]), xytext=offset, textcoords="offset points", ha="center", va="center", fontsize=6.7, color=C["brick_red"], arrowprops=arrow, annotation_clip=False)
    ax.set_xlabel("逐块裂缝像素数（对数轴）", fontsize=9.1)
    ax.set_ylabel("二级分割召回率", fontsize=9.1)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    style_axis(ax, grid_axis="both")
    handles = [
        Line2D([], [], marker=styles[name]["marker"], color=styles[name]["color"], lw=0, ms=5.0, label=f"{name}（{len(group)}）")
        for name, group in groups.items()
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, -0.18), ncol=2, frameon=False, fontsize=6.8, handletextpad=0.45, columnspacing=0.8, labelspacing=0.45)
    subaxis_label(ax, "阴影为一级漏选且二级召回<0.30；散点同时编码一级命中与二级召回")
    panel_title(ax, "(b) 一级漏选 8 块全部贴边，其中 4 块落入双阶段盲区", y=1.12)


def render_fig08() -> tuple[plt.Figure, dict[str, str]]:
    data = load_figure8_data()
    fig = plt.figure(figsize=(13.3, 6.25))
    grid = fig.add_gridspec(1, 2, left=0.065, right=0.985, bottom=0.235, top=0.745, width_ratios=[0.93, 1.07], wspace=0.24)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    _render_fig08_panel_a(fig, data, ax_a)
    _render_fig08_panel_b(data, ax_b)
    triple = sum(all(label in row["labels"] for label in ("edge_touch_proxy", "cross_tile_proxy", "low_pixel_mass")) for row in data.rows)
    missed = sum(not row["selected_grid"] for row in data.rows)
    missed_edge = sum(not row["selected_grid"] and row["edge_touch"] for row in data.rows)
    blind = sum(not row["selected_grid"] and row["recall"] < 0.30 for row in data.rows)
    low_recall = sum(row["recall"] < 0.30 for row in data.rows)
    figure_header(
        fig,
        "困难集的结构性难点集中在贴边、跨块与低像素量，4 块同时失守一级选路和二级召回",
        "60 个困难阳性切块的真实标签、一级命中状态与二级 Recall；矩阵及散点使用同一行级样本",
    )
    figure_footer(
        fig,
        f"数据来源：{DIFFICULTY_PATH}。60 行中低像素量 37（61.7%）、贴边 56（93.3%）、跨块 46（76.7%）；三标签共现 {triple}（{pct(triple / 60, 1)}），一级漏选 {missed} 块、其中贴边 {missed_edge} 块，双阶段联合盲区 {blind} 块。面板 (b) 按全部 60 行 recall<0.30 计 23 块，其中联合盲区 4 块；该统计与面板 (a) 的 n=19 已选切块口径分开。",
    )
    return fig, {
        "rows": "60",
        "low_pixel_mass": "37",
        "edge_touch_proxy": "56",
        "cross_tile_proxy": "46",
        "cooccur_triple": str(triple),
        "grid_missed": str(missed),
        "joint_blind": str(blind),
        "all_low_recall": str(low_recall),
    }


def _render_fig09_panel_a(data: Figure9Data, ax: plt.Axes) -> None:
    metric_styles = {
        "dice": {"label": "Dice", "color": C["deep_blue"], "marker": "o", "ls": "-"},
        "recall": {"label": "Recall", "color": C["pine_green"], "marker": "s", "ls": "-"},
        "precision": {"label": "Precision", "color": C["indigo"], "marker": "^", "ls": "--"},
    }
    names = list(DOMAIN_PATHS)
    x = np.arange(3)
    for metric, style in metric_styles.items():
        values = np.array([data.datasets[name]["variants"]["dynamic"][metric] for name in names], dtype=float)
        ax.plot(x, values, color=style["color"], marker=style["marker"], ms=4.4, lw=1.7, ls=style["ls"], label=style["label"], zorder=3)
    val_values = np.array([data.datasets[names[0]]["variants"]["dynamic"][metric] for metric in metric_styles])
    val_label = f"Val: Recall {100*val_values[1]:.2f}% / Dice {100*val_values[0]:.2f}% / Precision {100*val_values[2]:.2f}%"
    ax.annotate(val_label, xy=(0.0, val_values.mean()), xytext=(-0.275, 0.407), textcoords="data", ha="left", va="center", fontsize=6.2, color=C["ink"], arrowprops={"arrowstyle": "-", "color": C["slate"], "lw": 0.65}, bbox={"fc": "white", "ec": C["light_slate"], "lw": 0.55, "alpha": 0.96, "pad": 2.0}, zorder=6)
    test_offsets = {"dice": (13, 9), "recall": (5, 11), "precision": (0, -12)}
    for metric, style in metric_styles.items():
        value = data.datasets[names[1]]["variants"]["dynamic"][metric]
        offset = test_offsets[metric]
        arrow = {"arrowstyle": "-", "color": style["color"], "lw": 0.65} if metric == "dice" else None
        ax.annotate(f"{style['label']} {100*value:.2f}%", xy=(1.0, value), xytext=offset, textcoords="offset points", ha="left" if metric == "dice" else "center", va="center", fontsize=6.7, color=style["color"], arrowprops=arrow, zorder=6)
    endpoint_values = [data.datasets[names[-1]]["variants"]["dynamic"][metric] for metric in metric_styles]
    placed = spread_endpoint_labels(endpoint_values, 0.028, 0.18, 0.67)
    for metric, value, label_y in zip(metric_styles, endpoint_values, placed):
        style = metric_styles[metric]
        ax.annotate(f"{style['label']} {100*value:.2f}%", xy=(2.0, value), xytext=(2.10, label_y), textcoords="data", ha="left", va="center", fontsize=7.3, color=style["color"], arrowprops={"arrowstyle": "-", "color": style["color"], "lw": 0.65}, annotation_clip=False)
    for left, right, label in ((0, 1, "Test−Val"), (1, 2, "A/C−Test")):
        delta_lines = []
        for metric in metric_styles:
            delta = 100.0 * (data.datasets[names[right]]["variants"]["dynamic"][metric] - data.datasets[names[left]]["variants"]["dynamic"][metric])
            delta_lines.append(f"{metric_styles[metric]['label']} {delta:+.2f}")
        ax.text((left + right) / 2.0, 0.608, f"{label}\n" + " · ".join(delta_lines), ha="center", va="bottom", fontsize=6.7, color=C["muted"], linespacing=1.18, bbox={"fc": "white", "ec": C["light_slate"], "lw": 0.5, "alpha": 0.94, "pad": 2.0})
    ax.set_xlim(-0.30, 2.10)
    ax.set_ylim(0.18, 0.66)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_yticks([0.20, 0.30, 0.40, 0.50, 0.60])
    ax.set_yticklabels(["20%", "30%", "40%", "50%", "60%"])
    ax.set_ylabel("dynamic 策略指标", fontsize=9.1)
    style_axis(ax)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor=C["light_slate"], fontsize=7.1, ncol=1)
    subaxis_label(ax, "Tunnel B Val 20 阳帧 / Test 13 阳帧 / Tunnel A/C 81 阳帧；Δ 单位 pt")
    panel_title(ax, "(a) A/C 域 Dice 较 Val 降 14.58 pt，Precision 降 17.48 pt", y=1.12)


def _render_fig09_panel_b(fig: plt.Figure, data: Figure9Data, subgrid) -> None:
    ax_budget = fig.add_subplot(subgrid[0, 0])
    ax_miss = fig.add_subplot(subgrid[1, 0], sharex=ax_budget)
    names = list(DOMAIN_PATHS)
    x = np.arange(3)
    width = 0.23
    offsets = {"dynamic": -width, "threshold": 0.0, "full": width}
    for policy in DOMAIN_STYLES:
        style = DOMAIN_STYLES[policy]
        variants = [data.datasets[name]["variants"][policy] for name in names]
        bars = ax_budget.bar(x + offsets[policy], [value["mean_windows"] for value in variants], width=width, color=style["color"], alpha=0.88, edgecolor="white", linewidth=0.8, label=style["label"], zorder=2)
        for bar, value in zip(bars, variants):
            ax_budget.text(bar.get_x() + bar.get_width() / 2.0, value["mean_windows"] + 0.10, f"{value['mean_windows']:.2f}", ha="center", va="bottom", fontsize=6.7, color=style["color"])
    ax_budget.set_ylim(0, 14.6)
    ax_budget.set_yticks([0, 4, 8, 12])
    ax_budget.set_ylabel("平均窗口数", fontsize=8.7, color=C["muted"])
    ax_budget.tick_params(axis="x", labelbottom=False)
    style_axis(ax_budget)
    ax_budget.legend(loc="upper left", ncol=3, frameon=False, fontsize=6.8, handlelength=1.2, columnspacing=0.8)
    dynamic = [data.datasets[name]["variants"]["dynamic"] for name in names]
    miss_pct = [100.0 * value["missed_positive_frames"] / value["positive_frames"] for value in dynamic]
    ax_miss.bar(x, miss_pct, width=0.48, color=C["brick_red"], alpha=0.18, edgecolor=C["brick_red"], linewidth=0.7, zorder=2)
    ax_miss.plot(x, miss_pct, color=C["brick_red"], marker="X", ms=6.0, lw=1.4, ls=(0, (2, 2)), zorder=4)
    for idx, (value, variant) in enumerate(zip(miss_pct, dynamic)):
        ax_miss.annotate(f"{value:.1f}% · {variant['missed_positive_frames']}/{variant['positive_frames']}", xy=(idx, value), xytext=(idx + (0.12 if idx < 2 else -0.12), value + 0.85), textcoords="data", ha="center", va="bottom", fontsize=6.9, color=C["brick_red"], bbox={"fc": "white", "ec": C["brick_red"], "lw": 0.45, "alpha": 0.94, "pad": 1.0}, zorder=5)
    ax_miss.set_ylim(0, 16.5)
    ax_miss.set_yticks([0, 4, 8, 12, 16])
    ax_miss.set_yticklabels(["0%", "4%", "8%", "12%", "16%"])
    ax_miss.set_ylabel("阳性漏检率", fontsize=8.7, color=C["brick_red"])
    ax_miss.tick_params(axis="y", colors=C["brick_red"], labelsize=8.0)
    ax_miss.set_xticks(x)
    ax_miss.set_xticklabels(names, fontsize=8.0)
    style_axis(ax_miss)
    subaxis_label(ax_budget, "上：mean_windows（个/帧）；下：dynamic 阳性整帧漏检率（%）")
    panel_title(ax_budget, "(b) A/C 域 dynamic 每帧 3.35 窗，却漏检 10/81 阳帧", y=1.12)


def render_fig09() -> tuple[plt.Figure, dict[str, str]]:
    data = load_figure9_data()
    fig = plt.figure(figsize=(13.0, 5.60))
    grid = fig.add_gridspec(1, 2, left=0.070, right=0.965, bottom=0.215, top=0.745, width_ratios=[1.02, 1.0], wspace=0.36)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_b.remove()
    right_grid = grid[0, 1].subgridspec(2, 1, height_ratios=[1.7, 1.0], hspace=0.15)
    _render_fig09_panel_a(data, ax_a)
    _render_fig09_panel_b(fig, data, right_grid)
    dynamic = {name: data.datasets[name]["variants"]["dynamic"] for name in DOMAIN_PATHS}
    deltas = {metric: dynamic["Tunnel A/C"][metric] - dynamic["Tunnel B Val"][metric] for metric in ("dice", "recall", "precision")}
    figure_header(
        fig,
        "Tunnel A/C 上 dynamic 的 Dice 与 Precision 分别下降 14.58 pt、17.48 pt，Recall 下降 11.06 pt",
        "Tunnel B Val 与 Test 同模型同策略；Tunnel A/C 为跨隧道 100 帧、81 个阳性帧，窗口预算与阳性漏检一并核验",
    )
    figure_footer(
        fig,
        f"数据来源：{DOMAIN_PATHS['Tunnel B Val']}、{DOMAIN_PATHS['Tunnel B Test']}、{DOMAIN_PATHS['Tunnel A/C']}。dynamic 的 Dice/Recall/Precision：Val {pct(dynamic['Tunnel B Val']['dice'])}/{pct(dynamic['Tunnel B Val']['recall'])}/{pct(dynamic['Tunnel B Val']['precision'])}，Test {pct(dynamic['Tunnel B Test']['dice'])}/{pct(dynamic['Tunnel B Test']['recall'])}/{pct(dynamic['Tunnel B Test']['precision'])}，A/C {pct(dynamic['Tunnel A/C']['dice'])}/{pct(dynamic['Tunnel A/C']['recall'])}/{pct(dynamic['Tunnel A/C']['precision'])}。",
    )
    return fig, {
        "dynamic_val_dice": pct(dynamic["Tunnel B Val"]["dice"]),
        "dynamic_test_dice": pct(dynamic["Tunnel B Test"]["dice"]),
        "dynamic_ac_dice": pct(dynamic["Tunnel A/C"]["dice"]),
        "delta_dice_val_ac": f"{100*deltas['dice']:.2f} pt",
        "ac_windows": f"{dynamic['Tunnel A/C']['mean_windows']:.2f}",
        "ac_missed": f"{dynamic['Tunnel A/C']['missed_positive_frames']}/{dynamic['Tunnel A/C']['positive_frames']}",
    }


FIG_SPECS_PART2: dict[str, FigureSpec] = {
    "fig07": FigureSpec("fig07", "fig07_e2e_latency_amdahl_and_scaling.svg", render_fig07),
    "fig08": FigureSpec("fig08", "fig08_difficulty_v3_cooccurrence_and_error.svg", render_fig08),
    "fig09": FigureSpec("fig09", "fig09_cross_tunnel_domain_shift.svg", render_fig09),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 Slice 2 图表组 2")
    parser.add_argument("--figures", nargs="+", choices=sorted(FIG_SPECS_PART2), help="选择要生成的图；省略时生成全部")
    return parser.parse_args()


def main() -> int:
    setup_theme()
    args = parse_args()
    keys = args.figures or list(FIG_SPECS_PART2)
    for key in keys:
        spec = FIG_SPECS_PART2[key]
        fig, summary = spec.renderer()
        svg_path, png_path = export_figure(spec, fig)
        with Image.open(png_path) as image:
            width, height = image.size
            dpi = image.info.get("dpi", (0.0, 0.0))
        require(width > 2500 and height > 900, f"PNG 尺寸异常: {width}x{height}")
        require(abs(float(dpi[0]) - DPI) < 0.5 and abs(float(dpi[1]) - DPI) < 0.5, f"PNG DPI 异常: {dpi}")
        print(f"[ok] {key} svg={svg_path.relative_to(ROOT)} ({svg_path.stat().st_size:,} B) png={png_path.relative_to(ROOT)} ({width}x{height}, {dpi[0]:.0f} DPI)")
        for name, value in summary.items():
            print(f"[metric] {key}.{name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
