# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import filecmp
import json
import math
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CHART_DIR = ROOT / "docs" / "html" / "assets" / "charts"
PREVIEW_DIR = ROOT / "tmp" / "chart_previews"
CASE_IMAGE_DIR = ROOT / "docs" / "html" / "assets" / "images"
DPI = 300
FONT_STACK = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]

C = {
    "deep_blue": "#1B4F72",
    "steel_blue": "#2E86AB",
    "terracotta": "#C85A17",
    "pine_green": "#1F7A6E",
    "brick_red": "#B83A3A",
    "slate": "#64748B",
    "light_slate": "#CBD5E1",
    "grid": "#E2E8F0",
    "indigo": "#6D597A",
    "amber": "#D9822B",
    "ink": "#111827",
    "muted": "#475569",
}

STAGE1_COMPARISON_VALUES = {
    "v1": "v1",
    "v2": "v2",
    "v3": "v3",
    "v4": "v4",
    "v5": "v5",
    "v6": "v6",
    "v7": "v7",
    "v8": "v8",
    "v9": "v9_oof",
    "v10": "v10_oof",
}
STAGE1_XLABELS = ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10_oof"]


@dataclass(frozen=True)
class FigureSpec:
    key: str
    filename: str
    renderer: Callable[[], tuple[plt.Figure, dict[str, str]]]


@dataclass(frozen=True)
class Figure2Data:
    versions: list[str]
    val_win: np.ndarray
    test_win: np.ndarray
    val_top4: np.ndarray
    test_top4: np.ndarray
    v8_history: np.ndarray
    v10_history: np.ndarray
    grid_win: tuple[float, float]
    evidence_win: tuple[float, float]
    grid_top4: tuple[float, float]
    evidence_top4: tuple[float, float]


@dataclass(frozen=True)
class Figure3Data:
    calibration: dict
    trials: list[dict]
    per_frame: list[dict]
    background_probs: np.ndarray
    positive_probs: np.ndarray
    negative_frame_max: np.ndarray
    val_negative_frame_max: np.ndarray
    frame_profiles: dict[str, dict]


@dataclass(frozen=True)
class Figure6Data:
    bench: dict[str, dict]
    v3_metrics: dict
    cascade: dict[str, dict]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(actual: float, expected: float, tolerance: float = 5e-6) -> bool:
    return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tolerance)


def load_json(relative_path: str | Path) -> dict:
    path = ROOT / relative_path
    require(path.is_file(), f"缺少数据文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def setup_theme() -> None:

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONT_STACK,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "report-figures",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": C["slate"],
            "axes.linewidth": 0.75,
            "axes.labelcolor": C["ink"],
            "axes.titlecolor": C["ink"],
            "xtick.color": C["muted"],
            "ytick.color": C["muted"],
            "text.color": C["ink"],
            "savefig.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C["light_slate"])
    ax.spines["bottom"].set_color(C["light_slate"])
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=C["grid"], linewidth=0.7, linestyle="--", zorder=0)
    ax.tick_params(labelsize=8.3, length=2.5, width=0.65)


def spread_endpoint_labels(values: list[float], min_gap: float, lower: float, upper: float) -> list[float]:
    require(min_gap > 0.0 and upper > lower, "端点标签间距参数无效")
    order = sorted(range(len(values)), key=lambda idx: float(values[idx]))
    placed = [0.0] * len(values)
    cursor = max(lower, float(values[order[0]]))
    for idx in order:
        cursor = max(cursor, float(values[idx]))
        placed[idx] = cursor
        cursor += min_gap
    overflow = placed[order[-1]] - upper
    if overflow > 0.0:
        for idx in reversed(order):
            placed[idx] -= overflow
            overflow = max(0.0, float(values[idx]) - placed[idx])
    for left_idx, right_idx in zip(order, order[1:]):
        require(placed[right_idx] >= placed[left_idx], "端点标签顺序不得倒置")
        require(placed[right_idx] - placed[left_idx] >= min_gap - 1e-12, "端点标签最小间距不足")
    return placed


def stacked_segments(total_width: float, segments: list[tuple[str, float]]) -> tuple[list[tuple[str, float, bool]], float]:
    threshold = 0.12 * total_width
    visible = [(label, float(value), float(value) >= threshold) for label, value in segments]
    merged = sum(value for _, value, is_visible in visible if not is_visible)
    return visible, merged


def panel_title(ax: plt.Axes, text: str, y: float = 1.12) -> None:
    ax.text(
        0.0,
        y,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.7,
        fontweight="bold",
        color=C["ink"],
        clip_on=False,
    )


def subaxis_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.0,
        1.02,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.6,
        color=C["muted"],
        clip_on=False,
    )


def figure_header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.055, 0.975, title, ha="left", va="top", fontsize=12.8, fontweight="bold", color=C["ink"])
    fig.text(0.055, 0.925, subtitle, ha="left", va="top", fontsize=8.8, color=C["muted"])


def figure_footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.055, 0.024, text, ha="left", va="bottom", fontsize=7.9, color=C["slate"])


def pct(value: float, digits: int = 2) -> str:
    return f"{100.0 * float(value):.{digits}f}%"


def signed_pt(value: float, digits: int = 2) -> str:
    return f"{100.0 * float(value):+.{digits}f} pt"


def rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    return np.array([np.std(values[max(0, i - window + 1) : i + 1], ddof=0) for i in range(len(values))])


def line_end_label(ax: plt.Axes, x: float, y: float, text: str, color: str, dx: float = 0.18, dy: float = 0.0) -> None:
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(x + dx, y + dy),
        textcoords="data",
        ha="left",
        va="center",
        fontsize=8.2,
        color=color,
        clip_on=False,
    )


def empirical_pareto(points: list[dict]) -> list[dict]:
    unique: dict[tuple[float, float], dict] = {}
    for point in points:
        key = (round(float(point["mean_cameras"]), 6), round(float(point["candidate_coverage"]), 6))
        unique[key] = point
    values = list(unique.values())
    frontier = []
    for point in values:
        dominated = any(
            other["mean_cameras"] <= point["mean_cameras"]
            and other["candidate_coverage"] >= point["candidate_coverage"]
            and (
                other["mean_cameras"] < point["mean_cameras"]
                or other["candidate_coverage"] > point["candidate_coverage"]
            )
            for other in values
        )
        if not dominated:
            frontier.append(point)
    return sorted(frontier, key=lambda item: (item["mean_cameras"], item["candidate_coverage"]))

def load_figure2_data() -> Figure2Data:
    versions = list(STAGE1_COMPARISON_VALUES)
    val_win = []
    test_win = []
    val_top4 = []
    test_top4 = []
    baseline: dict[str, dict] = {}
    for label, directory in STAGE1_COMPARISON_VALUES.items():
        comparison = load_json(f"outputs/runs/stage1/cross_camera_ranker_{directory}/comparison.json")
        cross = comparison["cross_camera"]
        val_win.append(cross["val"]["ranking"]["pairwise_win_rate"])
        test_win.append(cross["test"]["ranking"]["pairwise_win_rate"])
        val_top4.append(cross["val"]["ranking"]["budgets"]["4"]["pixel_coverage"])
        test_top4.append(cross["test"]["ranking"]["budgets"]["4"]["pixel_coverage"])
        if not baseline:
            baseline = comparison
        require(cross["val"]["ranking"]["pair_count"] == 387, f"{label} Val 成对样本数应为 387")
        require(cross["test"]["ranking"]["pair_count"] == 234, f"{label} Test 成对样本数应为 234")

    v8_history = load_json("outputs/runs/stage1/cross_camera_ranker_v8/history.json")
    v10_history = load_json("outputs/runs/stage1/cross_camera_ranker_v10_oof/history.json")
    require(len(versions) == 10, "Fig 2 版本数应为 10")
    require(close(val_win[-1], 0.8992248062015504), "v10_oof Val win_rate 口径不符")
    require(close(test_win[-1], 0.9615384615384616), "v10_oof Test win_rate 口径不符")
    require(len(v8_history) == 25 and len(v10_history) == 65, "训练历史轮数不符")

    v8_curve = np.array([item["pairwise_win_rate"] for item in v8_history], dtype=float)
    v10_curve = np.array([item["pairwise_win_rate"] for item in v10_history], dtype=float)
    require(np.std(v10_curve[-10:], ddof=0) < 0.45 * np.std(v8_curve[-10:], ddof=0), "末 10 轮波动断言未通过")

    grid = baseline["grid"]
    evidence = baseline["evidence_v1"]
    return Figure2Data(
        versions=versions,
        val_win=np.array(val_win),
        test_win=np.array(test_win),
        val_top4=np.array(val_top4),
        test_top4=np.array(test_top4),
        v8_history=v8_curve,
        v10_history=v10_curve,
        grid_win=(grid["val"]["ranking"]["pairwise_win_rate"], grid["test"]["ranking"]["pairwise_win_rate"]),
        evidence_win=(evidence["val"]["ranking"]["pairwise_win_rate"], evidence["test"]["ranking"]["pairwise_win_rate"]),
        grid_top4=(grid["val"]["ranking"]["budgets"]["4"]["pixel_coverage"], grid["test"]["ranking"]["budgets"]["4"]["pixel_coverage"]),
        evidence_top4=(
            evidence["val"]["ranking"]["budgets"]["4"]["pixel_coverage"],
            evidence["test"]["ranking"]["budgets"]["4"]["pixel_coverage"],
        ),
    )


def render_fig02() -> tuple[plt.Figure, dict[str, str]]:
    data = load_figure2_data()
    fig = plt.figure(figsize=(12.8, 6.8))
    outer = fig.add_gridspec(
        1,
        2,
        left=0.065,
        right=0.985,
        bottom=0.135,
        top=0.745,
        width_ratios=[1.18, 1.0],
        wspace=0.30,
    )
    left = outer[0].subgridspec(2, 1, height_ratios=[3.0, 1.55], hspace=0.30)
    right = outer[1].subgridspec(2, 1, height_ratios=[3.0, 1.55], hspace=0.30)
    ax_a1 = fig.add_subplot(left[0])
    ax_a2 = fig.add_subplot(left[1], sharex=ax_a1)
    ax_b1 = fig.add_subplot(right[0])
    ax_b2 = fig.add_subplot(right[1], sharex=ax_b1)
    for ax in (ax_a1, ax_a2, ax_b1, ax_b2):
        style_axis(ax)

    x = np.arange(len(data.versions))
    ax_a1.axvspan(-0.45, 5.5, color=C["light_slate"], alpha=0.22, zorder=0)
    ax_a1.axvspan(5.5, 7.5, color=C["pine_green"], alpha=0.08, zorder=0)
    ax_a1.axvspan(7.5, 9.45, color=C["steel_blue"], alpha=0.08, zorder=0)
    ax_a2.axvspan(-0.45, 5.5, color=C["light_slate"], alpha=0.22, zorder=0)
    ax_a2.axvspan(5.5, 7.5, color=C["pine_green"], alpha=0.08, zorder=0)
    ax_a2.axvspan(7.5, 9.45, color=C["steel_blue"], alpha=0.08, zorder=0)

    ax_a1.plot(x, data.val_win, color=C["steel_blue"], marker="o", ms=4.2, lw=1.8, label="Val", zorder=3)
    ax_a1.plot(x, data.test_win, color=C["terracotta"], marker="D", ms=3.8, lw=1.8, ls="--", label="Test", zorder=3)
    ax_a1.axhline(data.grid_win[1], color=C["slate"], lw=1.0, ls=(0, (3, 3)), zorder=1)
    ax_a1.axhline(data.evidence_win[1], color=C["slate"], lw=0.9, ls=(0, (1, 3)), zorder=1)
    ax_a1.text(0.08, data.grid_win[1] + 0.004, "grid Test 86.75%", fontsize=7.6, color=C["slate"], bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.8})
    ax_a1.text(8.70, 0.766, "evidence_v1 Test 74.36%", fontsize=7.5, color=C["slate"], ha="left", bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.8})
    ax_a1.text(0.03, 0.675, "v1–v6 Small 主干平台", fontsize=7.5, color=C["muted"], bbox={"fc": "white", "ec": "none", "pad": 1.0})
    ax_a1.text(6.50, 0.675, "v7–v8\nLarge[:13] 转折", fontsize=7.3, color=C["muted"], ha="center", va="center", linespacing=1.08, bbox={"fc": "white", "ec": "none", "pad": 1.0})
    ax_a1.text(8.47, 0.675, "v9–v10\nOOF 双头", fontsize=7.3, color=C["muted"], ha="center", va="center", linespacing=1.08, bbox={"fc": "white", "ec": "none", "pad": 1.0})
    line_end_label(ax_a1, x[-1], data.test_win[-1], "Test 96.15%", C["terracotta"], dy=0.006)
    line_end_label(ax_a1, x[-1], data.val_win[-1], "Val 89.92%", C["steel_blue"], dy=-0.007)
    ax_a1.set_ylim(0.66, 0.985)
    ax_a1.set_xlim(-0.45, 10.2)
    ax_a1.set_ylabel("排序胜率", fontsize=9.5)
    ax_a1.set_yticks([0.70, 0.80, 0.90])
    ax_a1.set_yticklabels(["70%", "80%", "90%"])
    ax_a1.tick_params(axis="x", labelbottom=False)
    ax_a1.legend(loc="upper left", frameon=False, fontsize=8.2, ncol=2, handlelength=1.8, columnspacing=1.2)
    subaxis_label(ax_a1, "成对相机排序胜率（Val 387 对 / Test 234 对）")
    panel_title(ax_a1, "(a) 四代路线将 Test 胜率较 grid 基线（86.75%）推至 96.15%", y=1.20)

    ax_a2.plot(x, data.val_top4, color=C["steel_blue"], marker="o", ms=3.8, lw=1.6, label="Val", zorder=3)
    ax_a2.plot(x, data.test_top4, color=C["terracotta"], marker="D", ms=3.4, lw=1.6, ls="--", label="Test", zorder=3)
    ax_a2.axhline(data.grid_top4[1], color=C["slate"], lw=0.9, ls=(0, (3, 3)))
    ax_a2.axhline(data.evidence_top4[1], color=C["slate"], lw=0.8, ls=(0, (1, 3)))
    ax_a2.text(2.05, 0.895, "grid Test 87.54%", fontsize=7.3, color=C["slate"], bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.8})
    ax_a2.text(4.55, data.evidence_top4[1] + 0.014, "evidence_v1 Test 78.70%", fontsize=7.2, color=C["slate"], bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.8})
    ax_a2.annotate("v2 Test 51.1%", xy=(1.0, data.test_top4[1]), xytext=(1.55, 0.525), fontsize=7.4, color=C["terracotta"], arrowprops={"arrowstyle": "-", "color": C["terracotta"], "lw": 0.8})
    line_end_label(ax_a2, x[-1], data.test_top4[-1], "96.64%", C["terracotta"], dy=0.006)
    line_end_label(ax_a2, x[-1], data.val_top4[-1], "91.61%", C["steel_blue"], dy=-0.006)
    ax_a2.set_ylim(0.48, 1.0)
    ax_a2.set_yticks([0.50, 0.65, 0.80, 0.95])
    ax_a2.set_yticklabels(["50%", "65%", "80%", "95%"])
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels(STAGE1_XLABELS, fontsize=7.5)
    ax_a2.set_ylabel("k=4 覆盖", fontsize=9.1)
    subaxis_label(ax_a2, "固定 k=4 的裂纹像素覆盖率")

    epochs_v8 = np.arange(1, len(data.v8_history) + 1)
    epochs_v10 = np.arange(1, len(data.v10_history) + 1)
    progress_v8 = 100.0 * epochs_v8 / len(data.v8_history)
    progress_v10 = 100.0 * epochs_v10 / len(data.v10_history)
    ax_b1.plot(progress_v8, data.v8_history, color=C["slate"], lw=1.35, marker="o", ms=2.6, label="v8 单帧")
    ax_b1.plot(progress_v10, data.v10_history, color=C["deep_blue"], lw=1.85, label="v10_oof batch=4 + EMA")
    ax_b1.scatter(progress_v8[-1], data.v8_history[-1], s=28, color=C["slate"], edgecolor="white", linewidth=0.6, zorder=5)
    ax_b1.scatter(progress_v10[-1], data.v10_history[-1], s=34, color=C["deep_blue"], edgecolor="white", linewidth=0.6, zorder=5)
    line_end_label(ax_b1, progress_v8[-1], data.v8_history[-1], "v8 88.37%", C["slate"], dx=2.0, dy=-0.020)
    line_end_label(ax_b1, progress_v10[-1], data.v10_history[-1], "v10 89.92%", C["deep_blue"], dx=2.0, dy=0.022)
    ax_b1.set_ylim(0.62, 0.95)
    ax_b1.set_xlim(-2, 112)
    ax_b1.set_ylabel("Val 排序胜率", fontsize=9.5)
    ax_b1.set_yticks([0.65, 0.75, 0.85, 0.95])
    ax_b1.set_yticklabels(["65%", "75%", "85%", "95%"])
    ax_b1.tick_params(axis="x", labelbottom=False)
    ax_b1.legend(loc="lower right", frameon=False, fontsize=8.0, handlelength=2.1)
    subaxis_label(ax_b1, "训练进度归一化到 100%，消除 25 轮与 65 轮长度差异")
    panel_title(ax_b1, "(b) 多帧批训练与 EMA 将末段波动压低 60.4%", y=1.20)

    sd_v8 = rolling_std(data.v8_history, 5)
    sd_v10 = rolling_std(data.v10_history, 5)
    ax_b2.fill_between(progress_v8, 0, sd_v8, color=C["slate"], alpha=0.18, linewidth=0)
    ax_b2.plot(progress_v8, sd_v8, color=C["slate"], lw=1.2)
    ax_b2.fill_between(progress_v10, 0, sd_v10, color=C["deep_blue"], alpha=0.10, linewidth=0)
    ax_b2.plot(progress_v10, sd_v10, color=C["deep_blue"], lw=1.4)
    tail_v8 = float(np.std(data.v8_history[-10:], ddof=0))
    tail_v10 = float(np.std(data.v10_history[-10:], ddof=0))
    ax_b2.annotate(f"v8 末10轮\nσ={tail_v8:.4f}", xy=(100.0, tail_v8), xytext=(104.0, 0.036), fontsize=7.1, color=C["slate"], ha="left", va="center", annotation_clip=False, arrowprops={"arrowstyle": "-", "color": C["slate"], "lw": 0.6})
    ax_b2.annotate(f"v10 末10轮\nσ={tail_v10:.4f}", xy=(100.0, tail_v10), xytext=(116.0, 0.017), fontsize=7.1, color=C["deep_blue"], ha="left", va="center", annotation_clip=False, arrowprops={"arrowstyle": "-", "color": C["deep_blue"], "lw": 0.6})
    sigma_upper = float(max(sd_v10.max(), sd_v8.max()) * 1.18)
    ax_b2.set_ylim(0.0, sigma_upper)
    ax_b2.set_xlim(-2, 134)
    ax_b2.set_xlabel("训练进度（%）", fontsize=9.2)
    ax_b2.set_ylabel("5 轮滚动 σ", fontsize=9.0)
    ax_b2.set_yticks([0.00, 0.02, 0.04, 0.06, 0.08])
    ax_b2.set_xticks([0, 25, 50, 75, 100])
    subaxis_label(ax_b2, "σ 为排序胜率的 5 轮滚动标准差；终点标注末 10 轮 σ")

    figure_header(
        fig,
        "Stage 1 四代跃迁将 Test 胜率推至 96.15%，OOF 双头使末段 σ 降低 60.4%",
        "10 个版本与 grid/evidence_v1 基线同口径比较；Stage 1 指标来自 comparison.json，训练曲线来自 v8/v10_oof history.json",
    )
    figure_footer(
        fig,
        "数据来源：outputs/runs/stage1/cross_camera_ranker_v{1..10*}/comparison.json、cross_camera_ranker_v8/history.json、cross_camera_ranker_v10_oof/history.json。Val 25 帧 / Test 开发集 13 帧；成对排序样本为 387 / 234。末 10 轮对应 v8 后 40% / v10_oof 后 15% 训练进程。",
    )
    summary = {
        "v10_test_win": pct(data.test_win[-1]),
        "v10_val_win": pct(data.val_win[-1]),
        "v10_test_top4": pct(data.test_top4[-1]),
        "v10_val_top4": pct(data.val_top4[-1]),
        "tail10_sigma_v8": f"{tail_v8:.4f}",
        "tail10_sigma_v10": f"{tail_v10:.4f}",
        "tail10_sigma_reduction": pct(1.0 - tail_v10 / tail_v8, 1),
    }
    return fig, summary

def load_figure3_data() -> Figure3Data:
    calibration = load_json("outputs/runs/stage1/cross_camera_ranker_v10_oof/oof_calibration.json")
    require(calibration["num_folds"] == 5, "OOF 折数应为 5")
    require(calibration["train_frames"] == 90, "OOF 训练帧数应为 90")
    require(len(calibration["trials"]) == 150, "门控试验数应为 150")
    require(len(calibration["per_frame"]) == 90, "OOF 逐帧样本数应为 90")
    require(sum(item["positive"] for item in calibration["per_frame"]) == 82, "OOF 阳性帧数应为 82")
    require(sum(not item["positive"] for item in calibration["per_frame"]) == 8, "OOF 阴性帧数应为 8")
    require(close(calibration["platt"]["after"]["ece"], 0.013685701964272481), "Platt ECE 口径不符")
    require(close(calibration["platt"]["before"]["ece"], 0.10983214245225095), "Platt 前 ECE 口径不符")

    exact = {
        (float(item["prob_threshold"]), float(item["gap_threshold"]), item["gap_mode"]): item
        for item in calibration["trials"]
        if item["gap_threshold"] is not None
    }
    require((0.03, 5.0, "first") in exact, "缺少 p=0.03, gap=5.0 试验")
    require((0.30, 5.0, "first") in exact, "缺少 p=0.30, gap=5.0 试验")
    require(close(exact[(0.30, 5.0, "first")]["mean_cameras"], 1.5555555555555556), "p=0.30/gap=5 平均路数不符")

    background = []
    positive = []
    negative_max = []
    for frame in calibration["per_frame"]:
        probs = np.asarray(frame["calibrated_probs"], dtype=float)
        tiles = np.asarray(frame["tile_pixels"], dtype=float)
        background.extend(probs[tiles == 0].tolist())
        positive.extend(probs[tiles > 0].tolist())
        if not frame["positive"]:
            negative_max.append(float(probs.max()))
    background_array = np.asarray(background)
    positive_array = np.asarray(positive)
    negative_max_array = np.asarray(negative_max)
    require(len(background_array) == 884 and len(positive_array) == 196, "相机概率样本数不符")
    require(len(negative_max_array) == 8, "纯阴性帧最大值样本数不符")
    require(0.08 <= float(np.median(background_array)) <= 0.10, "背景概率中位数未落入 0.08–0.10")
    require(int(np.sum(negative_max_array >= 0.30)) == 6, "OOF 纯阴性帧 p>=0.30 计数不符")

    frame_profiles = {}
    for group in ("TB_Camera3_001565", "TB_Camera5_001185"):
        frame = next((item for item in calibration["per_frame"] if item["group"] == group), None)
        require(frame is not None, f"缺少断崖剖面帧 {group}")
        scores = np.asarray(frame["rank_scores"], dtype=float)
        probs = np.asarray(frame["calibrated_probs"], dtype=float)
        tiles = np.asarray(frame["tile_pixels"], dtype=float)
        order = np.argsort(scores)[::-1]
        frame_profiles[group] = {
            "scores": scores[order],
            "probs": probs[order],
            "tiles": tiles[order],
            "positive": bool(frame["positive"]),
        }

    require(close(float(np.diff(frame_profiles["TB_Camera3_001565"]["scores"])[2]), -8.55, 0.02), "多裂纹断崖口径不符")
    require(close(float(frame_profiles["TB_Camera5_001185"]["probs"][0]), 0.8439716398715973, 2e-6), "纯阴性最大概率口径不符")

    comparison = load_json("outputs/runs/stage1/cross_camera_ranker_v10_oof/comparison.json")["cross_camera"]
    val_negative_max = np.asarray(comparison["val"]["neg_frame_max"], dtype=float)
    require(len(val_negative_max) == 5, "Val 纯阴性帧最大值样本数应为 5")
    require(int(np.sum((val_negative_max >= 0.08) & (val_negative_max <= 0.1045))) == 4, "Val 背景基线内纯阴性帧数应为 4")
    require(close(comparison["val"]["cascade_summary"]["prob_03_gap"]["negative_triggered_frames"], 1), "Val p=0.30 纯阴性触发帧数不符")

    return Figure3Data(
        calibration=calibration,
        trials=calibration["trials"],
        per_frame=calibration["per_frame"],
        background_probs=background_array,
        positive_probs=positive_array,
        negative_frame_max=negative_max_array,
        val_negative_frame_max=val_negative_max,
        frame_profiles=frame_profiles,
    )


def render_fig03() -> tuple[plt.Figure, dict[str, str]]:
    data = load_figure3_data()
    fig = plt.figure(figsize=(13.5, 5.6))
    outer = fig.add_gridspec(
        1,
        3,
        left=0.055,
        right=0.985,
        bottom=0.15,
        top=0.735,
        width_ratios=[1.55, 1.20, 1.12],
        wspace=0.39,
    )
    left = outer[0].subgridspec(1, 2, width_ratios=[1.0, 1.30], wspace=0.43)
    ax_a_metric = fig.add_subplot(left[0])
    ax_a_prob = fig.add_subplot(left[1])
    ax_b = fig.add_subplot(outer[1])
    ax_c = fig.add_subplot(outer[2])
    for ax in (ax_a_metric, ax_a_prob, ax_b, ax_c):
        style_axis(ax)

    before = np.array([data.calibration["platt"]["before"]["ece"], data.calibration["platt"]["before"]["nll"]])
    after = np.array([data.calibration["platt"]["after"]["ece"], data.calibration["platt"]["after"]["nll"]])
    metric_x = np.arange(2)
    width = 0.32
    ax_a_metric.bar(metric_x - width / 2, before, width, color=C["light_slate"], edgecolor="white", linewidth=0.6, label="校准前")
    ax_a_metric.bar(metric_x + width / 2, after, width, color=C["deep_blue"], edgecolor="white", linewidth=0.6, label="校准后")
    for idx in range(2):
        ax_a_metric.text(metric_x[idx] - width / 2, before[idx] + 0.025, f"{before[idx]:.4f}", ha="center", va="bottom", fontsize=7.8, color=C["slate"])
        reduction = 1.0 - after[idx] / before[idx]
        combined_label = f"{after[idx]:.4f}\n（降幅 {100 * reduction:.0f}%）"
        label_y = 0.21 if idx == 0 else after[idx] + 0.018
        ax_a_metric.text(metric_x[idx] + width / 2, label_y, combined_label, ha="center", va="bottom", fontsize=7.2, color=C["deep_blue"], fontweight="bold", linespacing=1.25)
    ax_a_metric.plot([metric_x[0] + width / 2, metric_x[0] + width / 2], [after[0], 0.21], color=C["deep_blue"], lw=0.6, zorder=2)
    ax_a_metric.set_xticks(metric_x)
    ax_a_metric.set_xticklabels(["ECE", "NLL"], fontsize=8.8)
    ax_a_metric.set_ylim(0, 1.28)
    ax_a_metric.set_ylabel("误差值（越低越好）", fontsize=8.8)
    ax_a_metric.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.7, handlelength=1.5, columnspacing=1.0)
    subaxis_label(ax_a_metric, "90 帧 / 1,080 样本的全局校准")

    distributions = [data.background_probs, data.positive_probs, data.negative_frame_max]
    positions = [1.0, 2.0, 3.0]
    colors = [C["slate"], C["pine_green"], C["terracotta"]]
    violins = ax_a_prob.violinplot(distributions, positions=positions, widths=0.56, showextrema=False, showmedians=False, points=120)
    for body, color in zip(violins["bodies"], colors, strict=True):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.22)
        body.set_linewidth(0.8)
    rng = np.random.default_rng(17)
    for values, position, color in zip(distributions, positions, colors, strict=True):
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax_a_prob.scatter(position + jitter, values, s=8.0, color=color, alpha=0.48, linewidth=0, zorder=3)
        ax_a_prob.scatter(position, float(np.median(values)), s=28, marker="D", color="white", edgecolor=color, linewidth=1.1, zorder=4)
    ax_a_prob.axhspan(0.08, 0.10, color=C["light_slate"], alpha=0.38, zorder=0)
    ax_a_prob.axhline(0.03, color=C["slate"], lw=1.0, ls=(0, (2, 2)))
    ax_a_prob.axhline(0.30, color=C["deep_blue"], lw=1.2, ls=(0, (4, 2)))
    ax_a_prob.text(3.47, 0.041, "p=0.03", ha="right", va="bottom", fontsize=7.4, color=C["slate"], clip_on=True)
    ax_a_prob.text(3.47, 0.305, "p=0.30", ha="right", va="bottom", fontsize=7.4, color=C["deep_blue"], clip_on=True)
    ax_a_prob.annotate("背景基线 0.08–0.10\n均值 0.033 → 0.115", xy=(1.30, 0.09), xytext=(3.47, 0.62), fontsize=7.1, color=C["muted"], ha="right", va="top", arrowprops={"arrowstyle": "-", "color": C["slate"], "lw": 0.7})
    medians = [float(np.median(values)) for values in distributions]
    median_text = [f"中位 {medians[0]:.3f}", f"中位 {medians[1]:.3f}", f"中位 {medians[2]:.3f}"]
    for x_pos, median, text, color in zip(positions, medians, median_text, colors, strict=True):
        ax_a_prob.annotate(text, xy=(x_pos, median), xytext=(x_pos, 1.12), fontsize=7.1, color=color, ha="center", va="bottom", arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6})
    ax_a_prob.set_xlim(0.45, 3.52)
    ax_a_prob.set_ylim(0.0, 1.14)
    ax_a_prob.set_xticks(positions)
    ax_a_prob.set_xticklabels(["OOF 背景\n(n=884)", "OOF 阳性\n(n=196)", "OOF 纯阴性\n峰值 (n=8)"], fontsize=7.8)
    ax_a_prob.set_ylabel("Platt 校准后概率 p", fontsize=8.8)
    subaxis_label(ax_a_prob, "校准后概率分布与门控阈值")
    val_in_band = int(np.sum((data.val_negative_frame_max >= 0.08) & (data.val_negative_frame_max <= 0.1045)))
    ax_a_prob.text(0.47, 0.97, f"Val 独立纯阴性帧：{val_in_band}/5 落在 0.082–0.104", fontsize=6.8, color=C["deep_blue"], ha="left", va="bottom", bbox={"boxstyle": "round,pad=0.26", "fc": "white", "ec": C["grid"], "lw": 0.6})
    panel_title(ax_a_metric, "(a) Platt 校准压低 ECE，背景概率上移", y=1.20)

    trial_x = np.array([float(item["mean_cameras"]) for item in data.trials])
    trial_y = np.array([float(item["candidate_coverage"]) for item in data.trials])
    negative_skip = np.array(
        [1.0 - float(item["negative_triggered_frames"]) / float(item["negative_frames"]) for item in data.trials]
    )
    color_map = LinearSegmentedColormap.from_list("negative_skip", [C["brick_red"], C["amber"], C["light_slate"], C["pine_green"]])
    scatter = ax_b.scatter(
        trial_x,
        trial_y,
        c=negative_skip,
        cmap=color_map,
        vmin=0.0,
        vmax=1.0,
        s=23,
        alpha=0.60,
        edgecolor="white",
        linewidth=0.25,
        zorder=2,
    )
    frontier = empirical_pareto(data.trials)
    ax_b.plot(
        [item["mean_cameras"] for item in frontier],
        [item["candidate_coverage"] for item in frontier],
        color=C["slate"],
        lw=1.0,
        ls=(0, (2, 2)),
        zorder=3,
    )
    exact = {
        (float(item["prob_threshold"]), float(item["gap_threshold"]), item["gap_mode"]): item
        for item in data.trials
        if item["gap_threshold"] is not None
    }
    point_030 = exact[(0.30, 5.0, "first")]
    point_003 = exact[(0.03, 5.0, "first")]
    ax_b.scatter(
        point_003["mean_cameras"],
        point_003["candidate_coverage"],
        marker="*",
        s=220,
        color=C["deep_blue"],
        edgecolor="white",
        linewidth=0.7,
        zorder=6,
    )
    ax_b.scatter(
        point_030["mean_cameras"],
        point_030["candidate_coverage"],
        marker="*",
        s=220,
        color=C["terracotta"],
        edgecolor="white",
        linewidth=0.7,
        zorder=6,
    )
    ax_b.annotate(
        f"p=0.03 + gap=5\n{point_003['mean_cameras']:.2f} 路 / {pct(point_003['candidate_coverage'], 1)}",
        xy=(point_003["mean_cameras"], point_003["candidate_coverage"]),
        xytext=(3.35, 0.775),
        fontsize=7.5,
        color=C["deep_blue"],
        ha="left",
        arrowprops={"arrowstyle": "-", "color": C["deep_blue"], "lw": 0.8},
    )
    ax_b.annotate(
        f"p=0.30 + gap=5\n{point_030['mean_cameras']:.2f} 路 / {pct(point_030['candidate_coverage'], 1)}",
        xy=(point_030["mean_cameras"], point_030["candidate_coverage"]),
        xytext=(1.62, 0.895),
        fontsize=7.5,
        color=C["terracotta"],
        ha="left",
        arrowprops={"arrowstyle": "-", "color": C["terracotta"], "lw": 0.8},
    )
    ax_b.text(
        0.985,
        0.035,
        "Val 工程评测（5 折 OOF 66.5% 偏保守）\np=0.30+gap5：1.64 路 / 90.32% / 漏 1/20\np=0.03+gap5：3.04 路 / 91.28% / 漏 0/20",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color=C["muted"],
        bbox={"boxstyle": "round,pad=0.32", "fc": "white", "ec": C["grid"], "lw": 0.7},
    )
    ax_b.text(0.02, 0.96, "越靠左上越优", transform=ax_b.transAxes, fontsize=7.5, color=C["slate"], va="top")
    ax_b.set_xlim(1.25, 6.15)
    ax_b.set_ylim(0.62, 0.955)
    ax_b.set_xlabel("平均候选路数", fontsize=9.2)
    ax_b.set_ylabel("候选像素覆盖率", fontsize=9.2)
    ax_b.set_yticks([0.65, 0.75, 0.85, 0.95])
    ax_b.set_yticklabels(["65%", "75%", "85%", "95%"])
    divider = make_axes_locatable(ax_b)
    cax = divider.append_axes("right", size="3.2%", pad=0.06)
    colorbar = fig.colorbar(scatter, cax=cax)
    colorbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    colorbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    colorbar.ax.tick_params(labelsize=7.2, length=2)
    colorbar.outline.set_visible(False)
    colorbar.set_label("纯阴性帧跳过率", fontsize=7.5, color=C["muted"])
    subaxis_label(ax_b, "150 组 OOF 门控试验；虚线为经验帕累托前沿")
    panel_title(ax_b, "(b) 150 组门控试验形成覆盖–送检前沿", y=1.20)

    multi = data.frame_profiles["TB_Camera3_001565"]
    negative = data.frame_profiles["TB_Camera5_001185"]
    ranks = np.arange(1, 13)
    ax_c.plot(ranks, multi["scores"], color=C["deep_blue"], marker="o", ms=3.6, lw=1.6, label="多裂纹帧 001565")
    ax_c.plot(ranks, negative["scores"], color=C["brick_red"], marker="s", ms=3.2, lw=1.4, ls="--", label="纯阴性干扰帧 001185")
    ax_c.axhline(0.0, color=C["light_slate"], lw=0.8)
    ax_c.annotate(
        "8.55 分断崖",
        xy=(3.5, 0.95),
        xytext=(4.15, 2.0),
        fontsize=7.8,
        color=C["deep_blue"],
        arrowprops={"arrowstyle": "<->", "color": C["deep_blue"], "lw": 0.8},
    )
    ax_c.annotate(
        "干扰项 p=0.844",
        xy=(1.0, negative["scores"][0]),
        xytext=(1.35, 6.28),
        fontsize=7.5,
        color=C["brick_red"],
        arrowprops={"arrowstyle": "-", "color": C["brick_red"], "lw": 0.8},
    )
    ax_c.annotate(
        "第 4 阳性 p=0.092",
        xy=(4.0, multi["scores"][3]),
        xytext=(5.0, -1.85),
        fontsize=7.4,
        color=C["deep_blue"],
        arrowprops={"arrowstyle": "-", "color": C["deep_blue"], "lw": 0.8},
    )
    ax_c.set_xlim(0.6, 12.4)
    ax_c.set_ylim(-4.7, 6.8)
    ax_c.set_xticks([1, 3, 5, 7, 9, 11, 12])
    ax_c.set_xlabel("帧内排序名次", fontsize=9.1)
    ax_c.set_ylabel("排序 logit", fontsize=9.0)
    ax_c.legend(loc="upper right", frameon=False, fontsize=7.3, handlelength=2.0)
    subaxis_label(ax_c, "代表帧剖面；p 为 Platt 校准后概率")
    panel_title(ax_c, "(c) 断崖压缩候选，也会截断低分阳性", y=1.20)

    figure_header(
        fig,
        "Platt 校准将 ECE 压至 1.37%，p=0.30+gap=5 保留 90.32% 的 Val 覆盖",
        "v10_oof 5 折 OOF：90 训练帧 / 1,080 相机样本 / 150 组门控；Val/Test 工程级联统一挂接冻结 MobileNetV3LargeRefineUNet（55.84% / 47.63% Dice）",
    )
    figure_footer(
        fig,
        "数据来源：outputs/runs/stage1/cross_camera_ranker_v10_oof/oof_calibration.json、outputs/reports/cascade/camera_cascade_v10_oof.json。OOF 训练集为 82 阳性帧 + 8 纯阴性帧；工程门控在独立 Val 25 帧与 Test 开发集 13 帧上评测。",
    )
    summary = {
        "ece_before": f"{before[0]:.4f}",
        "ece_after": f"{after[0]:.4f}",
        "nll_before": f"{before[1]:.4f}",
        "nll_after": f"{after[1]:.4f}",
        "background_median": f"{np.median(data.background_probs):.4f}",
        "p003_gap5_oof_mean": f"{point_003['mean_cameras']:.2f}",
        "p003_gap5_oof_coverage": pct(point_003["candidate_coverage"]),
        "p030_gap5_oof_mean": f"{point_030['mean_cameras']:.2f}",
        "p030_gap5_oof_coverage": pct(point_030["candidate_coverage"]),
        "negative_skip_p030_gap5": f"{int(8 - point_030['negative_triggered_frames'])}/8",
    }
    return fig, summary

def load_figure6_data() -> Figure6Data:
    versions = ["v1", "v2", "v4_oof"]
    bench = {}
    for version in versions:
        bench[version] = load_json(f"outputs/reports/stage2/stage2_crack_hybrid_{version}_bench.json")
        require(bench[version]["arch"] == "crack_hybrid", f"{version} 二级架构标识不符")
        require(bench[version]["val_calibrated"]["negative"]["tiles"] == 257, f"{version} Val 阴性切块数不符")
        require(bench[version]["test_calibrated"]["negative"]["tiles"] == 132, f"{version} Test 阴性切块数不符")
        val_pos_tiles = sum(bench[version]["val_calibrated"][key]["tiles"] for key in ("pos_1_300", "pos_301_1000", "pos_gt_1000"))
        test_pos_tiles = sum(bench[version]["test_calibrated"][key]["tiles"] for key in ("pos_1_300", "pos_301_1000", "pos_gt_1000"))
        require(val_pos_tiles == 43 and test_pos_tiles == 24, f"{version} 阳性切块数不符")
    require(close(bench["v1"]["val_calibrated"]["negative"]["fp_on_160"], 18962), "v1 水渍 FP 口径不符")
    require(close(bench["v2"]["val_calibrated"]["negative"]["fp_on_160"], 2722), "v2 水渍 FP 口径不符")
    require(close(bench["v4_oof"]["val_calibrated"]["negative"]["fp_on_160"], 3629), "v4_oof 水渍 FP 口径不符")

    v3_metrics = load_json("outputs/runs/stage2/stage2_crack_hybrid_v3_oof/metrics.json")
    require(v3_metrics["model"] == "crack_hybrid", "v3 metrics 模型标识不符")
    require(close(v3_metrics["val_oof_calibrated"]["dice"], 0.5699495393266889), "v3 Val 独立 Dice 口径不符")
    require(close(v3_metrics["test_oof_calibrated"]["dice"], 0.478844169246646), "v3 Test 独立 Dice 口径不符")

    cascade = {}
    for version in ("v1", "v2", "v3_oof", "v4_oof"):
        payload = load_json(f"outputs/reports/cascade/camera_cascade_v10_crack_hybrid_{version}.json")
        require(payload["segmenter_arch"] == "crack_hybrid", f"{version} 级联二级架构不符")
        require("v10_oof" in payload["checkpoint"], f"{version} 级联一级未固定到 v10_oof")
        require(version in payload["segmenter_checkpoint"], f"{version} 级联二级检查点错配")
        require("REFINE" not in payload["segmenter_checkpoint"].upper(), f"{version} 级联混入 RefineUNet")
        require(close(payload["val"]["prob_03_gap"]["candidate_coverage"], 0.9031638385190791), f"{version} Val 覆盖率不符")
        cascade[version] = payload
    require(close(cascade["v3_oof"]["val"]["prob_03_gap"]["dice"], 0.5976981026046112), "v3 级联 Val Dice 口径不符")
    require(close(cascade["v4_oof"]["test"]["prob_03_gap"]["dice"], 0.47564123509230516), "v4 级联 Test Dice 口径不符")
    return Figure6Data(bench=bench, v3_metrics=v3_metrics, cascade=cascade)


def render_fig06() -> tuple[plt.Figure, dict[str, str]]:
    data = load_figure6_data()
    fig = plt.figure(figsize=(13.5, 5.85))
    outer = fig.add_gridspec(
        1,
        3,
        left=0.055,
        right=0.985,
        bottom=0.16,
        top=0.73,
        width_ratios=[1.00, 1.16, 1.42],
        wspace=0.30,
    )
    ax_a = fig.add_subplot(outer[0])
    b_grid = outer[1].subgridspec(1, 2, wspace=0.18)
    ax_b_val = fig.add_subplot(b_grid[0])
    ax_b_test = fig.add_subplot(b_grid[1], sharey=ax_b_val)
    c_grid = outer[2].subgridspec(1, 2, wspace=0.20)
    ax_c_val = fig.add_subplot(c_grid[0])
    ax_c_test = fig.add_subplot(c_grid[1], sharey=ax_c_val)
    for ax in (ax_a, ax_b_val, ax_b_test, ax_c_val, ax_c_test):
        style_axis(ax)
    style_axis(ax_a, grid_axis="x")

    version_labels = ["v1", "v2", "v4_oof"]
    versions = ["v1", "v2", "v4_oof"]
    y_positions = np.array([2.0, 1.0, 0.0])
    pure0 = np.array([data.bench[v]["val_calibrated"]["negative"]["fp_on_0"] for v in versions], dtype=float)
    water = np.array([data.bench[v]["val_calibrated"]["negative"]["fp_on_160"] for v in versions], dtype=float)
    precip = np.array([data.bench[v]["val_calibrated"]["negative"]["fp_on_200"] for v in versions], dtype=float)
    totals = pure0 + water + precip
    ax_a.barh(y_positions, pure0, height=0.52, color=C["slate"], edgecolor="white", linewidth=0.7, label="纯 0 背景", zorder=3)
    ax_a.barh(y_positions, water, left=pure0, height=0.52, color=C["brick_red"], edgecolor="white", linewidth=0.7, label="160 水渍", zorder=3)
    ax_a.barh(y_positions, precip, left=pure0 + water, height=0.52, color=C["indigo"], edgecolor="white", linewidth=0.7, label="200 析出物", zorder=3)
    for y, p0, p160, p200, total in zip(y_positions, pure0, water, precip, totals, strict=True):
        segments, merged = stacked_segments(34000.0, [("pure0", p0), ("water", p160), ("precip", p200)])
        ax_a.text(p0 / 2, y, f"{int(p0):,}", ha="center", va="center", fontsize=7.5, color="white")
        visible_water = segments[1][2]
        if visible_water:
            ax_a.text(p0 + p160 / 2, y, f"{int(p160):,}", ha="center", va="center", fontsize=7.5, color="white")
        if (y == 1.0 and not visible_water) or y == 0.0:
            ax_a.text(total + 420, y, f"总计 {int(total):,}（水渍 {int(p160):,}）", ha="left", va="center", fontsize=7.6, color=C["ink"])
        else:
            ax_a.text(total + 420, y, f"总计 {int(total):,}", ha="left", va="center", fontsize=7.6, color=C["ink"])
    ax_a.text(
        0.03,
        0.96,
        "160 水渍 FP：v1 18,962 → v2 2,722 (7.0×) / v4 3,629 (5.2×)",
        transform=ax_a.transAxes,
        ha="left",
        va="center",
        fontsize=7.9,
        color=C["brick_red"],
        bbox={"boxstyle": "round,pad=0.30", "fc": "white", "ec": C["grid"], "lw": 0.7},
    )
    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels(version_labels, fontsize=8.8)
    ax_a.set_ylim(2.78, -0.50)
    ax_a.set_xlim(0, 34000)
    ax_a.set_xlabel("Val 阴性块 FP 像素数", fontsize=9.1)
    legend_handles = [
        Patch(facecolor=C["slate"], edgecolor="white", label="纯 0 背景"),
        Patch(facecolor=C["brick_red"], edgecolor="white", label="160 水渍"),
    ]
    ax_a.legend(handles=legend_handles, loc="lower right", bbox_to_anchor=(0.99, 0.02), frameon=False, fontsize=7.4, ncol=2, handlelength=1.5, columnspacing=0.9)
    subaxis_label(ax_a, "257 个 Val 阴性切块，FP 像素按语义标签归属")
    panel_title(ax_a, "(a) 语义监督把水渍误报从 1.9 万压到 2.7 千像素", y=1.17)

    bucket_keys = ["pos_1_300", "pos_301_1000", "pos_gt_1000"]
    bucket_labels = ["1–300", "301–1000", ">1000 px"]
    bucket_x = np.arange(3)
    version_colors = {"v1": C["slate"], "v2": C["indigo"], "v4_oof": C["pine_green"]}
    version_markers = {"v1": "o", "v2": "s", "v4_oof": "D"}
    for ax, split, title, facet_color in (
        (ax_b_val, "val_calibrated", "Val · 43 阳性块", C["steel_blue"]),
        (ax_b_test, "test_calibrated", "Test 开发集 · 24 阳性块", C["terracotta"]),
    ):
        ax.axvspan(-0.22, 0.22, color=C["brick_red"], alpha=0.055, zorder=0)
        ax.axhline(0.50, color=C["slate"], lw=0.9, ls=(0, (3, 3)), zorder=1)
        ax.text(-0.05, 0.515, "0.50 参考", ha="left", va="bottom", fontsize=7.2, color=C["slate"])
        for version in versions:
            y = np.array([data.bench[version][split][key]["dice"] for key in bucket_keys], dtype=float)
            ax.plot(
                bucket_x,
                y,
                color=version_colors[version],
                marker=version_markers[version],
                ms=4.2 if version == "v4_oof" else 3.4,
                lw=2.0 if version == "v4_oof" else 1.15,
                label=version,
                zorder=4 if version == "v4_oof" else 2,
            )
        ax.set_xticks(bucket_x)
        ax.set_xticklabels(bucket_labels, fontsize=7.4)
        ax.set_ylim(0.0, 0.82)
        ax.set_title(title, fontsize=8.3, color=facet_color, pad=5, loc="left")
        ax.text(0.02, 0.04, "极细区", transform=ax.transAxes, fontsize=7.1, color=C["brick_red"])
    ax_b_val.set_ylabel("分组 Dice", fontsize=9.0)
    ax_b_val.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b_val.set_yticklabels(["0", "20%", "40%", "60%", "80%"])
    ax_b_val.legend(loc="upper left", frameon=False, fontsize=7.0, ncol=1, handlelength=1.8)
    ax_b_test.tick_params(axis="y", labelleft=False)
    v4_val_tiny = data.bench["v4_oof"]["val_calibrated"]["pos_1_300"]["dice"]
    v4_test_tiny = data.bench["v4_oof"]["test_calibrated"]["pos_1_300"]["dice"]
    ax_b_val.annotate(f"{pct(v4_val_tiny, 1)}", xy=(0, v4_val_tiny), xytext=(-0.06, 0.34), fontsize=7.0, color=C["pine_green"], arrowprops={"arrowstyle": "-", "lw": 0.6, "color": C["pine_green"]})
    ax_b_test.annotate(f"{pct(v4_test_tiny, 1)}", xy=(0, v4_test_tiny), xytext=(-0.06, 0.31), fontsize=7.0, color=C["pine_green"], arrowprops={"arrowstyle": "-", "lw": 0.6, "color": C["pine_green"]})
    panel_title(ax_b_val, "(b) 极细裂缝在 Val/Test 均低于 25% Dice", y=1.17)

    slope_data = {
        "v1": (
            data.bench["v1"]["val_calibrated"]["all"]["dice"],
            data.bench["v1"]["test_calibrated"]["all"]["dice"],
            data.cascade["v1"]["val"]["prob_03_gap"]["dice"],
            data.cascade["v1"]["test"]["prob_03_gap"]["dice"],
        ),
        "v2": (
            data.bench["v2"]["val_calibrated"]["all"]["dice"],
            data.bench["v2"]["test_calibrated"]["all"]["dice"],
            data.cascade["v2"]["val"]["prob_03_gap"]["dice"],
            data.cascade["v2"]["test"]["prob_03_gap"]["dice"],
        ),
        "v3_oof": (
            data.v3_metrics["val_oof_calibrated"]["dice"],
            data.v3_metrics["test_oof_calibrated"]["dice"],
            data.cascade["v3_oof"]["val"]["prob_03_gap"]["dice"],
            data.cascade["v3_oof"]["test"]["prob_03_gap"]["dice"],
        ),
        "v4_oof": (
            data.bench["v4_oof"]["val_calibrated"]["all"]["dice"],
            data.bench["v4_oof"]["test_calibrated"]["all"]["dice"],
            data.cascade["v4_oof"]["val"]["prob_03_gap"]["dice"],
            data.cascade["v4_oof"]["test"]["prob_03_gap"]["dice"],
        ),
    }
    slope_colors = {"v1": C["slate"], "v2": C["indigo"], "v3_oof": C["deep_blue"], "v4_oof": C["pine_green"]}
    for ax, start_index, end_index, title, facet_color in (
        (ax_c_val, 0, 2, "Val · 独立与级联", C["steel_blue"]),
        (ax_c_test, 1, 3, "Test 开发集 · 独立与级联", C["terracotta"]),
    ):
        ax.axhline(0.50, color=C["slate"], lw=0.8, ls=(0, (3, 3)))
        for version, values in slope_data.items():
            start = values[start_index]
            end = values[end_index]
            ax.plot([0, 1], [start, end], color=slope_colors[version], marker="o", ms=3.8, lw=1.5)
            ax.scatter(0, start, s=24, color="white", edgecolor=slope_colors[version], linewidth=1.0, zorder=4)
        ax.set_xlim(-0.15, 1.82)
        ax.set_ylim(0.44, 0.70)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["独立\nstage2", "挂接\nv10_oof"], fontsize=7.4)
        ax.set_title(title, fontsize=8.3, color=facet_color, pad=5, loc="left")
        ax.text(0.985, 0.05, "实心端：级联", transform=ax.transAxes, ha="right", fontsize=6.9, color=C["slate"])
    ax_c_val.set_ylabel("Dice", fontsize=9.0)
    ax_c_val.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65])
    ax_c_val.set_yticklabels(["45%", "50%", "55%", "60%", "65%"])
    ax_c_test.tick_params(axis="y", labelleft=False)
    handles = [Line2D([0], [0], color=slope_colors[v], marker="o", ms=3.6, lw=1.4, label=v) for v in ("v1", "v2", "v3_oof", "v4_oof")]
    ax_c_val.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.92), borderaxespad=0.0, frameon=False, fontsize=6.1, ncol=2, handlelength=1.3, columnspacing=0.7)
    delta_v4_val = slope_data["v4_oof"][2] - slope_data["v4_oof"][0]
    delta_v4_test = slope_data["v4_oof"][3] - slope_data["v4_oof"][1]
    require(delta_v4_test > 0, "Fig 6 Test v4_oof 端点应高于独立起点")
    require(close(slope_data["v4_oof"][3], 0.47564123509230516), "Fig 6 Test v4_oof 级联 Dice 口径不符")
    for ax, start_index, end_index in ((ax_c_val, 0, 2), (ax_c_test, 1, 3)):
        endpoint_values = [slope_data[version][end_index] for version in ("v1", "v2", "v3_oof", "v4_oof")]
        label_y = spread_endpoint_labels(endpoint_values, 0.013, 0.445, 0.685)
        for version, y_pos, color in zip(("v1", "v2", "v3_oof", "v4_oof"), label_y, (C["slate"], C["indigo"], C["deep_blue"], C["pine_green"]), strict=True):
            suffix = ""
            if version == "v4_oof":
                delta = slope_data[version][end_index] - slope_data[version][start_index]
                suffix = f" ({signed_pt(delta)})"
            ax.annotate(f"{version} {pct(slope_data[version][end_index])}{suffix}", xy=(1.0, slope_data[version][end_index]), xytext=(1.13, y_pos), fontsize=5.9, color=color, ha="left", va="center", arrowprops={"arrowstyle": "-", "color": color, "lw": 0.55}, annotation_clip=False)
    panel_title(ax_c_val, "(c) 级联统一抬升 Dice，v3/v4 在 Test 仍滞留 48% 附近", y=1.17)

    figure_header(
        fig,
        "语义监督将水渍误报降 5.2–7.0 倍，极细裂缝与 Val–Test 泛化落差是核心瓶颈",
        "CrackHybridUNet v1/v2/v4_oof 分层评测 + v3_oof 独立 metrics；全图仅比较 CrackHybridUNet 系列，独立与级联口径严格对应",
    )
    figure_footer(
        fig,
        "数据来源：outputs/reports/stage2/stage2_crack_hybrid_v{1,2,4_oof}_bench.json、outputs/runs/stage2/stage2_crack_hybrid_v3_oof/metrics.json、outputs/reports/cascade/camera_cascade_v10_crack_hybrid_v{1,2,3_oof,4_oof}.json。Val 阳性 43 块 / 阴性 257 块；Test 阳性 24 块 / 阴性 132 块。200 析出物 FP 仅 9 / 4 / 0 px。",
    )
    summary = {
        "water_fp_v1": f"{int(water[0]):,}",
        "water_fp_v2": f"{int(water[1]):,}",
        "water_reduction_v2": pct(1.0 - water[1] / water[0], 1),
        "water_factor_v2": f"{water[0] / water[1]:.2f}x",
        "water_fp_v4": f"{int(water[2]):,}",
        "water_factor_v4": f"{water[0] / water[2]:.2f}x",
        "v4_val_tiny_dice": pct(v4_val_tiny),
        "v4_test_tiny_dice": pct(v4_test_tiny),
        "v3_independent_val_dice": pct(data.v3_metrics["val_oof_calibrated"]["dice"]),
        "v3_independent_test_dice": pct(data.v3_metrics["test_oof_calibrated"]["dice"]),
        "v3_cascade_val_dice": pct(data.cascade["v3_oof"]["val"]["prob_03_gap"]["dice"]),
        "v3_cascade_test_dice": pct(data.cascade["v3_oof"]["test"]["prob_03_gap"]["dice"]),
        "v4_cascade_val_dice": pct(slope_data["v4_oof"][2]),
        "v4_cascade_test_dice": pct(slope_data["v4_oof"][3]),
    }
    return fig, summary


FIG_REGISTRY = {
    "fig02": FigureSpec("fig02", "fig02_stage1_evolution_and_stability.svg", render_fig02),
    "fig03": FigureSpec("fig03", "fig03_oof_calibration_and_gating_mechanism.svg", render_fig03),
    "fig06": FigureSpec("fig06", "fig06_stage2_error_decomposition.svg", render_fig06),
}


def load_composed_registry() -> dict[str, FigureSpec]:
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.tools.report_figures_part1 import FIG_SPECS_PART1
    from scripts.tools.report_figures_part2 import FIG_SPECS_PART2

    registry = {**FIG_SPECS_PART1, **FIG_SPECS_PART2, **FIG_REGISTRY}
    require(len(registry) == 9, "统一注册表必须包含 9 张图")
    require(set(registry) == {f"fig{index:02d}" for index in range(1, 10)}, "统一注册表图表键不完整")
    return registry


def save_figure(spec: FigureSpec, fig: plt.Figure) -> tuple[Path, Path]:
    svg_path = CHART_DIR / spec.filename
    png_path = PREVIEW_DIR / spec.filename.replace(".svg", ".png")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.06, metadata={"Date": None})
    fig.savefig(png_path, format="png", dpi=DPI, bbox_inches="tight", pad_inches=0.06, metadata={"Software": "matplotlib"})
    plt.close(fig)
    return svg_path, png_path


def validate_output(svg_path: Path, png_path: Path) -> tuple[int, int, float]:
    ET.parse(svg_path)
    require(svg_path.stat().st_size > 20_000, f"SVG 文件过小: {svg_path}")
    with Image.open(png_path) as image:
        image.verify()
    with Image.open(png_path) as image:
        width, height = image.size
        dpi = image.info.get("dpi", (0.0, 0.0))
    require(width > 2500 and height > 900, f"PNG 尺寸异常: {width}x{height}")
    require(abs(float(dpi[0]) - DPI) < 0.5 and abs(float(dpi[1]) - DPI) < 0.5, f"PNG DPI 异常: {dpi}")
    return width, height, float(dpi[0])


def copy_case_images() -> list[Path]:
    sources = [
        ROOT / "outputs/reports/stage1/cross_camera_v10_compare/test_TB_Camera4_000628.jpg",
        ROOT / "outputs/reports/stage1/cross_camera_v10_compare/val_TB_Camera3_000275.jpg",
        ROOT / "outputs/reports/stage1/cross_camera_v11_compare/val_TB_Camera4_000662.jpg",
    ]
    destinations = []
    for source in sources:
        require(source.is_file(), f"缺少实景案例图: {source}")
        destination = CASE_IMAGE_DIR / source.name
        if not destination.is_file() or not filecmp.cmp(source, destination, shallow=False):
            shutil.copy2(source, destination)
        require(destination.is_file() and filecmp.cmp(source, destination, shallow=False), f"案例图复制校验失败: {destination}")
        destinations.append(destination)
    return destinations


def parse_args(registry: dict[str, FigureSpec]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 HTML 深度报告科研插图")
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=sorted(registry),
        help="选择需要生成的图；省略时生成全部注册图",
    )
    return parser.parse_args()


def main() -> int:

    setup_theme()
    registry = load_composed_registry()
    args = parse_args(registry)
    keys = args.figures or list(registry)
    copied = copy_case_images()
    for path in copied:
        print(f"[copy] {path.relative_to(ROOT)}")
    for key in keys:
        spec = registry[key]
        fig, summary = spec.renderer()
        svg_path, png_path = save_figure(spec, fig)
        width, height, dpi = validate_output(svg_path, png_path)
        print(
            f"[ok] {key} svg={svg_path.relative_to(ROOT)} ({svg_path.stat().st_size:,} B) "
            f"png={png_path.relative_to(ROOT)} ({width}x{height}, {dpi:.0f} DPI)"
        )
        for name, value in summary.items():
            print(f"[metric] {key}.{name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
