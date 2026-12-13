# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TORCH_TMP = ROOT / "tmp"
TORCHINDUCTOR_CACHE = TORCH_TMP / "torchinductor_cache"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
from PIL import Image

from scripts.tools.build_report_figures import (
    C,
    FigureSpec,
    close,
    figure_footer,
    figure_header,
    load_json,
    panel_title,
    pct,
    require,
    save_figure as export_figure,
    setup_theme,
    spread_endpoint_labels,
    style_axis,
    subaxis_label,
    validate_output,
)
from src.cascade.camera_cascade import select_cameras
from src.core.tile_geometry import ORDER


GEOMETRY = "outputs/reports/data_audit/camera_label_audit/geometry.json"
MANIFEST = "data/processed/TACK_Tunnel_B/full_frames/manifest.json"
COMPARE_RESULTS = "outputs/reports/stage1/cross_camera_v11_compare/results.json"
RANKER = "outputs/runs/stage1/cross_camera_ranker_{model}/comparison.json"
CASCADE = "outputs/reports/cascade/camera_cascade_{model}.json"
MODEL_ROWS = (
    ("v10_oof", "v10_oof", "v10_oof_prob03_gap"),
    ("v11_large_p9_oof", "v11_large_p9", "v11_large_p9"),
    ("v11_small_p9_oof", "v11_small_p9", "v11_small_p9"),
    ("v11_shufflenet_x1_0_oof", "v11_shufflenet", "v11_shufflenet"),
)
MODEL_COLORS = (C["deep_blue"], C["steel_blue"], C["pine_green"], C["terracotta"])


@dataclass(frozen=True)
class Figure1Data:
    crack_pixels: np.ndarray
    camera_counts: np.ndarray
    total_pixels: dict[str, int]
    frequency: np.ndarray
    splits: dict[str, int]


@dataclass(frozen=True)
class Figure4Data:
    labels: tuple[str, ...]
    params: np.ndarray
    mean_ms: np.ndarray
    p95_ms: np.ndarray
    val_coverage: np.ndarray
    test_coverage: np.ndarray
    scores: dict[str, np.ndarray]
    truth: np.ndarray
    selected: dict[str, list[str]]
    metrics: dict[str, dict[str, int]]


@dataclass(frozen=True)
class Figure5Data:
    sweep: list[dict[str, Any]]
    classifiers: list[dict[str, float]]
    grid: list[dict[str, float]]
    routes: dict[str, dict[str, float]]
    cascade: dict[str, dict[str, float]]


def _manifest() -> dict:
    data = load_json(MANIFEST)
    require(len(data["records"]) == 128, "完整画面数不符")
    return data


def _load_figure1() -> Figure1Data:
    geometry = load_json(GEOMETRY)
    manifest = _manifest()
    samples = geometry["samples"]
    records = manifest["records"]
    require(len(samples) == 1536, "切块样本数不符")
    require(all(len(record["tile_order"]) == 12 for record in records), "每帧切块数不符")
    counts = np.array([len(record["positive_tiles"]) for record in records], dtype=int)
    expected = np.array([13, 39, 33, 21, 17, 3, 2], dtype=int)
    require(np.array_equal(np.bincount(counts, minlength=7), expected), "每帧阳性相机数分布不符")
    count_distribution = np.bincount(counts, minlength=7)
    require(int(count_distribution[1]) == 39, "仅 1 路阳性帧数不符")
    crack = np.array([sample["crack"] for sample in samples if sample["crack"] > 0], dtype=float)
    require(len(crack) == 263, "阳性切块数不符")
    require(int(np.sum(crack <= 300)) == 49, "极细切块数不符")
    require(close(float(np.median(crack)), 731.0), "裂缝像素中位数不符")
    total = {
        "裂缝": int(sum(sample["crack"] for sample in samples)),
        "水渍": int(sum(sample["water"] for sample in samples)),
        "析出物": int(sum(sample["leaching"] for sample in samples)),
    }
    require(total == {"裂缝": 381941, "水渍": 1279446, "析出物": 1035448}, "语义像素总量不符")
    cameras = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "L", "M", "N")
    frequency = np.array(
        [sum(sample["crack"] > 0 for sample in samples if sample["camera"] == camera) for camera in cameras],
        dtype=int,
    )
    require(frequency.tolist() == [14, 18, 19, 13, 17, 25, 29, 24, 21, 28, 34, 21], "相机阳性频次不符")
    splits = {split: sum(record["split"] == split for record in records) for split in ("train", "val", "test")}
    require(splits == {"train": 90, "val": 25, "test": 13}, "数据集划分不符")
    return Figure1Data(crack, counts, total, frequency, splits)

def _load_torch_modules():
    TORCH_TMP.mkdir(parents=True, exist_ok=True)
    TORCHINDUCTOR_CACHE.mkdir(parents=True, exist_ok=True)
    for name in ("TMP", "TEMP", "TMPDIR"):
        os.environ[name] = str(TORCH_TMP)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(TORCHINDUCTOR_CACHE))
    import torch
    from torch import nn

    return torch, nn


def _build_model(checkpoint: str):
    torch, nn = _load_torch_modules()
    from src.stage1.camera_ranker import CrossCameraEvidenceRanker

    state = torch.load(ROOT / checkpoint, map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and "model" in state and "architecture" in state, f"checkpoint 结构不符: {checkpoint}")
    architecture = dict(state["architecture"])
    backbone = architecture["backbone"]
    if backbone in ("large_p9", "large_p11"):
        architecture["backbone"] = "large"
    elif backbone == "small_p9":
        architecture["backbone"] = "small"
    elif backbone == "shufflenet_x1_0":
        architecture["backbone"] = "large"
    model = CrossCameraEvidenceRanker(pretrained=False, **architecture).eval()
    if backbone == "large_p9":
        model.encoder.features = model.encoder.features[:9]
        model.encoder.tap_indices = (3, 6, 8)
        model.encoder.lateral = nn.ModuleList([nn.Conv2d(channels, 24, 1) for channels in (24, 40, 80)])
    elif backbone == "small_p9":
        from torchvision.models import mobilenet_v3_small

        model.encoder.features = mobilenet_v3_small(weights=None).features[:9]
        model.encoder.tap_indices = (1, 3, 8)
        model.encoder.lateral = nn.ModuleList([nn.Conv2d(channels, 24, 1) for channels in (16, 24, 48)])
    elif backbone == "shufflenet_x1_0":
        from torchvision.models import shufflenet_v2_x1_0

        net = shufflenet_v2_x1_0(weights=None)
        model.encoder.features = nn.ModuleList([net.conv1, net.maxpool, net.stage2, net.stage3])
        model.encoder.tap_indices = (1, 2, 3)
        model.encoder.lateral = nn.ModuleList([nn.Conv2d(channels, 24, 1) for channels in (24, 116, 232)])
    require(backbone in {"large", "large_p9", "small_p9", "shufflenet_x1_0"}, f"未支持主干: {backbone}")
    model.load_state_dict(state["model"])
    return model.eval()


def _frame_selection(record: dict, checkpoint: str) -> tuple[np.ndarray, list[str]]:
    torch, _ = _load_torch_modules()
    source = ROOT / "data/TACK_Tunnel_Data/3_img"
    images = []
    for camera in ORDER:
        with Image.open(source / f"{record['tiles'][camera]['key']}.png") as image:
            images.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
    frames = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255).unsqueeze(0)
    model = _build_model(checkpoint)
    with torch.inference_mode():
        scores, probs = model.rank_and_prob(frames)
    score = scores[0].cpu().numpy().astype(float)
    probability = probs[0].cpu().numpy().astype(float)
    selected = select_cameras(
        torch.from_numpy(score),
        probs=torch.from_numpy(probability),
        prob_threshold=0.30,
        gap_threshold=5.0,
        gap_mode="first",
        max_cameras=6,
    )
    return score, [ORDER[index] for index in selected]


def _load_figure4() -> Figure4Data:
    compare = load_json(COMPARE_RESULTS)
    frame = next((item for item in compare["frames"] if item["group"] == "TB_Camera4_000662"), None)
    require(frame is not None, "缺少目标帧比较结果")
    require(frame["split"] == "val" and frame["truth_cameras"] == ["A", "B", "C", "D"], "目标帧真值不符")
    manifest = _manifest()
    record = next((item for item in manifest["records"] if item["split"] == "val" and item["group"] == "TB_Camera4_000662"), None)
    require(record is not None, "缺少目标画面")
    truth = np.array([record["tiles"][camera]["crack_pixels"] for camera in ORDER], dtype=int)
    require(truth.tolist() == [1992, 9579, 7055, 4369, 0, 0, 0, 0, 0, 0, 0, 0], "目标帧像素不符")
    labels = tuple(label for _, label, _ in MODEL_ROWS)
    params = []
    mean_ms = []
    p95_ms = []
    val_coverage = []
    test_coverage = []
    for run_name, _ in ((row[0], row[1]) for row in MODEL_ROWS):
        ranker = load_json(RANKER.format(model=run_name))["cross_camera"]
        cascade = load_json(CASCADE.format(model=run_name))
        params.append(int(ranker["params"]))
        mean_ms.append(float(ranker["stage1_latency"]["mean_ms"]))
        p95_ms.append(float(ranker["stage1_latency"]["p95_ms"]))
        val_coverage.append(float(cascade["val"]["prob_03_gap"]["candidate_coverage"]))
        test_coverage.append(float(cascade["test"]["prob_03_gap"]["candidate_coverage"]))
    require(params == [1062122, 396826, 458042, 549406], "模型参数量不符")
    require(close(val_coverage[0], 0.9031638385190791), "v10 Val 覆盖不符")
    require(close(test_coverage[0], 0.9424965917432796), "v10 Test 覆盖不符")
    scores = {}
    selected = {}
    metrics = {}
    for run_name, label, compare_label in MODEL_ROWS:
        checkpoint = f"outputs/runs/stage1/cross_camera_ranker_{run_name}/last_ema.pt"
        score, chosen = _frame_selection(record, checkpoint)
        require(set(chosen) == set(frame["models"][compare_label]["selected_cameras"]), f"目标帧选路不符: {label}")
        scores[label] = score
        selected[label] = chosen
        metrics[label] = frame["models"][compare_label]
    require(close(float(scores["v11_large_p9"][ORDER.index("L")]), 4.90, 0.02), "large_p9 L 分数不符")
    require(close(float(scores["v11_shufflenet"][ORDER.index("L")]), 3.23, 0.05), "shufflenet L 分数不符")
    return Figure4Data(
        labels,
        np.array(params, dtype=float),
        np.array(mean_ms, dtype=float),
        np.array(p95_ms, dtype=float),
        np.array(val_coverage, dtype=float),
        np.array(test_coverage, dtype=float),
        scores,
        truth,
        selected,
        metrics,
    )

def _coverage(records: list[dict], frames: list[dict], key: str) -> float:
    covered = 0
    total = 0
    for frame in frames:
        record = next((item for item in records if item["group"] == frame["group"]), None)
        require(record is not None, f"缺少画面: {frame['group']}")
        covered += sum(record["tiles"][camera]["crack_pixels"] for camera in frame[key])
        total += record["crack_pixels"]
    return covered / total


def _load_figure5() -> Figure5Data:
    sweep = load_json(CASCADE.format(model="threshold_b"))["sweep"]
    require(len(sweep) == 301, "阈值扫描点数不符")
    require(close(sweep[0]["mean_cameras"] / 12.0, 1.0), "扫描全路端点不符")
    require(close(sweep[-1]["candidate_coverage"], 0.0), "扫描零覆盖端点不符")
    test_records = [record for record in _manifest()["records"] if record["split"] == "test"]
    require(len(test_records) == 13, "测试开发集画面数不符")
    classifiers = []
    for threshold in (90, 95, 100):
        report = load_json(f"outputs/reports/legacy/tile_gate_adapted_cascade_test_recall{threshold}.json")
        require(report["target_validation_recall"] == threshold / 100.0, "分类器档位不符")
        classifiers.append(
            {
                "threshold": float(threshold),
                "selected": float(report["test_gate"]["selected_rate"]),
                "coverage": _coverage(test_records, report["frames"], "selected_tiles"),
                "dice": float(report["test_cascade"]["dice"]),
            }
        )
    require(close(classifiers[0]["coverage"], 0.9640297829202643), "分类器 90% 覆盖不符")
    require(close(classifiers[1]["coverage"], 0.9664068235047366), "分类器 95% 覆盖不符")
    require(close(classifiers[2]["coverage"], 1.0), "分类器 100% 覆盖不符")
    grid = []
    for topk in (1, 2, 3, 4, 6, 8, 12):
        report = load_json(f"outputs/reports/legacy/dynamic_roi_grid_v1_test_top{topk}.json")
        require(report["topk"] == topk, "grid top-k 字段不符")
        grid.append(
            {
                "k": float(topk),
                "selected": float(report["mean_selected_tiles"]) / 12.0,
                "coverage": _coverage(test_records, report["frames"], "selected"),
                "dice": float(report["dice"]),
            }
        )
    require(close(grid[3]["coverage"], 0.8754151081903031), "grid top-4 覆盖不符")
    require(close(grid[4]["coverage"], 0.9678749956304401), "grid top-6 覆盖不符")
    v8 = load_json(RANKER.format(model="v8"))["cross_camera"]
    v10 = load_json(CASCADE.format(model="v10_oof"))
    routes = {
        "full": {"selected": 1.0, "coverage": float(v10["val"]["full"]["candidate_coverage"])},
        "v8": {
            "selected": float(v8["calibration"]["mean_cameras"]) / 12.0,
            "coverage": float(v8["calibration"]["candidate_coverage"]),
        },
        "prob_gap": {
            "selected": float(v10["val"]["prob_gap"]["mean_cameras"]) / 12.0,
            "coverage": float(v10["val"]["prob_gap"]["candidate_coverage"]),
        },
        "prob_03_gap": {
            "selected": float(v10["val"]["prob_03_gap"]["mean_cameras"]) / 12.0,
            "coverage": float(v10["val"]["prob_03_gap"]["candidate_coverage"]),
        },
    }
    require(close(routes["v8"]["coverage"], 0.9511898466419884), "v8 覆盖不符")
    require(close(routes["prob_03_gap"]["coverage"], 0.9031638385190791), "v10 覆盖不符")
    cascade = {}
    for run_name, label, _ in MODEL_ROWS:
        report = load_json(CASCADE.format(model=run_name))
        cascade[label] = {
            "val_dice": float(report["val"]["prob_03_gap"]["dice"]),
            "test_dice": float(report["test"]["prob_03_gap"]["dice"]),
            "val_recall": float(report["val"]["prob_03_gap"]["recall"]),
            "test_recall": float(report["test"]["prob_03_gap"]["recall"]),
        }
    require(close(cascade["v10_oof"]["val_dice"], 0.5584334924948947), "Val Dice 不符")
    require(close(cascade["v10_oof"]["test_dice"], 0.47633405792020195), "Test Dice 不符")
    return Figure5Data(sweep, classifiers, grid, routes, cascade)

def _render_figure1(data: Figure1Data) -> tuple[plt.Figure, dict[str, str]]:
    setup_theme()
    fig = plt.figure(figsize=(13.8, 8.2))
    outer = fig.add_gridspec(
        2,
        2,
        left=0.065,
        right=0.975,
        bottom=0.105,
        top=0.735,
        width_ratios=(1.08, 1.0),
        height_ratios=(1.0, 1.0),
        wspace=0.25,
        hspace=0.36,
    )
    left = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    approach_grid = outer[1, 0].subgridspec(2, 1, height_ratios=(3.1, 1.0), hspace=0.52)
    ax_c = fig.add_subplot(approach_grid[0, 0])
    ax_heat = fig.add_subplot(outer[1, 1])
    bins = np.linspace(np.log10(data.crack_pixels.min()), np.log10(data.crack_pixels.max()), 16)
    counts, _, _ = left.hist(np.log10(data.crack_pixels), bins=bins, color=C["steel_blue"], alpha=0.9, edgecolor="white", linewidth=0.6)
    tiny_end = np.log10(300.0)
    left.axvspan(bins[0], tiny_end, color=C["brick_red"], alpha=0.12, linewidth=0)
    left.axvline(tiny_end, color=C["brick_red"], linewidth=1.0, linestyle="--")
    median = float(np.median(data.crack_pixels))
    left.axvline(np.log10(median), color=C["deep_blue"], linewidth=1.2, linestyle="-.")
    ymax = float(np.max(counts))
    left.set_ylim(0.0, ymax * 1.28)
    left.annotate(f"中位数 {median:.0f} px", xy=(np.log10(median), counts[6] * 0.62), xytext=(np.log10(median) + 0.08, ymax * 0.93), fontsize=8.3, color=C["deep_blue"], arrowprops=dict(arrowstyle="-", color=C["deep_blue"], lw=0.7), bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C["deep_blue"], lw=0.45))
    left.annotate(f"≤300 px：{int(np.sum(data.crack_pixels <= 300))} 块（{pct(np.mean(data.crack_pixels <= 300), 1)}）", xy=(tiny_end - 0.03, 3.4), xytext=(bins[0] + 0.08, ymax * 1.13), fontsize=8.2, color=C["brick_red"], arrowprops=dict(arrowstyle="-", color=C["brick_red"], lw=0.7), bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C["brick_red"], lw=0.45))
    left.set_xticks(np.arange(np.floor(bins[0]), np.ceil(bins[-1]) + 0.01, 1.0))
    left.set_xticklabels([f"$10^{{{int(tick)}}}$" for tick in left.get_xticks()])
    left.set_xlabel("裂缝像素数（对数坐标）")
    left.set_ylabel("阳性切块数")
    style_axis(left, "y")
    panel_title(left, "(a) 极细裂缝占阳性切块的 18.6%")
    subaxis_label(left, f"阳性切块 n={len(data.crack_pixels)}；红区为 ≤300 px 极细裂缝")
    counts_all = np.bincount(data.camera_counts, minlength=7)
    bars = ax_b.bar(np.arange(7), counts_all, color=C["light_slate"], width=0.72, edgecolor="white", linewidth=0.6)
    bars[1].set_color(C["terracotta"])
    for bar in bars[4:]:
        bar.set_color(C["brick_red"])
    ax_b.axvspan(-0.5, 3.5, color=C["light_slate"], alpha=0.08, linewidth=0)
    ax_b.axvspan(3.5, 6.5, color=C["brick_red"], alpha=0.07, linewidth=0)
    ax_b.axvline(3.5, color=C["brick_red"], linewidth=0.9, linestyle="--")
    ax_b.set_ylim(0.0, counts_all.max() * 1.42)
    ax_b.set_xticks(np.arange(7), [str(value) for value in range(7)])
    ax_b.set_xlabel("每帧阳性相机路数")
    ax_b.set_ylabel("完整画面组数")
    style_axis(ax_b, "y")
    for idx, (bar, value) in enumerate(zip(bars, counts_all, strict=True)):
        ax_b.annotate(str(int(value)), (bar.get_x() + bar.get_width() / 2.0, bar.get_height()), xytext=(0, 12 if idx == 1 else 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.2, color=C["terracotta"] if idx == 1 else C["ink"], fontweight="bold" if idx == 1 else "normal")
    ax_b.annotate(f"仅 1 路阳性 {int(counts_all[1])} 组", xy=(1, counts_all[1]), xytext=(1.0, counts_all.max() * 1.23), ha="center", fontsize=8.2, color=C["terracotta"], fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.92))
    ax_b.annotate("top-3 漏检区：5–6 路 5 组", xy=(5.0, counts_all.max() * 0.78), ha="center", fontsize=8.0, color=C["brick_red"], bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C["brick_red"], lw=0.45))
    ax_b.annotate("top-6 浪费区：0–3 路 106 组", xy=(0.25, counts_all.max() * 0.63), ha="left", fontsize=8.0, color=C["slate"], bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C["slate"], lw=0.45))
    panel_title(ax_b, "(b) 固定预算同时浪费与漏检")
    subaxis_label(ax_b, "全集 128 组：Train 90 / Val 25 / Test 13")
    values = np.array([data.total_pixels["裂缝"], data.total_pixels["水渍"], data.total_pixels["析出物"]], dtype=float)
    ax_c.bar(np.arange(3), values / 1000.0, color=(C["steel_blue"], C["brick_red"], C["indigo"]), width=0.54, edgecolor="white", linewidth=0.6)
    ax_c.set_yscale("log")
    ax_c.set_ylim(180.0, 2400.0)
    ax_c.set_yticks([300, 600, 1000, 1800])
    ax_c.set_yticklabels(["300", "600", "1,000", "1,800"])
    ax_c.yaxis.set_minor_formatter(plt.NullFormatter())
    ax_c.tick_params(axis="y", which="minor", left=False, labelleft=False)
    for idx, value in enumerate(values):
        ax_c.annotate(f"{value:,.0f} px\n{value / values[0]:.2f}×裂缝", (idx, value / 1000.0), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=7.8, linespacing=1.12)
    ax_c.set_xticks(np.arange(3), ["裂缝", "水渍", "析出物"])
    ax_c.set_ylabel("总像素（千 px，对数）")
    style_axis(ax_c, "y")
    water_factor = values[1] / values[0]
    panel_title(ax_c, f"(c) 水渍体量为裂缝的 {water_factor:.2f} 倍")
    subaxis_label(ax_c, "三类语义像素总量")
    heat = data.frequency.reshape(3, 4)
    image = ax_heat.imshow(heat, cmap=LinearSegmentedColormap.from_list("freq", ["#F8FAFC", C["steel_blue"], C["deep_blue"]]), aspect="equal", vmin=0)
    for row in range(3):
        for col in range(4):
            value = int(heat[row, col])
            ax_heat.text(col, row, str(value), ha="center", va="center", fontsize=7.5, color="white" if value >= 27 else C["ink"], fontweight="bold" if value >= 29 else "normal")
    ax_heat.set_xticks(np.arange(4), ["A", "B", "C", "D"])
    ax_heat.set_yticks(np.arange(3), ["A–D", "E–H", "I–N"])
    ax_heat.tick_params(labelsize=8.2, length=0)
    ax_heat.set_title("3×4 相机阳性频次", fontsize=9.2, color=C["muted"], pad=8)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    figure_header(fig, "阳性稀疏、极细裂缝与语义干扰共同决定一级选路难度", "128 组完整画面 / 1,536 个切块；39 组仅 1 路阳性，49 个阳性切块不超过 300 px")
    figure_footer(fig, "数据来源：geometry.json、full_frames/manifest.json。Fig 1(a) 仅统计 263 个阳性切块；Fig 1(c) 柱高为三类语义像素总量，右侧为裂缝阳性切块频次。")
    return fig, {
        "positive_tiles": str(len(data.crack_pixels)),
        "tiny_tiles": str(int(np.sum(data.crack_pixels <= 300))),
        "single_camera_frames": str(int(np.bincount(data.camera_counts, minlength=7)[1])),
        "water_over_crack": f"{data.total_pixels['水渍'] / data.total_pixels['裂缝']:.2f}x",
    }

def _render_figure4(data: Figure4Data) -> tuple[plt.Figure, dict[str, str]]:
    setup_theme()
    fig = plt.figure(figsize=(14.0, 6.8))
    grid = fig.add_gridspec(
        1,
        2,
        left=0.070,
        right=0.945,
        bottom=0.16,
        top=0.74,
        width_ratios=(0.98, 1.16),
        wspace=0.30,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    y = np.arange(len(data.labels))[::-1]
    ax_a.errorbar(data.mean_ms, y, xerr=np.vstack((np.zeros(len(data.mean_ms)), data.p95_ms - data.mean_ms)), fmt="none", ecolor=C["slate"], elinewidth=0.9, capsize=2.3, zorder=1)
    for idx, color in enumerate(MODEL_COLORS):
        ax_a.scatter(data.mean_ms[idx], y[idx], s=data.params[idx] / 1800.0, color=color, edgecolor="white", linewidth=0.9, zorder=3)
        ax_a.annotate(f"{data.labels[idx]}  {data.params[idx] / 1e6:.2f}M", xy=(data.mean_ms[idx], y[idx]), xytext=(8, 10), textcoords="offset points", ha="left", va="bottom", fontsize=8.2, color=color, annotation_clip=False)
    ax_a.set_yticks(y, ["v10_oof", "large_p9", "small_p9", "shufflenet"])
    ax_a.set_xlim(0.0, data.p95_ms.max() + 8.8)
    ax_a.set_ylim(-0.70, len(data.labels) - 0.28)
    ax_a.set_xlabel("Stage 1 时延（ms；点=均值，横杆=P95）")
    style_axis(ax_a, "x")
    for idx, color in enumerate(MODEL_COLORS):
        ax_a.annotate(f"Val {pct(data.val_coverage[idx], 2)}", xy=(0.03, y[idx] - 0.25), xycoords=("axes fraction", "data"), fontsize=7.7, color=color, va="top")
        ax_a.annotate(f"Test {pct(data.test_coverage[idx], 2)}", xy=(0.22, y[idx] - 0.25), xycoords=("axes fraction", "data"), fontsize=7.7, color=color, va="top")
    ax_a.axvspan(0.0, 11.8, color=C["pine_green"], alpha=0.045, linewidth=0)
    ax_a.annotate("≤12 ms 部署预算", xy=(11.6, len(data.labels) - 0.45), ha="right", va="top", fontsize=7.8, color=C["pine_green"], bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C["pine_green"], lw=0.45))
    ax_a.annotate("large_p9 参数 -62.6%\n均值仅少 3.12 ms（15.8%）", xy=(0.58, 0.08), xycoords="axes fraction", ha="center", va="bottom", fontsize=8.0, color=C["brick_red"], bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C["brick_red"], lw=0.5))
    panel_title(ax_a, "(a) Large 前半段算子限制减参收益")
    subaxis_label(ax_a, "同挂接旧 MobileNetV3LargeRefineUNet；点面积线性映射总参数量，半径 ∝ √params")
    ordered = [ORDER[index] for index in np.argsort(data.scores["v10_oof"])[::-1]]
    matrix = np.vstack([data.scores[label] for label in data.labels])[:, [ORDER.index(camera) for camera in ordered]]
    vmax = float(np.max(np.abs(matrix)))
    image = ax_b.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), aspect="auto", interpolation="nearest")
    ax_b.set_xticks(np.arange(12), ordered)
    ax_b.set_yticks(np.arange(4), ["v10", "large_p9", "small_p9", "shufflenet"])
    ax_b.tick_params(length=0)
    truth = data.truth > 0
    for col, camera in enumerate(ordered):
        idx = ORDER.index(camera)
        ax_b.text(col, -0.56, camera, ha="center", va="center", fontsize=8.2, color="white" if truth[idx] else C["muted"], fontweight="bold" if truth[idx] else "normal", bbox=dict(boxstyle="round,pad=0.14", fc=C["deep_blue"] if truth[idx] else "#E2E8F0", ec="none"))
        if truth[idx]:
            ax_b.text(col, -1.06, f"真值\n{data.truth[idx]:,} px", ha="center", va="center", fontsize=6.2, color=C["deep_blue"], linespacing=1.02)
    for row, label in enumerate(data.labels):
        chosen = set(data.selected[label])
        for col, camera in enumerate(ordered):
            if camera in chosen:
                ax_b.add_patch(plt.Rectangle((col - 0.48, row - 0.42), 0.96, 0.84, fill=False, edgecolor=C["ink"], linewidth=1.05))
            score = data.scores[label][ORDER.index(camera)]
            ax_b.text(col, row, f"{score:.2f}", ha="center", va="center", fontsize=6.7, color="white" if abs(score) > 2.8 else C["ink"], fontweight="bold" if camera in chosen else "normal")
        metrics = data.metrics[label]
        ax_b.text(12.0, row, f"{metrics['hits']}/4", ha="left", va="center", fontsize=8.1, color=C["deep_blue"] if metrics["hits"] >= 3 else C["brick_red"], fontweight="bold", clip_on=False)
    ax_b.set_xlim(-0.5, 12.75)
    ax_b.set_ylim(4.45, -1.72)
    ax_b.set_xlabel("按 v10 分数降序排列的 12 路相机（A–N）")
    style_axis(ax_b)
    ax_b.grid(False)
    cax = make_axes_locatable(ax_b).append_axes("right", size="2.8%", pad=0.11)
    cbar = fig.colorbar(image, cax=cax)
    cbar.ax.tick_params(labelsize=7.0, length=2)
    cbar.set_label("排序分数", fontsize=7.5)
    ax_b.text(0.985, 0.955, "row-2 干扰 L/M 与真值 A–D 竞争", transform=ax_b.transAxes, ha="right", va="top", fontsize=7.8, color=C["brick_red"], bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C["brick_red"], lw=0.5))
    panel_title(ax_b, "(b) 强干扰病例出现 row-2 位次反转", y=1.06)
    subaxis_label(ax_b, "Val 异常病例 TB_Camera4_000662；真值 A/B/C/D；黑框为 p≥0.30 + gap=5.0 选中路，右列为命中/4")
    figure_header(fig, "v11 轻量化可见，但强干扰帧仍暴露主干排序裕量不足", "同挂接旧 MobileNetV3LargeRefineUNet 的 OOF 级联口径；全图未混入 CrackHybridUNet v4")
    figure_footer(fig, "数据来源：cross_camera_ranker_v{10,11*}_oof/comparison.json、camera_cascade_v{10,11*}_oof.json、cross_camera_v11_compare/results.json。Fig 4(b) 由冻结 checkpoint 复算 12 路分数，选路与 results.json 一致。")
    return fig, {
        "v10_val_coverage": pct(data.val_coverage[0], 2),
        "large_p9_param_reduction": pct(1.0 - data.params[1] / data.params[0], 1),
        "large_p9_latency_delta": f"{data.mean_ms[1] - data.mean_ms[0]:.2f} ms",
        "target_v10_hits": str(data.metrics["v10_oof"]["hits"]),
        "target_large_p9_hits": str(data.metrics["v11_large_p9"]["hits"]),
        "target_shufflenet_hits": str(data.metrics["v11_shufflenet"]["hits"]),
    }

def _render_figure5(data: Figure5Data) -> tuple[plt.Figure, dict[str, str]]:
    setup_theme()
    fig = plt.figure(figsize=(13.5, 6.8))
    grid = fig.add_gridspec(
        1,
        2,
        left=0.065,
        right=0.965,
        bottom=0.16,
        top=0.74,
        width_ratios=(1.18, 1.0),
        wspace=0.28,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    sweep_x = np.array([item["mean_cameras"] / 12.0 for item in data.sweep])
    sweep_y = np.array([item["candidate_coverage"] for item in data.sweep])
    ax_a.plot(sweep_x, sweep_y, color=C["light_slate"], linewidth=1.1, label="301 点阈值扫描")
    ax_a.fill_between(sweep_x, 0.0, sweep_y, color=C["steel_blue"], alpha=0.04)
    ax_a.axvspan(0.0, 4.5 / 12.0, ymin=0.68, ymax=1.0, color=C["pine_green"], alpha=0.10, linewidth=0)
    ax_a.annotate("低送检高覆盖区\n≤ 4.5 路且 ≥ 90%", xy=(0.012, 0.985), xycoords="axes fraction", ha="left", va="top", fontsize=8.1, color=C["pine_green"], bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C["pine_green"], lw=0.5))
    selected = np.array([item["selected"] for item in data.classifiers])
    coverage = np.array([item["coverage"] for item in data.classifiers])
    ax_a.plot(selected, coverage, color=C["terracotta"], marker="o", markersize=4.2, linewidth=1.1, label="单路分类器 90/95/100%")
    for item in data.classifiers:
        ax_a.annotate(f"{int(item['threshold'])}%", xy=(item["selected"], item["coverage"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.8, color=C["terracotta"])
    grid_x = np.array([item["selected"] for item in data.grid])
    grid_y = np.array([item["coverage"] for item in data.grid])
    ax_a.plot(grid_x, grid_y, color=C["indigo"], marker="s", markersize=3.6, linewidth=1.1, label="固定 grid top-k")
    for item in data.grid:
        if int(item["k"]) in {1, 3, 4, 6, 8, 12}:
            ax_a.annotate(f"k={int(item['k'])}", xy=(item["selected"], item["coverage"]), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=7.3, color=C["indigo"])
    route_specs = (
        ("full", "全 12 路", C["slate"], "o"),
        ("v8", "v8 单阈值", C["amber"], "^"),
        ("prob_gap", "v10 prob_gap", C["terracotta"], "D"),
        ("prob_03_gap", "v10 prob_03_gap", C["deep_blue"], "*"),
    )
    value_points = []
    for key, label, color, marker in route_specs:
        route = data.routes[key]
        ax_a.scatter(route["selected"], route["coverage"], s=74 if key == "prob_03_gap" else 35, color=color, marker=marker, edgecolor="white", linewidth=0.6, zorder=5, label=label)
        value_points.append((route["selected"], route["coverage"], label, color))
    placed = spread_endpoint_labels([point[1] for point in value_points], 0.026, 0.0, 1.12)
    for point, label_y in zip(value_points, placed, strict=True):
        selected_x, coverage_y, label, color = point
        label_dx = 0.045 if label == "v10 prob_gap" else 0.04
        label_dy = 0.032 if label == "v8 单阈值" else -0.026 if label == "v10 prob_03_gap" else 0.0
        ax_a.annotate(label, xy=(selected_x, coverage_y), xytext=(selected_x + label_dx, label_y + label_dy), textcoords="data", ha="left", va="center", fontsize=7.7, color=color, arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkA=1, shrinkB=3))
    ax_a.annotate("grid top-6 已覆盖 96.8%\n但 D 组 7.4 块/帧", xy=(0.5, 0.9679), xytext=(0.56, 0.87), fontsize=7.7, color=C["indigo"], arrowprops=dict(arrowstyle="-", color=C["indigo"], lw=0.6), bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C["indigo"], lw=0.45))
    ax_a.annotate("固定 top-4 覆盖 87.5%\ntop-6 提升至 96.8%", xy=(0.333, 0.8754), xytext=(0.07, 0.78), fontsize=7.7, color=C["slate"], arrowprops=dict(arrowstyle="-", color=C["slate"], lw=0.6), bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C["slate"], lw=0.45))
    ax_a.annotate("v8 单阈值：Val 2.75 路\n覆盖 95.1%", xy=(2.75 / 12.0, 0.9512), xytext=(0.47, 0.82), fontsize=7.7, color=C["amber"], arrowprops=dict(arrowstyle="-", color=C["amber"], lw=0.6), bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C["amber"], lw=0.45))
    ax_a.annotate("单路分类器提高送检后才达到 100% 覆盖", xy=(0.98, 1.0), xytext=(0.58, 0.64), fontsize=7.7, color=C["terracotta"], arrowprops=dict(arrowstyle="-", color=C["terracotta"], lw=0.6), bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C["terracotta"], lw=0.45))
    ax_a.set_xlim(0.0, 1.04)
    ax_a.set_ylim(0.38, 1.025)
    ax_a.set_xticks(np.linspace(0.0, 1.0, 6), [f"{int(value * 12)}" for value in np.linspace(0.0, 1.0, 6)])
    ax_a.set_yticks(np.arange(0.4, 1.01, 0.1), [f"{int(value * 100)}%" for value in np.arange(0.4, 1.01, 0.1)])
    ax_a.set_xlabel("送检相机数（12 路占比换算）")
    ax_a.set_ylabel("候选裂缝像素覆盖率")
    style_axis(ax_a, "both")
    legend = ax_a.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.9, edgecolor=C["light_slate"], ncol=2, handlelength=1.2, columnspacing=0.9)
    legend.get_frame().set_linewidth(0.4)
    panel_title(ax_a, "(a) 一级路线的效率–覆盖边界", y=1.08)
    subaxis_label(ax_a, "背景灰线为 301 点单阈值扫描；单路分类器与 grid 覆盖按 test manifest 重新计算")
    labels = tuple(label for _, label, _ in MODEL_ROWS)
    y = np.arange(len(labels))[::-1]
    for idx, _ in enumerate(MODEL_COLORS):
        ax_b.plot([data.cascade[labels[idx]]["test_dice"], data.cascade[labels[idx]]["val_dice"]], [y[idx], y[idx]], color=C["light_slate"], linewidth=3.0, solid_capstyle="round", zorder=1)
    ax_b.scatter([data.cascade[label]["val_dice"] for label in labels], y, color=MODEL_COLORS, s=44, zorder=3, label="Val")
    ax_b.scatter([data.cascade[label]["test_dice"] for label in labels], y, facecolor="white", edgecolor=MODEL_COLORS, marker="D", s=40, linewidth=1.2, zorder=3, label="Test")
    for idx, label in enumerate(labels):
        val_dice = data.cascade[label]["val_dice"]
        test_dice = data.cascade[label]["test_dice"]
        low, high = min(val_dice, test_dice), max(val_dice, test_dice)
        ax_b.annotate(f"{pct(high, 2)}", xy=(high, y[idx]), xytext=(4, 6), textcoords="offset points", fontsize=7.8, color=MODEL_COLORS[idx])
        ax_b.annotate(f"{pct(low, 2)}", xy=(low, y[idx]), xytext=(-4, -8), textcoords="offset points", ha="right", fontsize=7.8, color=MODEL_COLORS[idx])
        ax_b.annotate(f"Recall {pct(data.cascade[label]['val_recall'], 2)} / {pct(data.cascade[label]['test_recall'], 2)}", xy=(0.412, y[idx] + 0.28), fontsize=7.2, color=C["muted"], va="center")
    ax_b.set_yticks(y, labels)
    ax_b.set_xlim(0.38, 0.63)
    ax_b.set_xlabel("级联 Dice（空心菱形=Test）")
    style_axis(ax_b, "x")
    ax_b.text(0.98, 0.73, "同挂接 MobileNetV3LargeRefineUNet\n不混入 CrackHybridUNet v4", transform=ax_b.transAxes, ha="right", va="top", fontsize=7.8, color=C["deep_blue"], bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C["deep_blue"], lw=0.5))
    panel_title(ax_b, "(b) 最终级联的泛化落差与主干差异", y=1.08)
    subaxis_label(ax_b, "p≥0.30 + gap=5.0；空心菱形为 Test Dice；右侧为 Val/Test Recall")
    figure_header(fig, "一级选路已接近效率边界，剩余差异由二级泛化与固定预算共同决定", "同挂接旧 MobileNetV3LargeRefineUNet；v11 只改变 Stage 1 主干，不改变二级模型口径")
    figure_footer(fig, "数据来源：outputs/reports/cascade/camera_cascade_threshold_b.json、outputs/reports/legacy/tile_gate_adapted_cascade_test_recall{90,95,100}.json、outputs/reports/legacy/dynamic_roi_grid_v1_test_top*.json、outputs/reports/cascade/camera_cascade_v10_oof.json、outputs/runs/stage1/cross_camera_ranker_v8/comparison.json。")
    return fig, {
        "sweep_points": str(len(data.sweep)),
        "grid_top6_coverage": pct(data.grid[4]["coverage"], 2),
        "grid_top6_budget": f"{data.grid[4]['selected'] * 12:.1f}",
        "v10_val_dice": pct(data.cascade["v10_oof"]["val_dice"], 2),
        "v10_test_dice": pct(data.cascade["v10_oof"]["test_dice"], 2),
    }


FIG_SPECS_PART1: dict[str, FigureSpec] = {
    "fig01": FigureSpec("fig01", "fig01_dataset_physics.svg", lambda: _render_figure1(_load_figure1())),
    "fig04": FigureSpec("fig04", "fig04_v11_backbone_pareto_and_failure.svg", lambda: _render_figure4(_load_figure4())),
    "fig05": FigureSpec("fig05", "fig05_historical_routes_elimination.svg", lambda: _render_figure5(_load_figure5())),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 Slice 2 图表组 1")
    parser.add_argument("--figures", nargs="+", choices=sorted(FIG_SPECS_PART1), default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_theme()
    for key in args.figures or list(FIG_SPECS_PART1):
        spec = FIG_SPECS_PART1[key]
        fig, summary = spec.renderer()
        svg_path, png_path = export_figure(spec, fig)
        width, height, dpi = validate_output(svg_path, png_path)
        print(f"[ok] {key} svg={svg_path.relative_to(ROOT)} ({svg_path.stat().st_size:,} B) png={png_path.relative_to(ROOT)} ({width}x{height}, {dpi:.0f} DPI)")
        for name, value in summary.items():
            print(f"[metric] {key}.{name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
