# 隧道裂纹快速语义分割实验档案库

项目基于 **TACK Tunnel B** 同步 12 路相机数据，验证“轻量一级跨相机选路 + 原分辨率二级精细分割”的两级级联架构。当前主线由一级 **`CrossCameraEvidenceRanker v10_oof`**（及轻量对照 `v11_shufflenet_x1_0_oof`）与二级 **`CrackHybridUNet v4_oof`** 构成，通过 [12 路相机级联](src/cascade/camera_cascade.py) 实现低延迟、低阴性误报的端到端裂纹分割。

历史基线（全覆盖 12 路、`grid` 一级排序、`MobileNetV3LargeRefineUNet`、`ResNet34UNet`、`UNet`）以及早期已停止探索的各路实验代码、训练权重、评测报告和文档均按阶段分层归档在仓库中，用于对照复现与论文实验追溯。

## 主线实测对照

以下为基于 TACK Tunnel B 固定划分（Train 90 帧 / Val 25 帧 / Test 开发集 13 帧，每帧 12 路 `512×512` 相机图）的实测结果。一级漏检的真实裂纹像素在端到端评价中全部计为 FN（`最终 Recall = 候选覆盖率 × 已覆盖区域分割 Recall`）。

门控档位口径：`prob_gap` 对应 5 折 OOF 自动保守档（`p>=0.03, gap=5.0`）；`prob_03_gap` 对应推荐工程主档（`p>=0.30, gap=5.0`）。

### 一级选路（Stage-1）与端到端级联（同挂接旧默认二级 `RefineUNet`）

| 方案 / 策略 | 参数量 | 验证 `win_rate` | 测试 `win_rate` | 验证路数 / 覆盖 / 漏帧 / 阴性跳过 / Dice | 测试路数 / 覆盖 / 漏帧 / Dice |
| --- | ---: | ---: | ---: | --- | --- |
| **全覆盖（12 路二级基线）** | - | - | - | 12.00 / 100.0% / 0/20 / 0/5 / 46.62% | 12.00 / 100.0% / 0/13 / 41.80% |
| **`grid`（`top-6`，历史基线）** | 1,297,761 | 86.05% | 86.75% | 6.00 / 95.87% / 0/20 / 0/5 / 50.33% | 6.00 / 96.79% / 1/13 / 44.87% |
| **`v10_oof`（`prob_03_gap`: `p>=0.30, gap=5.0` 主线推荐）** | 1,062,122 | 89.92% | **96.15%** | **1.64 / 90.32% / 1/20 / 4/5 / 55.84%** | **2.15 / 94.25% / 1/13 / 47.63%** |
| **`v11_shufflenet_x1_0_oof`（`prob_03_gap` 轻量候选）** | 549,406 | 86.30% | 93.16% | 1.96 / 68.85% / 2/20 / 4/5 / 45.46% | 1.77 / 88.85% / 3/13 / 48.53% |

### 二级精细分割（Stage-2）与挂接 `v10_oof` 主线端到端结果

| 二级模型 / 版本 | 参数量 | 验证 Dice / Prec / Rec | 验证阴性误报块 | 测试 Dice / Prec / Rec | 挂接 `v10_oof (p>=0.30, gap=5.0)` 验证 Dice / Rec | 挂接 `v10_oof` 测试 Dice / Rec |
| --- | ---: | --- | ---: | --- | --- | --- |
| `MobileNetV3LargeRefineUNet`（旧默认） | 1.285M | 46.62% / 39.35% / 57.18% | 194/257 (75.5%) | 41.76% / 36.20% / 49.36% | 55.84% / 54.52% | 47.63% / 47.49% |
| `ResNet34UNet`（重型对照） | 24.44M | 54.68% / 49.67% / 60.81% | 107/257 (41.6%) | 41.64% / 34.68% / 52.10% | - | - |
| `CrackHybridUNet v1` | 2.070M | 58.78% / 53.26% / 65.56% | 34/257 (13.2%) | **51.73% / 48.39% / 55.56%** | 61.68% / 63.96% | **52.11% / 55.51%** |
| `CrackHybridUNet v3_oof`（零阴性档） | 2.033M | 56.99% / 59.06% / 55.07% | **10/257 (3.9%)** | 47.88% / 42.80% / 54.34% | 59.77% / 54.69%（0/5 阴性帧） | 47.90% / 53.52% |
| **`CrackHybridUNet v4_oof`（推荐主档）** | **2.033M** | **59.54% / 59.89% / 59.20%** | 40/257 (15.6%) | 46.33% / 42.24% / 51.31% | **62.74% / 58.46%** | 47.56% / 50.89% |

### 已知缺口

- **独立盲测与阴性数据**：测试开发集共 13 帧且全部为阳性，已多次参与开发调优；后续需补充独立外部留出集与更多纯阴性完整画面。
- **推理导出一致性**：FP32 TorchScript 的 CUDA 多输入一致性与 FP16 部署导出未通过严格校验，当前默认推理基准保持 eager FP32。
- **端到端解码瓶颈**：预加载测试下，单线程 PNG 解码与 CPU 张量构建占级联总耗时约 63%–64%（~58 ms），需在后续工程阶段优化解码管线。

## 仓库目录结构

```text
writeparper/
├── src/
│   ├── core/          # 数据集、几何布局、损失函数、训练与监控基础组件
│   ├── stage1/        # 一级跨相机选路模型（CrossCameraEvidenceRanker）
│   ├── stage2/        # 二级裂纹分割模型（CrackHybridUNet 及基线 U-Net 族）
│   ├── cascade/       # 12 路同步相机级联推理与路由逻辑
│   ├── legacy/        # 早期已停止探索的一级路线模型与特征模块
│   ├── architecture/  # 历史架构图绘制辅助模块
│   └── dashboard/     # 训练看板静态前端资源
├── scripts/
│   ├── data/          # 数据准备、拼接、校验、标签核查与困难集构建
│   ├── stage1/        # 一级选路训练与选路校准脚本
│   ├── stage2/        # 二级分割训练、基准测试与整图评测脚本
│   ├── cascade/       # 12 路级联基准、端到端时延测试与对比可视化脚本
│   ├── tools/         # 看板服务、训练曲线、科研图表生成、TorchScript 导出与 PlotNeuralNet 绘图
│   └── legacy/        # 早期探索路线的训练、校准与级联评测脚本
├── tests/             # 集成与单元测试套件（含 HTML 文档与口径一致性校验）
├── docs/              # Markdown 长期文档与 docs/html/ 离线深度分析文档套件
├── data/              # TACK_Tunnel_Data 原始数据与 processed/TACK_Tunnel_B 固定划分
└── outputs/
    ├── runs/          # 训练运行产物与权重（stage1 / stage2 / legacy）
    └── reports/       # 评测报告与图表（stage1 / stage2 / cascade / data_audit / legacy / model_architecture）
```

## 文档导航

离线 HTML 深度分析套件总入口：[docs/html/index.html](docs/html/index.html)（含科研多面板 SVG 插图、实景对照与规范文档 [docs/html_report_spec.md](docs/html_report_spec.md)）。

| 主题 | Markdown 源文档 | 离线 HTML 报告 |
| --- | --- | --- |
| 工作空间总门户 | - | [index.html](docs/html/index.html) |
| 项目状态与证据 | [docs/project_status.md](docs/project_status.md) | [project_status.html](docs/html/project_status.html) |
| 技术路线 | [docs/segmentation_roadmap.md](docs/segmentation_roadmap.md) | [segmentation_roadmap.html](docs/html/segmentation_roadmap.html) |
| 实验迭代记录 | [docs/experiment_log.md](docs/experiment_log.md) | [experiment_log.html](docs/html/experiment_log.html) |
| 迭代计划 | [docs/iteration_plan.md](docs/iteration_plan.md) | [iteration_plan.html](docs/html/iteration_plan.html) |
| Stage-1 `v10_oof` 技术报告 | [docs/stage1/cross_camera_v10_technical_report.md](docs/stage1/cross_camera_v10_technical_report.md) | [cross_camera_v10_technical_report.html](docs/html/cross_camera_v10_technical_report.html) |
| Stage-1 `v11` 轻量主干报告 | [docs/stage1/cross_camera_v11_technical_report.md](docs/stage1/cross_camera_v11_technical_report.md) | [cross_camera_v11_technical_report.html](docs/html/cross_camera_v11_technical_report.html) |
| Stage-1 架构与演进讲解 | [docs/stage1/stage1_feishu_guide.md](docs/stage1/stage1_feishu_guide.md) | [stage1_feishu_guide.html](docs/html/stage1_feishu_guide.html) |
| Stage-2 `CrackHybridUNet` 技术报告 | [docs/stage2/stage2_crack_hybrid_technical_report.md](docs/stage2/stage2_crack_hybrid_technical_report.md) | [stage2_crack_hybrid_technical_report.html](docs/html/stage2_crack_hybrid_technical_report.html) |
| 12 路相机级联实验结果 | [docs/cascade/camera_cascade_results.md](docs/cascade/camera_cascade_results.md) | [camera_cascade_results.html](docs/html/camera_cascade_results.html) |
| 历史路线归档（分类/选路/动态窗） | `docs/legacy/*.md` | `docs/html/{camera_classifier_*,camera_selection_round1,dynamic_window_*}.html` |

## 环境与复现命令

环境配置：`.venv`（Python 3.12、PyTorch 2.11.0+cu128）。重建命令：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

常用主线训练、评测与工具命令（输出路径需指定为新运行名或新报告文件）：

```bash
# 1. 数据准备与整帧拼接
.venv/bin/python scripts/data/prepare_tack.py
.venv/bin/python scripts/data/stitch_tack.py

# 2. Stage-1 v10_oof 训练
.venv/bin/python scripts/stage1/train_cross_camera_ranker.py --oof-folds 5 --epochs 65 --output outputs/runs/stage1/cross_camera_ranker_v10_repro

# 3. Stage-2 CrackHybridUNet v4_oof 训练与单层评测
.venv/bin/python scripts/stage2/train_stage2.py --arch crack_hybrid --oof-folds 5 --output outputs/runs/stage2/stage2_crack_hybrid_v4_repro
.venv/bin/python scripts/stage2/benchmark_stage2.py --checkpoint outputs/runs/stage2/stage2_crack_hybrid_v4_oof/last_ema.pt --split val --output outputs/reports/stage2/stage2_v4_val_repro.json

# 4. 12 路同步相机级联评测与端到端时延基准
.venv/bin/python scripts/cascade/benchmark_camera_cascade.py --ranker outputs/runs/stage1/cross_camera_ranker_v10_oof/last_ema.pt --segmenter outputs/runs/stage2/stage2_crack_hybrid_v4_oof/last_ema.pt --segmenter-arch crack_hybrid --split val --output outputs/reports/cascade/cascade_v10_v4_val_repro.json
.venv/bin/python scripts/cascade/benchmark_cascade_latency.py --ranker-checkpoint outputs/runs/stage1/cross_camera_ranker_v10_oof/last_ema.pt --segmenter-checkpoint outputs/runs/stage2/stage2_crack_hybrid_v4_oof/last_ema.pt --split val --output outputs/reports/cascade/cascade_latency_repro.json

# 5. 科研图表生成、训练曲线、看板与模型架构图（PlotNeuralNet + Tectonic）
.venv/bin/python scripts/tools/build_report_figures.py
.venv/bin/python scripts/tools/plot_training.py --run outputs/runs/stage2/stage2_crack_hybrid_v4_oof
.venv/bin/python scripts/tools/dashboard.py --run outputs/runs/stage2/stage2_crack_hybrid_v4_oof --port 8765
.venv/bin/python scripts/tools/draw_v10_architecture.py --preview

# 6. 全量测试套件
.venv/bin/python -m unittest discover -s tests -v
```
