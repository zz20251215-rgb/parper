# 项目状态与证据

> 更新日期：2026-12-12。本文汇总当前主线（Stage-1 `v10_oof`/`v11` + Stage-2 `CrackHybridUNet` + 12 路同步相机级联）、历史基准对照、数据契约及待验收缺口。各阶段详细技术细节见 [Stage-1 `v10_oof` 报告](stage1/cross_camera_v10_technical_report.md)、[Stage-1 `v11` 报告](stage1/cross_camera_v11_technical_report.md)、[Stage-2 `CrackHybridUNet` 报告](stage2/stage2_crack_hybrid_technical_report.md) 与 [12 路级联结果](cascade/camera_cascade_results.md)。

## 阶段结论

项目已完成本地数据校验与固定划分、迁移学习分割基线、两代一级选路架构、轻量高精度二级分割网络 `CrackHybridUNet` 以及 12 路同步相机端到端级联的主机实验。当前推荐主线为 **`CrossCameraEvidenceRanker v10_oof`** 搭配 **`CrackHybridUNet v4_oof`**（或零阴性误报倾向的 `v3_oof`），延迟敏感场景可选 **`v11_shufflenet_x1_0_oof`** 一级主干；默认推理格式采用 **eager FP32（允许 TF32）**。

当前阶段尚存的验收缺口包括：外部独立盲测数据与更多纯阴性完整画面补充、FP32/FP16 序列化导出严格一致性定位、几何宽度测量与目标边缘设备部署实测。

## 已完成工作

| 工作项 | 状态与主要产物 |
| --- | --- |
| 环境与数据 | `.venv`（Python 3.12 / PyTorch 2.11.0+cu128）；全量解码、标签映射、分组划分与增强审计完成 |
| 完整画面重建 | 128 组 `2048×1536` 无缩放拼接画面，`data/processed/TACK_Tunnel_B/full_frames/manifest.json` |
| Stage-1 主线 | `v10_oof`（双头解耦 + 5 折 OOF 校准）与 `v11_shufflenet_x1_0_oof` 轻量挡位训练与验证完成 |
| Stage-2 主线 | `CrackHybridUNet v1~v4_oof`（1/1 照明细节支路 + 1/32 全局注意力 + OHEM/clDice 复合损失）完成 |
| 历史对照基线 | `UNet`、`ResNet34UNet`、`MobileNetV3LargeUNet`、`MobileNetV3LargeRefineUNet` 与 `grid` 一级保留完整运行记录 |
| 已停止探索路线 | 单总框、粗掩膜、多尺度动态窗、固定块门控、pairwise/mass/utility/context/evidence 等路线均已归档至 `legacy/` |
| 辅助工具与测试 | 训练曲线、只读看板、PlotNeuralNet 架构图脚本及 `tests/` 全量测试套件 |

## 数据契约

| 集合 | 源图组 | 切块 | 阳性/阴性切块 | 阳性/阴性整图 |
| --- | ---: | ---: | ---: | ---: |
| 训练 | 90 | 1080 | 196/884 | 82/8 |
| 验证 | 25 | 300 | 43/257 | 20/5 |
| 测试开发 | 13 | 156 | 24/132 | 13/0 |

1536 张 `512×512` 图像按 `A B C D / E F G H / I L M N` 组成 128 组 `2048×1536` 画面。二分类前景为原始掩膜值 `40`（裂纹），其余 `0`（背景）、`160`（水渍）、`200`（析出物）均映射为背景。训练前景像素占比约 `0.0884%`，阳性块最少仅含 2 个裂纹像素。固定随机种子 `42` 按源图组划分，`test` 集全部为阳性帧且多次参与开发比对，后续需引入独立盲测集。

## 主线实测汇总

### 1. Stage-1 选路与 12 路级联（挂接 `RefineUNet` 历史对照）

| 方案 | 参数量 | 验证 `win_rate` | 测试 `win_rate` | 验证路数 / 覆盖 / 漏帧 / 阴性跳过 / Dice | 测试路数 / 覆盖 / 漏帧 / Dice |
| --- | ---: | ---: | ---: | --- | --- |
| 全覆盖 12 路 | - | - | - | 12.00 / 100.0% / 0/20 / 0/5 / 46.62% | 12.00 / 100.0% / 0/13 / 41.80% |
| `grid top-6` | 1,297,761 | 86.05% | 86.75% | 6.00 / 95.87% / 0/20 / 0/5 / 50.33% | 6.00 / 96.79% / 1/13 / 44.87% |
| **`v10_oof`（`p>=0.30, gap=5.0`）** | 1,062,122 | 89.92% | **96.15%** | **1.64 / 90.32% / 1/20 / 4/5 / 55.84%** | **2.15 / 94.25% / 1/13 / 47.63%** |
| `v11_shufflenet_x1_0_oof` | 549,406 | 86.30% | 93.16% | 1.96 / 68.85% / 2/20 / 4/5 / 45.46% | 1.77 / 88.85% / 3/13 / 48.53% |

### 2. Stage-2 分割与挂接 `v10_oof` 主线端到端结果

| 二级模型 | 参数量 | 验证 Dice / Prec / Rec | 验证阴性误报块 | 测试 Dice / Prec / Rec | 挂接 `v10_oof` 验证 Dice / Rec | 挂接 `v10_oof` 测试 Dice / Rec |
| --- | ---: | --- | ---: | --- | --- | --- |
| `MobileNetV3LargeRefineUNet` | 1.285M | 46.62% / 39.35% / 57.18% | 194/257 | 41.76% / 36.20% / 49.36% | 55.84% / 54.52% | 47.63% / 47.49% |
| `ResNet34UNet` | 24.44M | 54.68% / 49.67% / 60.81% | 107/257 | 41.64% / 34.68% / 52.10% | - | - |
| `CrackHybridUNet v1` | 2.070M | 58.78% / 53.26% / 65.56% | 34/257 | **51.73% / 48.39% / 55.56%** | 61.68% / 63.96% | **52.11% / 55.51%** |
| `CrackHybridUNet v3_oof` | 2.033M | 56.99% / 59.06% / 55.07% | **10/257** | 47.88% / 42.80% / 54.34% | 59.77% / 54.69% | 47.90% / 53.52% |
| **`CrackHybridUNet v4_oof`** | **2.033M** | **59.54% / 59.89% / 59.20%** | 40/257 | 46.33% / 42.24% / 51.31% | **62.74% / 58.46%** | 47.56% / 50.89% |

证据目录：`outputs/runs/stage1/cross_camera_ranker_v10_oof/`、`outputs/runs/stage1/cross_camera_ranker_v11_shufflenet_x1_0_oof/`、`outputs/runs/stage2/stage2_crack_hybrid_v4_oof/` 及 [cascade 报告目录](../outputs/reports/cascade/)。

## 导出状态

历史 [refine_fp32.ts](../outputs/runs/stage2/tack_mobilenetv3_large_refine_v1/deploy/refine_fp32.ts) 在 CPU 四输入检查下最大差为 `0`，在 CUDA 多输入严格 `assert_close(rtol=1e-5, atol=1e-6)` 校验中后续输入出现 `0.28264` ~ `0.91796` 的 logit 差异；独立 FP16 导出保留在 `outputs/runs/stage2/tack_mobilenetv3_large_refine_v1/deploy/independent_fp16_attempts/`，同样未通过严格一致性校验。当前默认部署与评测质量基准保持 eager FP32。

## 下一阶段任务

1. 补充独立阴性完整画面与外部留出集，排查相邻帧与跨相机场景重叠。
2. 完成困难集 [difficulty_set_v3](../outputs/reports/data_audit/difficulty_set_v3/manifest.json) 原分辨率形态复核。
3. 明确目标边缘设备的延迟、显存与几何测量容差预算，开展 `CrackHybridUNet` 与 `v10_oof`/`v11` 的端侧导出一致性验收。
