# 隧道裂纹快速分割两级级联技术路线与 `v10_oof` 技术文档

> **文档状态**：2026-12-05 定稿（基于仓库现行代码与实测产物整理）。  
> **适用范围**：TACK Tunnel B 同步 12 路相机输入的两级裂纹语义分割系统（一级动态选路 + 二级原分辨率精细分割）。

---

## 1. 核心目标与总体结论

在隧道高分辨率巡检场景下，每帧输入为同一时刻采集的 **12 张 512×512 相机原图**（等效 2048×1536 完整画面）。直接对全部 12 路运行精细分割模型（`MobileNetV3LargeRefineUNet`，1.28M 参数）虽然像素 Recall 最高，但需要承担全部 12 路前向计算（RTX 5070 Ti 上约 `133 ms`）且在无裂纹背景图上产生大量假阳性像素（验证集阴性误报 `5/5`，全覆盖 Dice 仅 `46.62%` / `41.80%`）。

本项目的技术路线核心是：**利用固定 12 路相机布局，先由轻量一级模型快速筛选出真正可能含裂纹的少数几路（Stage-1），再仅对选中相机执行原分辨率精细分割（Stage-2）**。一级漏检的真实裂纹像素在端到端评价中全部计为 FN（`最终 Recall = 候选覆盖率 × 已覆盖区域分割 Recall`）。

经过从早期整图检测、粗掩膜、独立块分类、`grid` 基线、`evidence_v1` 到 `CrossCamera v1~v10_oof` 的系统演进，当前最新主方案 **`v10_oof`**（[cross_camera_ranker_v10_oof/last_ema.pt](file:///d:/Desktop/Tunnel/writeparper/outputs/runs/stage1/cross_camera_ranker_v10_oof/last_ema.pt)）在**不引入额外数据增强 trick、不牺牲任何训练帧**的前提下，全面突破了旧基线瓶颈：

| 代表模型 / 策略 | 参数量 | 验证 `win_rate` | 测试 `win_rate` | 验证路数 / 覆盖像素（覆盖率）/ 漏帧 | 验证阴性跳过 | 验证 Dice | 测试路数 / 覆盖像素（覆盖率）/ 漏帧 | 测试 Dice |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |
| **全覆盖（12 路二级基线）** | - | - | - | 12.00 / 103,071 / 103,071（100.00%） / 0/20 | 0/5 | 46.62% | 12.00 / 28,607 / 28,607（100.00%） / 0/13 | 41.80% |
| **`grid`（`top-4`，历史一级基线）** | 1,297,761 | 86.05% | 86.75% | 4.00 / 94,437 / 103,071（91.62%） / 1/20 | 0/5 | 53.44% | 4.00 / 25,043 / 28,607（87.54%） / 2/13 | 43.28% |
| **`grid`（`top-6`，历史对照）** | 1,297,761 | 86.05% | 86.75% | 6.00 / 98,819 / 103,071（95.87%） / 0/20 | 0/5 | 50.33% | 6.00 / 27,688 / 28,607（96.79%） / 1/13 | 44.87% |
| **`v8`（`dynamic`，上一代单头）** | 1,057,210 | **91.47%** | 94.02% | 3.60 / 97,047 / 103,071（94.16%） / 0/20 | 2/5 | 49.72% | 3.23 / 27,578 / 28,607（96.40%） / 0/13 | 46.22% |
| **`v9_oof`（`prob_gap`，首版欠拟合）** | 1,062,122 | 83.20% | 88.46% | 2.40 / 89,092 / 103,071（86.44%） / 3/20 | 3/5 | 53.23% | 1.92 / 21,637 / 28,607（75.64%） / 5/13 | 42.22% |
| **`v10_oof`（`p>=0.03, gap=5.0` 保守档）** | 1,062,122 | 89.92% | **96.15%** | **3.04 / 94,079 / 103,071（91.28%） / 0/20** | 0/5 | 54.60% | **2.15 / 26,962 / 28,607（94.25%） / 1/13** | **47.63%** |
| **`v10_oof`（`p>=0.30, gap=5.0` 推荐档）** | 1,062,122 | 89.92% | **96.15%** | **1.64 / 93,090 / 103,071（90.32%） / 1/20** | **4/5** | **55.84%** | **2.15 / 26,962 / 28,607（94.25%） / 1/13** | **47.63%** |

---

## 2. 问题背景与数据契约

### 2.1 数据组织与划分
Tunnel B 共包含 **1,536 张 512×512 RGB 图像**，按采集帧组成 **128 组同步画面**。每组固定包含按 `ORDER` 排列的 12 路相机（[src/core/tile_geometry.py](file:///d:/Desktop/Tunnel/writeparper/src/core/tile_geometry.py)）：

```text
A  B  C  D    (row 0)
E  F  G  H    (row 1)
I  L  M  N    (row 2)
```

数据划分按完整画面组固定随机种子 `42` 锁定在 [manifest.json](file:///d:/Desktop/Tunnel/writeparper/data/processed/TACK_Tunnel_B/full_frames/manifest.json)：

| 划分 | 整帧数 | 阳性帧 / 阴性帧 | 相机图总数 | 阳性相机路数 | 角色说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| `train` | 90 | 82 / 8 | 1,080 | 196 (18.1%) | 模型训练与 5 折 OOF 校准集 |
| `val` | 25 | 20 / 5 | 300 | 43 (14.3%) | 独立验证集（禁止参与任何阈值拟合） |
| `test` | 13 | 13 / 0 | 156 | 24 (15.4%) | 测试开发集（无纯阴性帧，长期作为测试参照） |

### 2.2 决定架构设计的数据物理特征
1. **前景极度稀疏与尺度敏感**：训练集裂纹像素（标签值 `40`）占比仅约 `0.0884%`，阳性切块像素数跨度为 `2 ~ 19,238 px`（中位数 `731 px`）。大量发丝级细微裂纹在低分辨率整图预览或末端全局平均池化中会被直接抹平。
2. **结构性长条干扰物丰富**：原始多分类掩膜除 `0`（纯背景）和 `40`（裂纹）外，还包含大量 `160`（水渍）和 `200`（析出物），以及贯穿整图的隧道衬砌纵横向接缝、管线与螺栓。极易触发单相机分类器误报。
3. **帧内裂纹路数高度动态**：每帧阳性相机数从 `1` 到 `6` 路不等（仅 `1` 路阳性占 `39/128` 组，`2` 路 `33` 组，`3` 路 `21` 组，`4` 路 `17` 组）。固定 `top-6` 在单裂纹帧上必然白白送入 5 张空图；而固定 `top-3` 在 4 裂纹帧上又必然漏检。
4. **照明与几何方向约束**：隧道灯光与接缝具有明确空间方向性，一级训练只使用**整帧同步水平翻转**（同步重排 `3×4` 相机位置与掩膜），禁止破坏物理朝向的逐块独立增强或整帧 90° 旋转。

---

## 3. 技术路线演进与代表性尝试

整个一级选路方案经历了从“目标检测/粗掩膜”到“固定网格排序”，再到“局部证据感知 + 跨相机交互 + 双头解耦 OOF 校准”的四代演进：

```mermaid
flowchart TD
    S0["早期探索（已停止）: 整图单框 / 低分粗掩膜 / 多尺度框回归 / 独立块二分类"] -->|"细裂纹退化或误报过高"| G1
    G1["第一代基线 grid: MobileNetV3-Small + Avg/Max池化 + 3x4卷积"] -->|"全局池化损失极细局部信号, 无校准跳过"| E1
    E1["第二代 evidence_v1: 4x4密集裂纹热图监督 (161K)"] -->|"缺跨相机上下文与深层语义, test_win 74.36%"| CC1
    CC1["第三代 CrossCamera v1~v6: 跨相机Self-Attention + 成对排序"] -->|"Small主干/深层过拟合, 瓶颈 ~83%"| CC7
    CC7["CrossCamera v7~v8: Large[:13] + Dilated/Strip上下文 + 160/200辅助头"] -->|"val/test win 91.47%/94.02%, 但抠20帧+单帧抖动+单头泄露"| V9
    V9["v9_oof: 双头解耦 + 5折OOF + 90帧 + grad_accum=4 + EMA"] -->|"验证方向有效, 但575步欠拟合+BN单帧+prob_grid过高"| V10
    V10["v10_oof (当前主方案): batch_frames=4 + 65轮 + last_ema对齐 + 损失重平衡 + OOF下探"]
```

### 3.1 早期停止路径（为什么不能用检测框或独立二分类）
详细实验记录见 [docs/experiment_log.md](file:///d:/Desktop/Tunnel/writeparper/docs/experiment_log.md)：
- **低分辨率整图粗掩膜 / 单框 / 多尺度框回归**（`coarse_gate`、`multibox_gate_v2~v5`、`center_gate_v1`）：512×384 整图预览下，1–2 像素宽细裂纹回归框中心高度不稳定，候选框像素覆盖率长期低于 `2.3%`。
- **独立 12 块二分类**（`tile_gate_mobilenetv3_small`、`camera_classifier_*`）：单相机视野缺少整环对比信息，验证集 `90%/95%/100%` 召回目标下分别需送入 `7.38 / 9.08 / 11.92` 路（接近全覆盖）。

### 3.2 第一代保留基线：`grid`（`MobileNetV3SmallGridRanker`）
- **实现与权重**：[src/legacy/dynamic_roi.py](file:///d:/Desktop/Tunnel/writeparper/src/legacy/dynamic_roi.py#L31-L54)，[dynamic_roi_grid_v1/best.pt](file:///d:/Desktop/Tunnel/writeparper/outputs/runs/legacy/dynamic_roi_grid_v1/best.pt)（**1,297,761 参数**，一级均值延迟 `5.40 ms`）。
- **核心结构**：`MobileNetV3-Small` 提取 `16×16` 末端特征 -> 全局 `AvgPool + MaxPool`（`1152` 维）-> `Linear(1152→128)` -> 恢复为 `3×4` 空间网格叠加可学习位置编码 -> 两层 `3×3` 卷积交互邻域信息 -> 输出 12 个块 logits。
- **典型消融与停止尝试**（同源 `grid` 架构）：
  - `evidence`（V1.1，1,363,297 参数）：加入 `1/8` 尺度 `2×2` 局部池化，测试 `top-6` 召回反降至 `75.00%`（低于 `grid` 的 `91.67%`）。
  - `Pairwise v1` / `Mass v1` / `Utility v1`：直接加在全局池化上的排序/像素量/效用回归，测试 `top-6` Dice 仅 `39.91%~41.48%`（低于 `grid` `43.15%`）。
- **局限**：
  1. 末端 `16×16` 全局池化前没有任何 `4×4` 密集像素定位监督，极细裂纹易淹没（测试 `top-4` 仅 `87.54%`，漏 `2/13` 帧）；
  2. 没有纯阴性门控校准，在固定 `threshold` 动态选路下测试集漏检高达 `4/13` 帧（[v8 comparison.json](file:///d:/Desktop/Tunnel/writeparper/outputs/runs/stage1/cross_camera_ranker_v8/comparison.json)）。

### 3.3 第二代过渡：`evidence_v1`（`CameraEvidenceRanker`）
- **实现**：[src/legacy/camera_evidence.py](file:///d:/Desktop/Tunnel/writeparper/src/legacy/camera_evidence.py#L9-L25)（**161,221 参数**，延迟 `6.12 ms`）。
- **突破点**：首次引入 **1/4 分辨率（`128×128`）`4×4` 裂纹存在度（presence）与像素密度（density）密集监督**，再用 `topk` 统计量汇总相机得分。
- **局限**：无跨相机相对比较、无深层语义感受野，测试 `win_rate` 仅 `74.36%`，`top-4` 覆盖 `78.70%`（漏 `4/13` 帧）。

### 3.4 第三代演化：`CrossCamera v1 ~ v8`（跨相机注意力与空间上下文）
[src/stage1/camera_ranker.py](file:///d:/Desktop/Tunnel/writeparper/src/stage1/camera_ranker.py) 将 `LocalCrackEncoder` 密集局部证据与 `CrossCameraBlock`（置换等变多头自注意力）结合，历经 8 轮快速验证找到最关键的架构与辅助监督组合：

| 版本 | 关键结构/策略变化 | 参数量 | 验证 `win_rate` / `k4_cov` | 测试 `win_rate` / `k4_cov` | 核心发现 |
| --- | --- | ---: | ---: | ---: | --- |
| `v1` | `Small[:7]` FPN + `CrossCameraBlock`（70 帧训 / 20 帧校） | 373,512 | 82.43% / 88.69% | 83.33% / 88.96% | 证明跨相机注意力显著优于 `evidence_v1` |
| `v2` | 开启 `deep=True`（完整 Small 末端语义, 90 帧） | 1,274,664 | 82.17% / 90.62% | **72.65% / 51.10%** | `1152` 维全局深层池化在 90 帧上严重过拟合 |
| `v3~v6` | 保持 `Small` 调 `ohem`、`neg_frame`、`reverse_size`、`context_block` | 373K–415K | 72.6%~83.7% | 70.5%~79.9% | `Small[:7]` 表征容量见顶，难以区分接缝与真裂纹 |
| **`v7`** | **切换 `MobileNetV3-Large[:13]` + `LiteDilatedContext`（1/16 扩张卷积）** | 1,035,000 | **91.47% / 94.31%** | **93.59% / 96.40%** | 截断 Large 前 13 层兼具细纹理与抗过拟合，一举突破 93% |
| **`v8`** | **在 `v7` 上新增 `strip_context`（H/V 条带池化）+ `160/200` 干扰物辅助头** | 1,057,210 | **91.47% / 91.96%** | **94.02% / 95.83%** | 测试 `top-6` 达到 100%，验证 `dynamic` `3.60` 路 0 漏帧 |

#### `v8` 遗留的四大核心缺陷
尽管 `v8` 排序性能大幅领先，但在工程训练与门控机制上存在明显隐患：
1. **数据利用率低**：为留 `20` 帧（16 阳 + 4 阴）做阈值校准，永久丢弃了 `22%` 训练数据（仅剩 70 帧、其中仅 **4 帧纯阴性** 参与梯度更新）。
2. **单帧训练剧烈震荡**：每次 `step()` 仅看 `1` 帧（12 张图），`v8` 第 8~16 轮验证集 `k4_cov` 在 `0.9458 -> 0.8005 -> 0.7732 -> 0.9365` 间剧烈跳动。
3. **单头两用与跨相机污染**：同一输出 `scores` 既被 `tokens - frame_mean` 减均值做帧内相对排序，又被当作绝对概率门槛。导致纯阴性帧中只要有 1–2 路略偏离均值，得分就被推高到 `+6.2 ~ +7.8`（`v8 dynamic` 在验证集阴性帧仍误触发 `3/5`）。
4. **校准泄露与固定阈值僵化**：[benchmark_camera_cascade.py](file:///d:/Desktop/Tunnel/writeparper/scripts/cascade/benchmark_camera_cascade.py) 原先直接在 `val` 上扫描全部观测分值定阈值并回测 `val`（典型样本内泄露），且单一全局标量阈值无法根据每帧自身分数分布动态截断。

### 3.5 第四代重构：`v9_oof` 与 `v10_oof`
- **`v9_oof`（首版验证与诊断）**：首次实现双头解耦 + 5 折 OOF + 90 帧全量训练 + `grad_accum=4` + `ModelEMA` + Gap 截断。结果立竿见影地将训练波动标准差压低 **13 倍**（`0.0605 -> 0.0046`），验证阴性跳过升至 `3/5`。但同时暴露出 4 个 bug/瓶颈：
  1. `grad_accum=4` × 25 轮只有 `575` 次更新（仅为 `v8` 1,750 步的 1/3），导致 `loss=0.7352` 严重欠拟合；
  2. `grad_accum=4` 下 `BatchNorm` 仍逐帧（`B=1`）统计并每步更新 4 次；
  3. OOF 用末轮 EMA 权重拟合 Platt，最终却用 `val` 挑出来的第 17 轮 `best.pt` 做主评测，产生 epoch 错位；
  4. `prob_grid` 下限设在 `0.15`，高于真实细小裂纹校准后验（`0.05~0.12`），迫使 OOF 关闭了 Gap。
- **`v10_oof`（当前定型主方案）**：在保持编码器参数体量不变（1,062,122 参数，仅比 `v8` 多 4,912 个概率头参数）的基础上，彻底修复上述全部问题，达到排序能力与动态门控效果的双重最优。

---

## 4. `v10_oof` 核心架构与训练/校准全流程

### 4.1 网络数据流与双头解耦架构

实现位于 [src/stage1/camera_ranker.py](file:///d:/Desktop/Tunnel/writeparper/src/stage1/camera_ranker.py) 的 `CrossCameraEvidenceRanker(..., dual_head=True)`：

```mermaid
flowchart LR
    Input["输入帧 [B, 12, 3, 512, 512]"] --> Enc["LocalCrackEncoder (MobileNetV3-Large[:13] + FPN)"]
    Enc --> Ctx["1/16 LiteDilatedContext + H/V Strip Pooling"]
    Ctx --> Fuse["1/4 尺度融合特征 fused [B*12, 72, 128, 128]"]
    Fuse --> Dense["dense [B*12, 2, 128, 128] (presence + density)"]
    Fuse --> Dist["训练辅助头 distractor_head (160/200 监督, 推理零开销)"]
    Dense --> Stats["14维局部证据统计 stats + 注意力图 attn"]
    Fuse --> Pool["Avg / Max / Attn 三路池化 [B*12, 216]"]
    Pool --> Cat["拼接 [230维] -> self.proj -> tokens_abs [B, 12, 96]"]
    Stats --> Cat

    Cat --> ProbBranch["Head 2 (独立分支, 无跨相机交互): prob_head(tokens_abs) + 0.25*skip(stats)"]
    ProbBranch --> Platt["OOF Platt Scaling: sigmoid(logit * 0.2024 - 0.2095) -> p_crack"]

    Cat --> RelBranch["tokens_abs - frame_mean -> rel_proj -> 2层 CrossCameraBlock"]
    RelBranch --> RankHead["Head 1 (相对排序分支): head(norm(tokens)) + 0.25*skip(stats) -> rank_scores"]
```

关键结构设计要点：
1. **截断主干与条带上下文**：取 `MobileNetV3-Large.features[:13]`（`tap_indices=(3, 6, 12)`，通道 `24, 40, 112`），横向投影至 `24` 通道形成 FPN；在 `1/16`（`32×32`）特征上经过扩张卷积（`d=1, d=3, dw7×7`）和**水平/垂直 1D 条带池化（`strip_context`）**，显式捕捉贯穿图像的管线与衬砌接缝，避免把长直结构误判为裂纹。
2. **局部密集监督与推理零开销**：`dense` 在 `128×128`（每格对应原图 `4×4` 像素）预测裂纹存在度 `presence` 与对数像素量 `density`；训练期额外用 `distractor_head` 监督水渍（`160`）与析出物（`200`）塑形融合特征，推理阶段自动跳过该分支。
3. **双头严格解耦不变量**：
   - **排序头 `rank_scores`**：引入 `tokens_abs - frame_mean` 与两层 `CrossCameraBlock`（4 头自注意力 + FFN），专门放大同帧 12 路之间的细微差异。
   - **独立概率头 `prob_logits`**：`LayerNorm(96) → Linear(96, 48) → GELU → Linear(48, 1) + 0.25 × Linear(14, 1)`。已通过单元测试 [test_dual_head_independence_calibration_and_gap_gating](file:///d:/Desktop/Tunnel/writeparper/tests/test_camera_cascade.py#L77-L115) 严格验证：**替换同帧其他 11 路任意图像时，当前相机的 `prob_logits` 数值完全不变**。

### 4.2 多头平衡损失函数

实现位于 [scripts/stage1/train_cross_camera_ranker.py](file:///d:/Desktop/Tunnel/writeparper/scripts/stage1/train_cross_camera_ranker.py#L55-L162) 的 `ranking_and_evidence_loss`：

1. **像素级局部证据损失 `local`**（展平全部 `B × 12` 路）：
   - `presence`：正负像素格分别归一化 BCE + `160/200` 干扰区域负样本 `2.0×` 加权（`distractor_neg_boost=1.0`）+ Top-64 困难负样本 OHEM（权重 `0.5`）；
   - `density`：阳性格点 `0.5 × SmoothL1(density, log1p(count))`；
   - `distractor`：`0.5 ×` 水渍/析出物二分类辅助 BCE。
2. **独立概率头损失（真先验无偏监督）**：
   - 使用 **无类别重加权的相机级 `BCEWithLogitsLoss`**（权重 `prob_loss_weight=2.0`），直接拟合训练集中 `18.1%` 的真实阳性先验分布，不人为扭曲对数几率。
3. **排序头损失（严格逐帧计算 + 轻量锚定）**：
   - **逐帧成对排序损失（禁止跨帧比较）**：对 batch 内每个含正有负的帧，按小裂纹反比例加权（`1 + 3 / (1 + px/32)`，`reverse_size_weight=True`）计算全对偶 `softplus(1 + neg - pos)` 与 Top-3 困难负样本对偶损失；
   - **轻量正负锚定（`rank_bce_weight=0.25`）+ 幅度正则（`1e-3 * scores²`）**：使 8 帧纯阴性帧也对 `CrossCameraBlock` 提供尺度约束，保持跨帧断崖 Gap 尺度一致。

### 4.3 多帧向量化训练与 EMA 稳定化

- **真实多帧批量 `batch_frames=4`**：单步将 `4` 帧（`48` 张 512×512 图像）以 `channels_last` + `bfloat16` 混合精度一次送入编码器（RTX 5070 Ti 实测峰值显存 `6.59 / 12.82 GB`）。`BatchNorm2d` 跨 4 帧统计均值方差且每步仅更新一次 `running_mean/var`，彻底解决单帧 BN 漂移。
- **充分收敛与调度**：`AdamW`（`lr=5e-4, weight_decay=1e-3`），2 轮线性预热 + 余弦退火至 `0.1 × lr` 共 **65 轮**（约 `1,495` 次参数更新，对齐 `v8` 的 `1,750` 步量级）。
- **权重与缓冲区滑动平均（`ModelEMA`）**：[src/core/experiment.py](file:///d:/Desktop/Tunnel/writeparper/src/core/experiment.py#L9-L33) 以 `decay=0.97`（带步数预热 `min(0.97, (1+t)/(10+t))`）同步平滑所有可训练参数与浮点型 BN 缓冲区。训练第 50~65 轮验证集 `win_rate` 标准差稳定至 `0.0027`。

### 4.4 5 折分层 OOF 校准与概率+Gap 动态门控

训练脚本执行 **两阶段无泄漏流程**：
1. **阶段一（5 折分层 OOF 校准）**：
   - 将全部 `90` 帧 `train` 按整帧阳性/阴性分层划分为 5 折（每折 18 帧，含 16–17 阳 + 1–2 阴）。
   - 每折仅用另外 4 折（72 帧）独立训练 65 轮，**绝不使用 `val` 或 `test` 做早停**，直接用末轮 EMA 模型输出该折 18 帧的折外 `(rank_scores, prob_logits)`，拼满全部 **90 帧（1,080 路相机）OOF 预测**。
   - **OOF Platt Scaling**：在 1,080 个 OOF `prob_logits` 上用 L-BFGS 拟合全局单调线性校准（[fit_platt_scaling](file:///d:/Desktop/Tunnel/writeparper/scripts/cascade/benchmark_camera_cascade.py#L102-L123)）：
     - `v10_oof` 拟合结果：**`scale = 0.2024`，`bias = -0.2095`**；
     - 校准效果：NLL `1.0004 → 0.3320`，Brier `0.1093 → 0.0944`，**ECE `0.1098 → 0.0137`**。
   - **OOF 联合门控网格搜索**：在 `prob_grid=(0.03..0.40) × gap_grid=(None, 1.0..5.0) × ('first', 'largest')` 上按 `(漏帧数, 阴性误触发帧数, -覆盖率, 平均路数)` 搜索冻结操作点。
2. **阶段二（100% 全量 90 帧训练与同规则部署）**：
   - 用全部 `90` 帧（82 阳 + 8 阴）从头训练 65 轮，将 OOF Platt 参数和冻结操作点写入同为末轮 EMA 规则的 **`last_ema.pt`** 作为主评估与部署检查点。

#### 运行时路由规则（[src/cascade/camera_cascade.py](file:///d:/Desktop/Tunnel/writeparper/src/cascade/camera_cascade.py#L42-L130)）
对单帧 12 路相机输出 `(rank_scores, probs)`：
1. **帧内降序排列**：按 `rank_scores` 降序得到排名索引 `order[0..11]`；
2. **断崖截断（Gap Cliff）**：从第 1 名往下检查相邻分差 $g_i = s_{(i)} - s_{(i+1)}$，在 `'first'` 模式下找到第一个 $g_i \ge \text{gap\_threshold}$ 的位置停止（仅保留前 $i+1$ 名，上限 `max_cameras=6`）；
3. **独立概率过滤**：再与 `probs >= prob_threshold` 取交集。若整帧所有相机（尤其纯阴性帧）校准概率均低于 `prob_threshold`，则直接返回空列表 `[]`，**零路跳过二级分割**。

---

## 5. 二级精细分割与重建协议

所有一级路线均对接同一个冻结二级模型 `MobileNetV3LargeRefineUNet`（[src/stage2/mobilenet_unet.py](file:///d:/Desktop/Tunnel/writeparper/src/stage2/mobilenet_unet.py)，权重 [tack_mobilenetv3_large_refine_v1/best.pt](file:///d:/Desktop/Tunnel/writeparper/outputs/runs/stage2/tack_mobilenetv3_large_refine_v1/best.pt)，**1,284,689 参数**）：
- 编码器采用 ImageNet V2 预训练 `MobileNetV3-Large` 五级特征（`1/2` 至 `1/32`）；
- 解码器通过双线性上采样与 `SeparableBlock`（两组 3×3 depthwise + 1×1 pointwise）逐级融合 skip 特征至 `512×512` 全分辨率，并附加全分辨率 `refine` 细化块后输出 `1×512×512` logit（`sigmoid >= 0.5` 为裂纹前景）；
- 推理时仅对一级选出的相机以 `batch_size=6` 运行二级分割，掩膜按原相机 ID 返回（展示时无缩放回填 `2048×1536` 坐标网格）。

---

## 6. 量化对比与直观视觉诊断

### 6.1 `v10_oof` 两种冻结运行档位的权衡选择
在 `v10_oof` 中，4/5 个验证集纯阴性帧的最大校准概率分布在 **`0.082 ~ 0.104`**（源于校准后的纯背景自然基线）：

- **`p >= 0.03, gap=5.0`（OOF 自动最优保守档）**：
  - 因为 `0.03` 低于纯背景 `0.08~0.10` 基线，在平缓纯阴性帧上不会拦截（验证 `0/5` 跳过），按上限送 `6` 路；但在阳性帧上依靠 `gap=5.0` 断崖将验证平均路数压至 `3.04` 路，实现 **`0/20` 整帧零漏检**（验证 Dice `54.60%`）。
- **`p >= 0.30, gap=5.0`（推荐工程主档）**：
  - 将纯阴性基线 `0.08~0.10` 全部挡在门外，跳过 **`4/5` 验证阴性帧**（仅 1 帧共 3 路误送）；
  - 验证平均仅送 **`1.64` 路**（比 `v8 dynamic` `3.60` 路减少 **54%** 送检计算量），依然保持 `90.32%` 候选覆盖与全场最高 **`55.84%` 验证 Dice**（代价仅验证 `1/20` 极微弱帧漏检）；
  - 测试开发集（13 帧）上与 `p>=0.03` 结果完全一致：**平均 `2.15` 路、覆盖 `94.25%`、Dice `47.63%`**（误送总路数从 `grid` 的 `34` 路、`v8` 的 `22` 路降至仅 **`8` 路**）。

### 6.2 典型测试与验证帧视觉实证
完整 38 帧（13 测试 + 25 验证）12 路排序对比图保存在 [outputs/reports/stage1/cross_camera_v10_compare/index.md](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/stage1/cross_camera_v10_compare/index.md)：
- **多裂纹精确全中 + 断崖砍尾**（[test_TB_Camera4_000628.jpg](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/stage1/cross_camera_v10_compare/test_TB_Camera4_000628.jpg)）：4 路阳性排前 4（`s=6.0..5.1, p=0.86`），第 5 名骤降至 `s=-3.9, p=0.11`，`9.0` 分断崖 0 误送全中。
- **双/单裂纹精准截断**（[test_TB_Camera4_001237.jpg](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/stage1/cross_camera_v10_compare/test_TB_Camera4_001237.jpg)、[test_TB_Camera3_001322.jpg](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/stage1/cross_camera_v10_compare/test_TB_Camera3_001322.jpg)）：`v10_oof` 在第 1–2 名后出现 `5.8~9.6` 分断崖精准停下，避免把后续干扰图送入二级。
- **纯阴性帧拦截分水岭**（[val_TB_Camera3_000275.jpg](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/stage1/cross_camera_v10_compare/val_TB_Camera3_000275.jpg)）：12 路独立概率全部落在 `p=0.08`，`p>=0.30` 直接整帧 0 路跳过，而 `p>=0.03` 因阈值低于背景基线白送 6 路。

---

## 7. 已知边界与后续方向

1. **数据集规模与盲测限制**：`test`（13 帧，无纯阴性帧）已作为测试开发集多轮参与模型演进，正式泛化验收与阴性误报率评估必须依赖新增独立留出隧道数据；当前所有延迟数据均基于主机 RTX 5070 Ti（`eager FP32 + TF32`）测量，不直接等价于端侧设备时延。
2. **残余强干扰阴性帧（`1/5`）**：验证集仍有 1 帧强干扰阴性帧（`neg_frame_max=0.774`）触发概率门，后续可结合更大规模真实负样本池或端到端二级空掩膜反馈进一步压低。
3. **OOF 最小漏检与阴性过滤的联合目标**：当前 `prob_grid` 下限 `0.03` 会导致无干扰背景失效，后续可将默认 OOF 搜索下限直接锁定在背景基线之上（如 `prob_grid >= 0.12` 或引入 `negative_triggered_frames` 约束），使 OOF 自动选择同时兼顾低漏检与阴性跳过。

---

## 8. 复现、验证与可视化命令手册

在项目根目录使用 Python 3.12 环境（`.venv` 对应依赖）运行：

```powershell
# 1. 全量单元测试（22 项，含双头独立性、Gap 截断、ModelEMA、Platt 与多帧 batch 验证）
$env:PYTHONPATH=".venv\Lib\site-packages"
& "C:\Users\zz\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" -m unittest discover -s tests -v

# 2. 复现 v10_oof 训练（5 折 OOF + 90 帧全量 + batch_frames=4 + 65 轮 + EMA）
& "C:\Users\zz\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" scripts\train_cross_camera_ranker.py `
  --output outputs\runs\cross_camera_ranker_v10_oof_repro `
  --backbone large --context-block --strip-context `
  --distractor-weight 0.5 --distractor-neg-boost 1.0 `
  --ohem-weight 0.5 --reverse-size-weight `
  --dual-head --prob-loss-weight 2.0 --rank-bce-weight 0.25 `
  --batch-frames 4 --grad-accum 1 --ema-decay 0.97 --warmup-epochs 2 `
  --oof-folds 5 --epochs 65 --lr 5e-4

# 3. 冻结检查点无泄漏级联评测（验证集 + 测试开发集）
& "C:\Users\zz\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" scripts\benchmark_camera_cascade.py `
  --checkpoint outputs\runs\cross_camera_ranker_v10_oof\last_ema.pt `
  --output outputs\reports\camera_cascade_v10_oof_repro.json

# 4. 生成多模型 12 路排序与门控直观对比图
& "C:\Users\zz\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" scripts\visualize_camera_cascade_comparison.py `
  --output outputs\reports\cross_camera_v10_compare --splits test val
```
