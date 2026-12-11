# `v11` 一级轻量主干挡位消融与速度-精度权衡报告

> **实验分支**：`v11`（基于 `exp/stage1-v10` 提交 `bb886c4` 切出）  
> **实验日期**：2026-12-05  
> **核心问题**：`MobileNetV3-Large[:13]` 在 `v10_oof` 中是否冗余？有哪些轻量/中等挡位可用？在保持 `v10` 无泄漏 5 折 OOF 配方下能否在提速的同时维持相近效果？

---

## 1. 总结结论

1. **端到端瓶颈已转移至 Stage-1**：在 RTX 5070 Ti 上，`v10_oof` 将二级送检路数压至约 `2` 路（`MobileNetV3LargeRefineUNet` 仅需 **`8.10 ms`**），而一级 `large[:13]` 耗时 **`19.85 ms`**（占端到端 GPU 推理时间的 **~70%**）。
2. **`MobileNetV3-Large` 与跨模型族可选挡位全景**：
   - **MobileNetV3 内部**：无独立“Medium”命名模型；官方预训练仅提供 `Large 1.0` 与 `Small 1.0`（`width_mult=0.75/0.5` 无官方 ImageNet 权重）。在 `LocalCrackEncoder` 的 `1/4 + 1/8 + 1/16` 金字塔下，可沿 `Large[:13] → Large[:11] → Large[:9]` 与 `Small[:9] → Small[:7]` 截断。
   - **跨模型族中等算力挡位**：`ShuffleNetV2_x1_0`（截断至 `stage3`, `1/16`）算量仅 **`5.54 GMACs`**（`v10` 的 `58%`）、无 SE 小核碎片化且自带 ImageNet 预训练，是最有代表性的跨族中等挡位。
3. **三组严格同配方 `v11` 实验定论**：
   - **`small_p9` (`small[:9]`) 极速但容量封顶**：Stage-1 提速 **2.4×**（`8.19 ms`），但即使套用完整 `v10` 训练配方，验证/测试 `win_rate` 仍仅 **`79.33% / 86.75%`**，证明早期 `v1~v6` 的 ~83% 瓶颈源于 `Small` 浅层通道过窄（`1/4` 仅 16ch、`1/8` 仅 24ch）。
   - **`large_p9` (`large[:9]`) 减参不减时**：砍掉 63% 参数（`396,826`），但受限于 `Large` 前半段高分辨率 `5×5` + SE 算子开销，同会话 Stage-1 仅快 `0.5~3.1 ms`（`19.32 ms` / 独立测 `16.66 ms`），同时 `win_rate` 跌至 `86.56% / 92.74%`，性价比不佳。
   - **`shufflenet_x1_0` 是速度-精度最均衡的轻量主干**：参数减半（`549,406`，-48%），Stage-1 降至 **`11.21 ms`**（提速 **1.77×** / `-43.5%`），`test win_rate = 93.16%`、`test top-6` 覆盖 **`99.76%`**，验证集纯阴性跳过保持 **`4/5`**；主要短板是在 `val` 强干扰帧 `TB_Camera4_000662` 上被 row-2 干扰误导导致验证覆盖率下降（`69.81%` vs `v10` `90.32%`）。
   - **当前选型建议**：精度优先场景仍保留 **`v10_oof`（`large[:13]`）** 为主线推荐；若部署对 Stage-1 时延敏感（要求 `<= 12 ms`），可选 **`v11_shufflenet_x1_0_oof`** 作为轻量候选（后续若需追平 `v10` 在困难干扰帧上的判别力，可在此基础上做同折教师蒸馏或去掉 `maxpool` 改用步长卷积）。

---

## 2. 主干挡位静态复杂度与实测横向对比

### 2.1 主干本身（12 路 `512×512` 输入，RTX 5070 Ti）

| 主干方案 | 三尺度输出 (`1/4, 1/8, 1/16`) | 主干参数量 | 12 路计算量 (GMACs) | ImageNet 预训练 | 独立主干 FP32 (ms) |
| --- | --- | ---: | ---: | --- | ---: |
| `small` (`small[:7]`) | `16, 24, 40` | 138,752 | 1.82 | 有 (V1) | 3.37 |
| `small_p9` (`small[:9]`) | `16, 24, 48` | 190,520 | 2.20 | 有 (V1) | 3.85 |
| **`shufflenet_x1_0`** | `24, 116, 232` | **275,068** | **5.54** | **有 (V1)** | **7.46** |
| `large_p9` (`large[:9]`) | `24, 40, 80` | 127,960 | 5.64 | 有 (V2) | 11.20 |
| `large_p11` (`large[:11]`) | `24, 40, 80` | 191,944 | 6.40 | 有 (V2) | 14.94 |
| `large[:13]` (`v10` 基线) | `24, 40, 112` | 792,488 | 9.52 | 有 (V2) | 17.68 |

### 2.2 完整 Stage-1 模型同配方（5 折 OOF + 65 轮 EMA）实测效果

> 下表 Stage-1 时延在同会话下统一使用 `measure_stage1_latency`（`eager FP32`, warmup=15, repeats=60）测量；所有运行均复用 [train_cross_camera_ranker.py](file:///d:/Desktop/Tunnel/writeparper/scripts/stage1/train_cross_camera_ranker.py) 的完全一致超参数。

| 模型版本 (`last_ema.pt`) | 总参数量 | Stage-1 FP32 (`mean / p95`) | 验证 `win_rate` | 测试 `win_rate` | 验证 `top-6` 覆盖 | 测试 `top-6` 覆盖 | 门控 (`p>=0.30, gap=5.0`) 验证 路数/覆盖/漏帧/阴性跳过/Dice | 门控 (`p>=0.30, gap=5.0`) 测试 路数/覆盖/漏帧/Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **`v10_oof` (`large[:13]`)** | 1,062,122 | `19.85 / 23.22 ms` | **89.92%** | **96.15%** | **97.97%** | 100.00% | **1.64 / 90.32% / 1/20 / 4/5 / 55.84%** | **2.15 / 94.25% / 1/13 / 47.63%** |
| **`v11_shufflenet_x1_0_oof`** | 549,406 (-48%) | **`11.21 / 12.54 ms`** (-44%) | 86.30% | 93.16% | 85.09% | **99.76%** | 1.96 / 68.85% / 2/20 / **4/5** / 45.46% | 1.77 / 88.85% / 3/13 / **48.53%** |
| `v11_large_p9_oof` | 396,826 (-63%) | `19.32 / 23.34 ms` (-3%) | 86.56% | 92.74% | 96.44% | 96.64% | 1.76 / 80.91% / 3/20 / **4/5** / 48.66% | 1.69 / 87.05% / 3/13 / **49.11%** |
| `v11_small_p9_oof` | 458,042 (-57%) | **`8.19 / 9.05 ms`** (-59%) | 79.33% | 86.75% | 78.07% | 96.40% | 1.88 / 69.03% / 4/20 / 2/5 / 50.84% | 1.54 / 69.17% / 5/13 / 40.78% |

> **补充参考（`p>=0.15, gap=5.0` 阈值对标）**：在验证纯阴性帧背景基线（4/5 帧 `<= 0.144`）之上将门槛放宽至 `0.15` 时：
> - `v11_shufflenet_x1_0_oof` 维持 **`4/5`** 阴性跳过，验证漏帧降至 **`1/20`**（平均 `2.04` 路，Dice `45.50%`）；
> - `v11_large_p9_oof` 维持 **`4/5`** 阴性跳过（平均 `2.00` 路，覆盖 `82.49%`，漏帧 `3/20`，Dice `48.95%`）；
> - `v11_small_p9_oof` 阴性跳过仍为 `2/5`（漏帧 `3/20`）。

---

## 3. 典型退化病例与机制剖析

对验证集逐帧误差分析表明，`v11_shufflenet_x1_0_oof` 验证集覆盖率偏低几乎集中于单帧 **`TB_Camera4_000662`**（总裂纹像素 `22,995 px`，真值位于第 0 行 `A/B/C/D` 四路）：
- `v10_oof` 将 `C/D/B` 排在前 3（`s = 4.22 / 4.20 / 4.13`, `p ≈ 0.80`），成功压制第 2 行干扰 `L`（`s = -2.53`, `p = 0.218`）；
- `v11_shufflenet_x1_0_oof` 将无裂纹干扰块 `L/I` 排在第 1–2（`s = 3.23 / 2.58`, `p = 0.525 / 0.430`），随后出现 `>5.0` 断崖截断，直接丢掉了后面真正的裂纹块 `C/B/D`；
- `v11_large_p9_oof` 同样对 `L`（`s = 4.90`, `p = 0.658`）和 `M`（`s = 3.49`, `p = 0.473`）产生高分误判。

这说明 `MobileNetV3-Large[:13]` 末端 `idx 9..12`（`80→112ch`, 672 维扩张与 SE 通道重标定）在处理**强结构干扰与真裂纹共存帧**时仍提供了关键的语义区分裕量。

---

## 4. 产物与复现索引

- 模型实现：[src/stage1/camera_ranker.py](file:///d:/Desktop/Tunnel/writeparper/src/stage1/camera_ranker.py)（支持 `small`, `small_p9`, `large_p9`, `large_p11`, `large`, `shufflenet_x1_0`）
- 训练权重与日志：
  - [cross_camera_ranker_v11_small_p9_oof](file:///d:/Desktop/Tunnel/writeparper/outputs/runs/stage1/cross_camera_ranker_v11_small_p9_oof/comparison.json)
  - [cross_camera_ranker_v11_large_p9_oof](file:///d:/Desktop/Tunnel/writeparper/outputs/runs/stage1/cross_camera_ranker_v11_large_p9_oof/comparison.json)
  - [cross_camera_ranker_v11_shufflenet_x1_0_oof](file:///d:/Desktop/Tunnel/writeparper/outputs/runs/stage1/cross_camera_ranker_v11_shufflenet_x1_0_oof/comparison.json)
- 正式级联评测报告：
  - [camera_cascade_v11_small_p9_oof.json](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/cascade/camera_cascade_v11_small_p9_oof.json)
  - [camera_cascade_v11_large_p9_oof.json](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/cascade/camera_cascade_v11_large_p9_oof.json)
  - [camera_cascade_v11_shufflenet_x1_0_oof.json](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/cascade/camera_cascade_v11_shufflenet_x1_0_oof.json)
- 多模型直观对比图集：[outputs/reports/stage1/cross_camera_v11_compare/index.md](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/stage1/cross_camera_v11_compare/index.md)
