# 第二层轻量高性能裂纹分割 `CrackHybridUNet` 技术报告（基于 `exp/stage1-v10`）

> **文档状态**：2026-12-06 定稿（基于 `exp/stage1-v10` 分支现行代码与实测报告整理）。  
> **适用范围**：与冻结一级方案 **`v10_oof`**（[cross_camera_ranker_v10_oof/last_ema.pt](file:///d:/Desktop/Tunnel/writeparper/outputs/runs/stage1/cross_camera_ranker_v10_oof/last_ema.pt)）无缝对接的独立可插拔 `512×512` 第二层精细分割器。

---

## 1. 核心目标与总体结论

在 `v10_oof` 将每帧二级送检路数压缩至 `1.64` 路（验证）/ `2.15` 路（测试）后，原默认二级 [MobileNetV3LargeRefineUNet](file:///d:/Desktop/Tunnel/writeparper/src/stage2/mobilenet_unet.py#L85-L109)（`1.285M` 参数）成为系统端到端精度的主要瓶颈：其独立验证/测试 Dice 仅 `46.62% / 41.76%`，并在 **75.49%（`194/257`）验证阴性切块** 与 **68.18%（`90/132`）测试阴性切块** 上触发假阳性。

基于对 `TACK_Tunnel_B` 数据集物理特征与 `RefineUNet` 误差结构的实测剖析，我们设计并实现了独立可插拔的 **`CrackHybridUNet`**（[src/stage2/crack_segmenter.py](file:///d:/Desktop/Tunnel/writeparper/src/stage2/crack_segmenter.py)，**`2,032,956` 参数**，仅为 `24.44M ResNet34UNet` 的 **1/12**），在不破坏两级接口与无泄漏校验原则下实现全面突破：

| 二级模型 / 版本 | 参数量 | 验证 Dice / Prec / Rec | 验证阴性误报块 | 测试 Dice / Prec / Rec | 测试阴性误报块 | 挂接 `v10_oof (p>=0.3, gap=5)` 验证 Dice / Rec | 挂接 `v10_oof` 测试 Dice / Rec |
| --- | ---: | --- | ---: | --- | ---: | --- | --- |
| `MobileNetV3LargeRefineUNet`（旧默认） | 1.285M | `46.62% / 39.35% / 57.18%` | `194/257 (75.5%)` | `41.76% / 36.20% / 49.36%` | `90/132 (68.2%)` | `55.84% / 54.52%` | `47.63% / 47.49%` |
| `ResNet34UNet`（重型对照） | 24.44M | `54.68% / 49.67% / 60.81%` | `107/257 (41.6%)` | `41.64% / 34.68% / 52.10%` | `40/132 (30.3%)` | - | - |
| `CrackHybridUNet v1`（`db=1.0`, 无 OOF 门控） | 2.070M | `58.78% / 53.26% / 65.56%` | `34/257 (13.2%)` | **`51.73% / 48.39% / 55.56%`** | `10/132 (7.6%)` | `61.68% / 63.96%` | **`52.11% / 55.51%`** |
| `CrackHybridUNet v2`（`db=2.0`, 提速头, 无 OOF） | 2.033M | `59.47% / 63.90% / 55.62%` | `32/257 (12.5%)` | `50.67% / 48.51% / 53.03%` | `12/132 (9.1%)` | `61.62% / 54.33%` | `51.33% / 52.70%` |
| `CrackHybridUNet v3_oof`（`tile_th=0.30` 零阴性档） | 2.033M | `56.99% / 59.06% / 55.07%` | **`10/257 (3.9%)`** | `47.88% / 42.80% / 54.34%` | **`5/132 (3.8%)`** | `59.77% / 54.69%`（**`0/5` 阴性帧**） | `47.90% / 53.52%` |
| **`CrackHybridUNet v4_oof`（推荐主档 `pix=0.40, tile=0.10`）** | **2.033M** | **`59.54% / 59.89% / 59.20%`** | `40/257 (15.6%)` | `46.33% / 42.24% / 51.31%` | `12/132 (9.1%)` | **`62.74% / 58.46%`** | `47.56% / 50.89%` |

---

## 2. 基于数据集真实观察的问题定位

对 `TACK_Tunnel_B` 训练集（1,080 块）与验证集（300 块）的逐像素、逐样本解剖直接决定了模型与损失设计：

1. **纯灰度 + 强光照跨度（`mean 40.1 ~ 205.0`, `std 12.9 ~ 52.0`）**：抽检 200 张训练图 `max(|R-G|+|G-B|) = 0.0`；极暗阴影与过曝白斑并存。
2. **极细发丝占比高（`51.4%` 裂纹像素线宽 `<= 2–3px`, `74.9%` `<= 4–5px`）**：主方向水平 `53.6%`、垂直 `37.5%`、斜向 `8.9%`；部分裂纹紧贴水平管片接缝边缘（如 `TB_Camera4_000662_B`）。
3. **高体量水渍/析出物干扰与纯 `0` 管道/接缝诱发大量虚警**：
   - 训练集水渍（`160`）总像素 `1,104,711`（裂纹的 `4.4×`）、析出物（`200`）`811,681`（裂纹的 `3.2×`）；
   - 验证集上，旧 `RefineUNet` 阳性各尺寸段 Dice 与 `ResNet34UNet` 相近，其 `8.1` 个百分点差距几乎全来自阴性块误报（`58,758` FP px，其中 `42,028` px 落在 `168/227` 张纯 `0` 管道/波纹软管/贯通接缝背景块，`16,624` px 集中于仅 `5` 张含 `160` 水渍的阴性块；超过一半阴性块最大概率 `>= 0.998`）。
4. **旧训练损失梯度失配**：`BCE.mean()` 将阴性块数百像素的管道/接缝误报稀释在 `262,144` 个背景像素中，且 `Dice` 仅计算阳性图，导致模型对管道与水渍误报几乎无直接梯度惩罚。

---

## 3. 模型结构与训练策略设计

### 3.1 `CrackHybridUNet` 网络结构（[src/stage2/crack_segmenter.py](file:///d:/Desktop/Tunnel/writeparper/src/stage2/crack_segmenter.py)）
- **无参灰度照明规范化 + 黑帽暗谷细支路 `IlluminationDetailStem`（`1/1` & `1/2`）**：
  - 使用 `replicate` 边界填充（防止破坏 `edge_touch` 贴边裂纹），从原图直接提取 `[归一化灰度 I, 局部去光照对比 I - avg_pool(I, 15), 形态学黑帽 close(I, 9) - I]`，以 `1/1 (16ch)` 和 `1/2 (24ch)` 跳过编码器首层下采样直接保留 `1–3px` 暗细裂纹细节。
- **本地缓存编码器**：`MobileNetV3-Large[:14]`（`IMAGENET1K_V2` 本地缓存，`1.22M` 参数）提供 `1/2 ~ 1/32` 多尺度语义。
- **非局部管缝消歧模块 `GlobalSelfAttention2D` (`1/32`) + `LiteDilatedContext(strip=True)` (`1/16, 1/32`)**：
  - 在 `1/32`（`16×16 = 256` tokens, `128ch`）引入 2 层 2D 正余弦位置编码自注意力 + H/V 1D 条带池化，在整块 `512×512` 全局视野内辨识圆柱竖直管道、周期波纹软管与贯通水平接缝。
- **各向异性与注意力解码器**：`1/16 ~ 1/4` 使用 `StripSCSEBlock`（`3×3` + 并行 `1×5 / 5×1` 条带卷积 + `scSE` 空间通道注意力），`1/2` 与 `1/1` 采用硬件友好的 `FastRefineBlock`（`1×1 + 3×3`），在保持精度同时比双 `3×3` 方案提速 ~40%。
- **推理零开销辅助分支 + 轻量 `tile_head`**：训练辅助头 `aux_crack_head`（`1/4`）与 `distractor_head`（`1/4` `160/200`）仅训练期触发；`tile_head`（~23K 参数）通过 5 折分组 OOF 校准 `Platt Scaling` 与 `(pixel_threshold, tile_threshold)` 门控。

### 3.2 数据增强、采样与损失（[src/core/dataset.py](file:///d:/Desktop/Tunnel/writeparper/src/core/dataset.py)、[src/core/losses.py](file:///d:/Desktop/Tunnel/writeparper/src/core/losses.py)）
- **灰度与方向增强**：针对纯灰度与 `40~205` 光照跨度采用 Gamma/对比度/亮度扰动；并在 `Ablation 1` 中验证 `196` 张阳性块上关闭 90° 旋转会导致过拟合，因而最终主线保留 `H-flip + 0/90/180/270` 旋转以增强多方向管缝与裂纹泛化。
- **困难阴性感知采样**：训练采样将含 `160` 水渍与 `200` 析出物的阴性块权重分别提升 `3.0×` 与 `2.0×`。
- **复合损失 `stage2_composite_loss`**：
  - **逐图归一化前景 + OHEM 背景 + `160/200` 惩罚 BCE**：正样本按每张图自身裂纹像素数独立归一化（防止 `10,000 px` 大裂纹淹没 `50 px` 微细裂纹），负样本在全局均值基础上叠加 `0.20 × Top-2048` 困难背景 OHEM 及 `160` 水渍 `3.0×` 加权；
  - **`Focal-Tversky` (`0.40/0.60, γ=0.75`) + `Soft-clDice` (`0.25`)**：保护 `1–3px` 细裂纹中心线拓扑连续性；
  - **多尺度辅助监督**：`1/4` `max_pool2d` 下采样掩膜（保证 1px 裂纹不丢失）+ `160/200` 辅助头 + 无重加权切块级 `tile_head` BCE。

---

## 4. 分段效果、算力与导出一致性实测

### 4.1 典型难例逐块对比（验证集）
- `TB_Camera9_000398_D`（重度水渍阴性）：`RefineUNet` FP **`8,872` px** → `v4_oof` FP **`385` px**（降低 **23×**）；
- `TB_Camera9_000398_B`（水渍阴性）：`RefineUNet` FP **`8,110` px** → `v4_oof` FP **`1,102` px**（降低 **7.4×**）；
- `TB_Camera3_001236_I`（竖直管道+波纹软管阴性）：`RefineUNet` FP **`1,189` px** → `v4_oof` FP **`0` px**；
- `TB_Camera4_000035_F`（T 型管道/接缝阴性）：`RefineUNet` FP **`1,718` px** → `v4_oof` FP **`565` px**；
- 全部验证 `160` 水渍像素误报从 `16,624 px` 降至 **`2,722 px`（`v2`） / `3,629 px`（`v4_oof`）**。

### 4.2 算力与 TorchScript 一致性（RTX 5070 Ti）
来自 [stage2_crack_hybrid_v4_oof_bench.json](file:///d:/Desktop/Tunnel/writeparper/outputs/reports/stage2/stage2_crack_hybrid_v4_oof_bench.json)：
- **独立 `eager FP32 (TF32)` 延迟与显存**：`bs=1`: `9.69 ms` (`198 MB`)、`bs=2`: `12.24 ms` (`1,430 MB`)、`bs=6`: `27.08 ms` (`1,874 MB`)、`bs=12`: `58.31 ms` (`2,543 MB`)；
- **挂接 `v10_oof (p>=0.30, gap=5.0)` 同会话级联 P95 时延**：`v4_oof` `41.24 ms`（旧 `RefineUNet` `37.21 ms`，仅增 `+4.0 ms` 而验证级联 Dice 提升 `+6.90%`）；
- **`TorchScript (torch.jit.trace)` 保存重载多 batch 严格一致性**：`bs=1 / 2 / 6` 输出最大绝对差全部为 **`0.0`**、掩膜一致率 **`1.0`**、输出全部有限；`BF16` 掩膜一致率 **`1.0`**。

---

## 5. 复现与评测命令手册

```powershell
# 1. 全量单元测试
$env:PYTHONPATH=".venv\Lib\site-packages"
& "C:\Users\zz\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" -m unittest discover -s tests -v

# 2. 训练 v4_oof：5 折整帧分组 OOF 校准 + 全量 90 帧 45 轮 EMA
& "C:\Users\zz\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" scripts\stage2\train_stage2.py `
  --model crack_hybrid --output outputs\runs\stage2\stage2_crack_hybrid_v4_oof `
  --oof-folds 5 --epochs 45 --rotation-augment `
  --neg-to-pos 1.0 --ohem-weight 0.20 --pos-bce-weight 0.35 `
  --distractor-boost 2.0 --distractor-tile-boost 3.0 --distractor-aux-weight 0.60 `
  --tversky-alpha 0.40 --tversky-beta 0.60 --ema-decay 0.99

# 3. 独立二级分层评测 + 算力与 TorchScript 一致性体检
& "C:\Users\zz\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" scripts\stage2\benchmark_stage2.py `
  --checkpoint outputs\runs\stage2\stage2_crack_hybrid_v4_oof\last_ema.pt `
  --output outputs\reports\stage2\stage2_crack_hybrid_v4_oof_bench.json

# 4. 挂接冻结 v10_oof 一级执行完整级联基准
& "C:\Users\zz\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none\python.exe" scripts\cascade\benchmark_camera_cascade.py `
  --checkpoint outputs\runs\stage1\cross_camera_ranker_v10_oof\last_ema.pt `
  --segmenter-checkpoint outputs\runs\stage2\stage2_crack_hybrid_v4_oof\last_ema.pt `
  --output outputs\reports\cascade\camera_cascade_v10_crack_hybrid_v4_oof.json
```
