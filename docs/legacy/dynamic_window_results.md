# 一级动态选框改动与实验结论

> 2026-11-30 更新。本文归档拼接图上的移动窗口实验。实际模型一帧接收 12 路相机原图，动态选择的对象是相机，二级对选中原图做分割。本页的平移窗结果归属历史实验。[12 路相机级联](../../src/cascade/camera_cascade.py) · [Tunnel B 原图评估](../../scripts/cascade/benchmark_camera_cascade.py)

记录日期为 2026-11-29，仓库基线为 `main` 上的 `b21d508`。本文以 **Tunnel B 同域结果**判断动态选框能否替换现有 top‑6。Tunnel A/C 底纹和采集场景不同，结果单列为跨隧道压力测试。

## 结论与当前状态

**原 grid top‑6 继续作为默认方案。** Tunnel B 验证集上，v2 的剩余分数阈值最接近本轮目标。平均二级窗口数从 6.00 降到 4.16，端到端平均耗时从 99.0 ms 降到 75.1 ms，约减少 24%。最终召回的点估计接近基线，候选覆盖仍低 2.16 个百分点，且配对区间跨过召回非劣线。学到的停止风险头平均只用 3.36 个窗口，但漏掉了更多裂纹像素。下一轮实验的主要问题依然是空间定位和困难帧的停止时机。

| Tunnel B 验证条件 | 开发门槛 | v2 分数阈值 | v2 风险头 |
|---|---:|---:|---:|
| 平均二级窗口数 | ≤4.00 | 4.16，超出 | 3.36，达到 |
| 裂纹像素候选覆盖 | ≥96.52% | 94.36%，低于门槛 | 78.87%，低于门槛 |
| 完全漏选的阳性帧 | 0/20 | 0/20 | 0/20 |
| 最终 Recall 相对基线 | 允许降幅 ≤1 个百分点 | +0.28，非劣性未证实 | −6.65，低于门槛 |

## 改动清单

| 文件 | 状态 | 职责与具体改动 |
|---|---|---|
| [src/legacy/dynamic_windows.py](../../src/legacy/dynamic_windows.py) | 新增 | `CrackEvidence` 一级网络、证据图变换、固定与平移候选坐标、积分图求和、逐窗去重、动态停止和兜底 |
| [scripts/legacy/train_dynamic_windows.py](../../scripts/legacy/train_dynamic_windows.py) | 新增 | 读取 B 的整图标注，训练 v1/v2，按固定三窗覆盖保存权重与逐轮历史，重试 Windows 偶发的写入权限错误 |
| [scripts/legacy/calibrate_dynamic_windows.py](../../scripts/legacy/calibrate_dynamic_windows.py) | 新增 | 预留帧拆分、计算停止标签、拟合逻辑回归风险头、匹配阈值方案的校准成本、重放实际推理并导出与权重哈希绑定的策略 |
| [scripts/legacy/benchmark_dynamic_windows.py](../../scripts/legacy/benchmark_dynamic_windows.py) | 新增 | 同机比较 12 种策略，核对权重与策略配对，记录逐帧框坐标、覆盖、最终分割、延迟和配对 Recall 区间 |
| [scripts/legacy/prepare_dynamic_windows_external.py](../../scripts/legacy/prepare_dynamic_windows_external.py) | 新增 | 从固定上游版本重建 A/C 整帧，校验配对、原图尺寸、标注取值和与 B 的整图像素哈希 |
| [tests/test_dynamic_windows.py](../../tests/test_dynamic_windows.py) | 新增 | 核对积分图和直接求和一致、重叠候选按新增证据选择、栅格兜底返回的窗口 |
| [tests/test_roi_benchmark.py](../../tests/test_roi_benchmark.py) | 修改 | 本地 Windows 适配时将两项 CLI 测试改为使用 `sys.executable`，保留原断言 |
| [docs/dynamic_window_plan.md](dynamic_window_plan.md)、[docs/iteration_plan.md](../iteration_plan.md) | 新增、修改 | 保存几何上限、实验路线和门槛，登记已完成的训练与评估 |

新路线通过独立训练和基准入口运行。对照使用原 `MobileNetV3SmallGridRanker` 和原 top‑6 权重。全部级联比较加载同一冻结的 `MobileNetV3LargeRefineUNet` 权重，使用 512×512 原像素输入及 0.5 概率阈值。固定网格坐标复用仓库现有定义。[原一级](../../src/legacy/dynamic_roi.py) · [原二级](../../src/stage2/mobilenet_unet.py) · [坐标定义](../../src/core/tile_geometry.py)

## 为何改一级

Tunnel B 验证集有 25 帧、20 帧含裂纹。原 top‑6 给出 150 个窗口，其中 113 个窗口与标注裂纹交集为零，83 个来自阳性帧。按同一排序截成 top‑4 后，覆盖从 96.52% 降到 91.62%，一张阳性帧完全漏选。TB_Camera9_001644 的前四名全空，第五、第六名合计覆盖 1,654/1,857 个裂纹像素。这个例子同时解释了多选的成本和保留后序候选的价值。[B 验证逐帧基线](../../outputs/reports/legacy/refine_ranked_val.json)

在 103,071 个验证集裂纹像素上，用真值逐帧穷举给定预算内的最佳窗口并集。三窗时，原模型覆盖 76.14%，真值最优固定窗覆盖 96.08%，真值最优平移窗覆盖 97.38%。在这批图上，三窗固定网格的选择差距约 19.94 个百分点，放开坐标的额外几何空间约 1.29 个百分点。移动窗口的收益集中在部分画面。TB_Camera6_000020 的两个最佳固定窗覆盖 54.90%，两个最佳平移窗覆盖 100%，冻结二级的单帧 Recall 分别为 30.52% 和 57.18%。真值选窗仅用于诊断几何上限。[穷举方法](dynamic_window_plan.md) · [原图实例](../../outputs/reports/legacy/dynamic_window_case_camera6.png)

## 模型、训练与推理

### 一级空间证据

一级直接读取 2048×1536 RGB 整图。截取 MobileNetV3‑Small 前七个特征块，取步幅 4、8、16 的 16、24、40 通道特征，各经 1×1 卷积投影到 16 通道。将三路双线性上采样对齐到 384×512，拼成 48 通道，经 3×3 卷积、归一化、ReLU 和 1×1 卷积输出两个通道。第一通道表示裂纹存在的 logit，第二通道拟合 `log(1 + 裂纹像素数)`。v2 把融合特征额外做 8 倍平均池化，在粗网格上预测两通道上下文，再上采样与原输出相加。整图卷积让一级特征能跨越原固定网格接缝。

选窗证据由存在概率乘以密度权重得到。代码使用 `sigmoid(presence) × exp(clamp(count, 0, 2.84))`。用 12 个固定起点或步长 64 像素的 425 个平移起点裁取 512×512 窗口。每轮通过积分图计算各候选的剩余证据总量，选择最大者，再把该窗已覆盖的证据置零。窗口允许重叠，同一位置只能选一次，重叠部分的裂纹只计一次候选覆盖。

### 训练和选权重

沿用 Tunnel B 的 90/25/13 源帧划分。90 张中用固定种子抽出 20 阳、4 阴作后续校准准备，剩余 66 帧训练。原掩膜值 40 代表裂纹，对每个 4×4 区域统计裂纹像素数，计数大于零即为存在标签。整图和目标同步水平翻转。训练 batch 为一张整图，AdamW 初始学习率为 0.001，前向使用 BF16 autocast。选模先最小化固定三窗完全漏选的阳性帧数，再最大化微平均与阳性帧宏平均覆盖的均值。

| 版本 | 窗口训练目标 | 训练设置与选中轮次 |
|---|---|---|
| v1 | 固定和平移候选按轮次交替。用新增真值效用的平方根归一化成分布，对候选分数施加交叉熵，权重 0.2 | ImageNet 初始化，24 轮，选第 24 轮 |
| v2 | 每次同时监督固定与平移候选。最小化候选评分分布对归一化覆盖缺口的期望，两路各乘 0.4 | ImageNet 初始化，加粗网格上下文，学习率余弦衰减到 0.0001，32 轮，选第 17 轮 |

两版都用正、负单元各自归一化的 BCE 训练存在通道，并用权重 0.5 的 Smooth L1 在阳性单元上拟合对数计数。窗口效用是未覆盖的真实像素数，加上窗口内尚未覆盖且含裂纹的 4×4 单元数。计算前三个窗口的训练损失，交替使用真值最佳选择和模型当前选择构造后续状态。v2 同时改变了网络、窗口训练损失和学习率调度，因此两轮结果是整体方案对比。

### 按帧停选和二级精分割

- **分数阈值**至少选一窗。当前最佳剩余候选的证据低于阈值时停止，最多六窗。
- **风险头**在 12 张预留帧上用逻辑回归拟合停止风险。已选窗之外仍有超过 5% 的原图裂纹像素，或完全漏掉一个至少 16 像素的八连通区域，均标为过早停止。输入包括全图证据、剩余证据总量、剩余比例、峰值和已选数量。另用 12 张预留帧选择阈值，平均调用预算含兜底，先比较完全漏选和过早停止，再比较覆盖与成本。分数阈值以匹配风险头的校准集平均框数为目标。
- **风险头增量对照**补充下一窗证据和该窗占剩余证据的比例。标准策略达到六窗仍判为高风险时，加上尚有覆盖缺口的固定窗。增量对照直接改用全幅固定 12 窗，因为该帧尚未执行二级推理。v1 有一帧兜底后实际调用 18 窗，计入成本。正式 v2 的 B 验证和 A/C 压力测试中风险头实际兜底次数均为零。
- **二级**裁出选中的原图 RGB 窗口，每批最多六个，按原坐标把分割掩膜回填。重叠区合并各窗的阳性掩膜，等价于先对同一像素取最大预测概率，再用 0.5 阈值二值化。

这里的候选损失用局部裂纹单元补充像素数监督。八连通区域约束用于停止标签。当前版本按帧至少选一窗，整帧零窗和二级随机偏移再训练均留待后续验证。

## 评价协议和结果文件

每份级联报告比较原 grid top‑6、全覆盖 12 窗、新一级固定与平移的 2/3/4/6 窗，以及两种停选策略。按帧轮换策略执行顺序，每种预热 3 次，对每帧测 3 遍。计时包括读取和解码、传输、一级、选框、二级和整图回填，标注读取和指标计算在计时之外。本机使用 Python 3.12.14、PyTorch 2.11.0+cu128、RTX 5070 Ti Laptop GPU，评估为 eager FP32，允许 TF32。

- **一级候选覆盖**是候选并集内的真实裂纹像素除以整个数据集的真实裂纹像素。逐帧覆盖的宏平均只取阳性帧。整帧漏选表示阳性帧与所有选窗均无交集，最终像素漏检另由二级输出统计。
- **二级及端到端指标**按重建整图统计 Recall、Dice、Precision、IoU、阴性误报帧和误报像素。预算与延迟同时记录均值和 P95，逐帧保留每窗新增裂纹数、重复处理面积、兜底与坐标。配对 Recall 区间用同一组源帧进行 10,000 次重采样。
- **实验产物**包括两轮 ImageNet 权重、逐轮历史、三份冻结权重对应的策略文件、五份逐帧报告和两个原图对照。初跑 `outputs/runs/legacy/dynamic_windows_v1` 在 Windows 原子替换 checkpoint 时中断，留下第 1 轮记录及临时文件。正式 v1 使用 `dynamic_windows_spatial_v1` 目录。Windows 本地依赖清单和首次 CUDA 推理验证保存在忽略目录 `tmp/`。

| 产物 | 位置 |
|---|---|
| v1 权重、训练历史、停选策略 | [best.pt](../../outputs/runs/legacy/dynamic_windows_spatial_v1/best.pt)、[history.json](../../outputs/runs/legacy/dynamic_windows_spatial_v1/history.json)、[policies.json](../../outputs/runs/legacy/dynamic_windows_spatial_v1/policies.json) |
| v2 权重、训练历史、两份策略 | [best.pt](../../outputs/runs/legacy/dynamic_windows_spatial_v2/best.pt)、[history.json](../../outputs/runs/legacy/dynamic_windows_spatial_v2/history.json)、[正式策略](../../outputs/runs/legacy/dynamic_windows_spatial_v2/policies.json)、[下一窗特征对照](../../outputs/runs/legacy/dynamic_windows_spatial_v2/policies_next_window.json) |
| 25 帧 B 验证逐帧报告 | [v1](../../outputs/reports/legacy/dynamic_windows_v1_val.json)、[v2](../../outputs/reports/legacy/dynamic_windows_v2_val.json)、[下一窗特征对照](../../outputs/reports/legacy/dynamic_windows_next_window_val.json) |
| 13 帧 B 测试开发逐帧报告 | [v2](../../outputs/reports/legacy/dynamic_windows_v2_test.json) |
| 100 帧 A/C 逐帧报告 | [v2](../../outputs/reports/legacy/dynamic_windows_v2_tunnel_ac.json) |
| 原图对照 | [最佳固定和平移窗](../../outputs/reports/legacy/dynamic_window_case_camera6.png)、[停选与定位失败](../../outputs/reports/legacy/dynamic_windows_v2_failure_cases.png) |

## Tunnel B 同域结果

v1 的固定三窗从历史 grid 截取前三名的 76.14% 提高到 81.45% 候选覆盖，阳性帧完全漏选由 1/20 降到 0/20。同权重允许平移后，三窗覆盖降到 67.09%。v1 动态风险策略在验证集覆盖只有 58.07%。v1 的动态延迟混入了少见分批形状首次 cuDNN 调优的两个十几秒异常值，性能判断以关闭自动调优后重测的 v2 为准。[v1 验证逐帧报告](../../outputs/reports/legacy/dynamic_windows_v1_val.json)

| 数据 | 策略 | 平均窗数 | 候选覆盖 | 最终 Recall | 最终 Dice | 整帧漏选 / 阳性帧 | 平均 / P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| B 验证 | 原 grid top‑6 | 6.00 | 96.52% | 55.79% | 50.48% | 0/20 | 99.0 / 109.1 |
| B 验证 | 全覆盖 | 12.00 | 100.00% | 57.19% | 46.63% | 0/20 | 125.3 / 139.0 |
| B 验证 | v2 固定三窗 | 3.00 | 77.99% | 49.78% | 50.97% | 0/20 | 73.8 / 82.9 |
| B 验证 | v2 固定六窗 | 6.00 | 96.87% | 56.11% | 50.56% | 0/20 | 86.5 / 100.3 |
| B 验证 | v2 平移三窗 | 3.00 | 78.23% | 48.62% | 51.39% | 0/20 | 69.3 / 78.8 |
| B 验证 | v2 平移六窗 | 6.00 | 96.27% | 57.12% | 50.83% | 0/20 | 84.6 / 93.5 |
| B 验证 | v2 风险头停选 | 3.36 | 78.87% | 49.14% | 49.10% | 0/20 | 71.4 / 80.3 |
| B 验证 | v2 剩余分数阈值 | 4.16 | 94.36% | 56.06% | 51.44% | 0/20 | 75.1 / 87.5 |
| B 测试开发 | 原 grid top‑6 | 6.00 | 96.79% | 48.24% | 44.85% | 1/13 | 99.1 / 106.6 |
| B 测试开发 | 全覆盖 | 12.00 | 100.00% | 49.37% | 41.77% | 0/13 | 122.6 / 133.0 |
| B 测试开发 | v2 固定三窗 | 3.00 | 78.32% | 39.32% | 42.15% | 2/13 | 72.9 / 77.6 |
| B 测试开发 | v2 平移三窗 | 3.00 | 83.32% | 46.06% | 45.92% | 0/13 | 70.6 / 77.4 |
| B 测试开发 | v2 平移六窗 | 6.00 | 98.02% | 53.42% | 45.13% | 0/13 | 84.4 / 91.9 |
| B 测试开发 | v2 风险头停选 | 3.31 | 90.80% | 50.07% | 47.94% | 0/13 | 72.3 / 82.0 |
| B 测试开发 | v2 剩余分数阈值 | 3.77 | 92.29% | 50.41% | 45.77% | 0/13 | 74.4 / 85.6 |

验证集上，阈值策略最终 Recall 差为 +0.28 个百分点，按源帧配对重采样的 95% 区间为 −3.91 至 +4.85 个百分点，跨过 −1 个百分点的非劣线。风险头策略在 12 张校准帧与阈值策略同为 3.58 窗，覆盖分别为 95.14% 和 94.44%。验证时两者平均窗数分开到 3.36 和 4.16，说明校准后的预算随数据而变。风险头加入下一窗分数与剩余证据集中度后，验证集最终选择和质量没有变化。[v2 验证报告](../../outputs/reports/legacy/dynamic_windows_v2_val.json) · [测试开发报告](../../outputs/reports/legacy/dynamic_windows_v2_test.json) · [风险头增量特征对照](../../outputs/reports/legacy/dynamic_windows_next_window_val.json)

平移的效果随预算和样本变化。v2 同权重三窗在 B 验证上从 77.99% 增至 78.23% 候选覆盖，最终 Recall 从 49.78% 降到 48.62%。在 B 测试开发上，三窗的候选覆盖从 78.32% 增至 83.32%，最终 Recall 从 39.32% 增至 46.06%。B 测试开发的 13 帧均为阳性，阴性误报只能从 B 验证的 5 张阴性帧观察。B 验证中，原 top‑6 和风险头均在 5/5 阴性帧输出阳性像素，分数阈值为 4/5。

风险头在 TB_Camera4_000035 选 4 窗即停，漏掉 16,061/44,432 个裂纹像素，后续继续选窗能解决其中大部分。TB_Camera9_001644 在平移三窗和阈值五窗下都只覆盖 478/1,857 像素，原 grid top‑6 覆盖 1,654 像素。前一种错误是停选过早，后一种还需要改善后续候选的空间定位。[失败画面对照](../../outputs/reports/legacy/dynamic_windows_v2_failure_cases.png)

## A/C 跨隧道压力测试

A/C 用来观察底纹和采集场景变化时的表现。本轮将 A/C 纳入主验收的最初做法扩大了 Tunnel B 的目标范围。这里保留完整结果，Tunnel B 的替换决策依据前一节的同域对照。同底纹的独立 B 留出数据仍缺。

从 TACK 官方数据的固定版本 352da6d82b7d2fb2097ffb93baab2ddbdce820b8 下载隧道 A、C。按原图名组织，只使用 12 块图像和标注齐全的帧，排除 250 组配对不足的图像，其中 243 组仅有 3–4 对，7 组有 9–11 对。共 100 张，A 为 37 张含 6 张阴性，C 为 63 张含 13 张阴性。整图 RGB 内容哈希与本地 Tunnel B 逐帧比较，无重复。冻结 Tunnel B 上的 v2 权重、两种停止策略和二级分割器后评估，每帧计时 3 次。报告里的 test 表示脚本的分组名，这批图像独立于 B 的 13 张测试开发图。[数据来源](https://huggingface.co/datasets/TACK-project/TACK_Tunnel_Data/tree/352da6d82b7d2fb2097ffb93baab2ddbdce820b8) · [跨隧道逐帧报告](../../outputs/reports/legacy/dynamic_windows_v2_tunnel_ac.json)

| 策略 | 平均窗数 | 候选覆盖 | Recall | Dice | 漏选阳性帧 / 81 | 误报阴性帧 / 19 | 平均 / P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原 grid top‑6 | 6.00 | 80.35% | 43.31% | 36.10% | 5 | 19 | 102.5 / 110.4 |
| 全覆盖 | 12.00 | 100.00% | 49.50% | 31.36% | 0 | 19 | 126.4 / 136.6 |
| v2 固定六窗 | 6.00 | 85.84% | 44.73% | 34.16% | 1 | 19 | 88.0 / 97.0 |
| v2 平移六窗 | 6.00 | 82.96% | 44.93% | 34.00% | 2 | 19 | 88.1 / 95.6 |
| v2 风险头停选 | 3.35 | 67.37% | 38.07% | 34.52% | 10 | 18 | 74.6 / 85.1 |
| v2 剩余分数阈值 | 4.09 | 78.42% | 42.14% | 35.35% | 10 | 18 | 77.7 / 93.3 |

阈值停选相对原 top‑6 的 Recall 差为 −1.17 个百分点，95% 配对区间为 −4.96 至 +2.45 个百分点。风险头的差为 −5.24 个百分点，区间为 −8.34 至 −2.18 个百分点。两种策略整帧漏选都有 8/50 来自隧道 C。两种风险头阈值均在 B 的校准组选择，正式跨隧道仅评价 v2 原策略。

两套六窗空间证据策略在 A/C 提速，但 Dice 下降，Recall 区间跨过 −1 个百分点。A/C 的 19 张阴性里，阈值方案误报帧从 19 降到 18，误报像素从 69,689 增到 76,220。目标设备的延迟、资源占用和部署行为仍待验证。

## 复现

在仓库根目录运行，命令中的输出目录与报告文件使用新路径。

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'tmp/torch'
$trial = 'outputs/runs/dynamic_windows_reproduction'
.venv/Scripts/python.exe scripts/legacy/train_dynamic_windows.py --context --epochs 32 --output $trial
.venv/Scripts/python.exe scripts/legacy/calibrate_dynamic_windows.py --checkpoint "$trial/best.pt" --output "$trial/policies.json"
.venv/Scripts/python.exe scripts/legacy/benchmark_dynamic_windows.py --checkpoint "$trial/best.pt" --policies "$trial/policies.json" --split val --output tmp/dynamic_windows_b_val_reproduction.json
.venv/Scripts/python.exe scripts/legacy/benchmark_dynamic_windows.py --checkpoint "$trial/best.pt" --policies "$trial/policies.json" --split test --output tmp/dynamic_windows_b_test_reproduction.json
```

使用存档权重和阈值可直接复测。v1 的训练命令去掉 `--context`，使用 `--epochs 24`。风险头增量对照在校准时加 `--next-window-features` 并另存策略。跨隧道压力测试额外准备 A/C 原图和掩膜。

```powershell
.venv/Scripts/python.exe scripts/legacy/prepare_dynamic_windows_external.py
.venv/Scripts/python.exe scripts/legacy/benchmark_dynamic_windows.py --checkpoint outputs/runs/legacy/dynamic_windows_spatial_v2/best.pt --policies outputs/runs/legacy/dynamic_windows_spatial_v2/policies.json --frame-root tmp/dynamic_windows_external --split test --output tmp/dynamic_windows_tunnel_ac_reproduction.json
```

代码交付时，14 项本地单测全部通过。报告的策略与检查点哈希、逐帧数量及计时样本数已核对。复测时优先检查覆盖、召回和逐帧选窗，再比较同一会话的延迟。
