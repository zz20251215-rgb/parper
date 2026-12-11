# Tunnel B 轻量一级二分类实验结果

**本轮保留 grid top‑6 作为默认级联。** 8 组训练全部跑满 80 轮，24 个冻结的二分类工作点中，B 验证集最省的配置平均仍需 5.56 路。它的一级推理更快，但整帧 P95 更高，测试开发集的召回也明显下降。

## 实现和训练

每帧由 12 张 512×512 相机原图组成。一级共享权重，逐张输出一个裂纹 logit。统一阈值决定每帧送入二级的 0–12 张图，二级使用冻结的 refine 分割器处理原分辨率图像。MobileNetV3‑Small 用平均加最大池化，ShuffleNetV2 0.5× 用同类分类头。定制版截断 MobileNetV3‑Small，在步幅 4、8、16 上分别用单通道证据图取均值、最大值和最强 8 个位置的均值，再组合成一个 logit。辅助监督版本用原始掩膜训练这些证据图，部署接口与定制版相同。[分类器](../../src/legacy/camera_classifier.py) · [训练入口](../../scripts/legacy/train_camera_classifier.py) · [原始计划](camera_classifier_plan.md)

统一使用 70 张拟合帧和 20 张校准帧，分别含 165 和 31 张阳性相机图，按整帧留出。25 张验证帧用于比较和选权重，13 张测试开发帧用于复核。训练使用 ImageNet 初始化、按拟合集阴阳比例加权的 BCE、AdamW、5 轮学习率预热、余弦衰减和 BF16 前向。各模型都保存最佳与第 80 轮权重。从同一校准组分别确定达到 90%、95%、100% 观测阳性相机召回的阈值，冻结后评估。最佳权重以 95% 校准工作点为准，依序比较验证整帧漏选、阳性相机召回（上限按 95% 计）、平均送入路数、候选覆盖和 AP。[训练入口](../../scripts/legacy/train_camera_classifier.py)

| 配置 | 参数量 | 选中轮次 / 总轮次 | B 验证 AP | 95% 校准点实际验证阳性路命中 | 平均送入路数 |
|---|---:|---:|---:|---:|---:|
| MobileNetV3‑Small 512，种子 42 | 1,074,721 | 31/80 | 55.71% | 41/43 | 7.40 |
| MobileNetV3‑Small 512，种子 123 | 1,074,721 | 5/80 | 59.21% | 41/43 | 8.24 |
| MobileNetV3‑Small 512，种子 456 | 1,074,721 | 67/80 | 55.31% | 41/43 | 7.96 |
| MobileNetV3‑Small 384 | 1,074,721 | 51/80 | 50.48% | 41/43 | 7.32 |
| MobileNetV3‑Small 256 | 1,074,721 | 20/80 | 44.38% | 41/43 | 8.64 |
| ShuffleNetV2 0.5× 512 | 604,193 | 10/80 | 56.63% | 42/43 | 8.08 |
| 截断 512 | 138,845 | 37/80 | 26.36% | 41/43 | 10.52 |
| 截断 512，局部掩膜辅助监督 | 138,845 | 24/80 | 32.74% | 41/43 | 10.80 |

## 同域质量与速度

计时使用 RTX 5070 Ti Laptop GPU，eager FP32、允许 TF32。同一帧各策略轮换顺序，预热 3 次，每帧测 3 遍。整帧延迟包含 12 路 PNG 读取解码、传输、一级、路由、二级和掩膜回传，标注与评价在计时之外。一级 P95 单独用 GPU 上的 12 路输入测量。B 验证和测试开发分别有 75 和 39 个时延样本/策略。[基准脚本](../../scripts/legacy/benchmark_camera_classifiers.py) · [B 验证完整报告](../../outputs/reports/legacy/camera_classifiers_b_val.json) · [B 测试开发完整报告](../../outputs/reports/legacy/camera_classifiers_b_test.json)

| 数据 | 策略 | 平均路数 | 候选覆盖 | 最终像素 Recall | 完全漏选阳性帧 | 整帧平均 / P95 ms |
|---|---|---:|---:|---:|---:|---:|
| B 验证 | grid top‑6 | 6.00 | 95.87% | 55.56% | 0/20 | 77.7 / 85.8 |
| B 验证 | MobileNetV3 384，90% 校准点 | 5.56 | 97.21% | 55.70% | 0/20 | 75.3 / 93.4 |
| B 测试开发 | grid top‑6 | 6.00 | 96.79% | 48.25% | 1/13 | 77.2 / 83.6 |
| B 测试开发 | MobileNetV3 384，90% 校准点 | 5.46 | 82.63% | 40.55% | 3/13 | 73.2 / 85.6 |

- **384 输入的路数长尾抵消了一级收益。** B 验证一级 P95 从 6.39 ms 降到 4.75 ms，但路数 P95 从 6 升至 10.6，25 帧中有 7 帧送入超过 6 路，会触发第二批分割。B 测试开发中，3 次完全漏选都发生在单阳性帧，漏掉的 3 路里有 2 路被 top‑6 找到。最终 Recall 相对 top‑6 的差值为 −7.70 个百分点，按源帧重采样的 95% 区间为 −18.88 至 −1.72 个百分点。
- **模型最小的配置最终送入最多。** 截断版一级 P95 为 3.89 ms。加局部监督后，AP 提高约 6.3 个百分点，95% 校准点的平均二级调用却从 10.52 增加到 10.80 路。256 输入的 MobileNetV3 一级同样更快，但为保住召回，B 验证平均仍送入 8.64 路。ShuffleNetV2 参数约为 MobileNetV3 的 56%，本机两者的一级 P95 接近。
- **旧 top‑6 有冗余，也明显优于均匀随机。** 同口径 B 验证选中 36/43 张阳性相机图，150 次调用里有 114 次来自阴性图。每帧均匀随机选 6 路的期望阳性路召回与像素覆盖均为 50%，按各帧阳性路数计算约漏掉 6.09/20 张阳性帧。真值阳性路全部送入平均只需 1.72 路，固定四路的真值选择也能覆盖全部验证裂纹。这说明压缩调用量仍有空间，主要差距在分类器的正负区分与阈值稳定性。
- **充分训练后仍可见召回与成本的权衡。** 三个 MobileNetV3 512 种子的 95% 校准点平均送入 7.40–8.24 路。对比第 41–60 和第 61–80 轮，只有种子 456 同时改善了验证阳性路召回、平均路数和整帧漏选。这组在 95% 校准点的测试开发召回仍比 top‑6 低 3.54 个百分点。持续改善未跨种子复现，120 轮附加对照的触发条件未达到。

上述结论适用于 Tunnel B 的现有开发划分。独立同域时段、更多阴性帧和实际部署设备的延迟仍待验收。

### 质量与时延边界

下表列出验证集上按最终像素 Recall 最大、整帧 P95 最小得到的 Pareto 前沿。平均路数和候选覆盖一并列出，替换仍需同时满足计划中的质量与路数门槛。384 的 90% 校准点虽然少送 0.44 路，但配对 Recall 差的 95% 区间为 −1.49 至 +1.39 个百分点，跨过 −1 个百分点的非劣线。

| 验证策略 | 平均路数 | 候选覆盖 | 最终 Recall | P95 ms |
|---|---:|---:|---:|---:|
| grid top‑6 | 6.00 | 95.87% | 55.56% | 85.8 |
| MobileNetV3 512，种子 456，90% 校准点 | 6.12 | 97.97% | 56.10% | 90.5 |
| MobileNetV3 256，90% 校准点 | 8.32 | 97.73% | 56.30% | 92.7 |
| ShuffleNetV2，90% 校准点 | 7.16 | 98.78% | 56.63% | 95.4 |
| MobileNetV3 512，种子 42，95% 校准点 | 7.40 | 99.14% | 56.69% | 95.6 |
| MobileNetV3 256，95% 校准点 | 8.64 | 98.49% | 56.86% | 97.8 |
| ShuffleNetV2，95% 校准点 | 8.08 | 99.67% | 57.15% | 100.5 |
| 全覆盖 | 12.00 | 100.00% | 57.21% | 104.0 |

MobileNetV3 384 的 90% 校准点在测试开发中完全漏选了 `TB_Camera3_001322`、`TB_Camera9_000397` 和 `TB_Camera9_000903`。后两帧分别有 977、333 个裂纹像素，旧 top‑6 均选中对应阳性相机。新模型分别送了 9 路和 6 路仍未选中阳性图，说明背景误送与裂纹漏选可以同时发生。[逐帧相机路由](../../outputs/reports/legacy/camera_classifiers_b_test.json)

## 复现

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'tmp/torch'
.venv/Scripts/python.exe scripts/legacy/train_camera_classifier.py --architecture mobile --size 384 --seed 42 --epochs 80 --output tmp/camera_classifier_mobile_384_reproduction
$weights = Get-ChildItem -Path outputs/runs/camera_classifier*/best.pt | ForEach-Object { $_.FullName }
.venv/Scripts/python.exe scripts/legacy/benchmark_camera_classifiers.py --checkpoint @weights --split val --output tmp/camera_classifiers_b_val_reproduction.json
.venv/Scripts/python.exe scripts/legacy/benchmark_camera_classifiers.py --checkpoint @weights --split test --output tmp/camera_classifiers_b_test_reproduction.json
```

训练产物位于 `outputs/runs/camera_classifier_*`，各组保存 `best.pt`、`last.pt`、`history.json` 和 `results.json`。使用 `--architecture shuffle` 或 `--architecture local` 复现对应模型，局部辅助监督加 `--local-supervision`。所有正式训练的历史均有完整的 80 轮记录。
