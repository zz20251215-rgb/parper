# Tunnel B 一级动态筛选第一轮

每帧输入 12 张 512×512 相机原图。一级逐图给分，候选必须达到统一分数阈值，超过 5 张时保留分数最高的 5 张。允许零候选，分数相同按相机清单顺序。漏送和误送合计最多 1 张计为该帧通过，阳性帧全部漏送另行计数。[运行路由](../../src/cascade/camera_cascade.py) · [标注与自动框复核](../../outputs/reports/data_audit/camera_label_audit/review.md)

## 训练与冻结

保留完整 MobileNetV3‑Small 主干，在最后一层的全局平均与最大池化之外，拼入一组步幅 8 的平均与最大池化，仍然只做图级二分类。复用原 70/20/25/13 帧划分、512 输入、ImageNet 初始化、训练设置和种子 42。浅层版跑满 80 轮，与原版的第 80 轮直接对照。两组另保留按历史训练指标选出的最佳权重作参考。图像复核未确认足以翻转图级标签的错误，两组使用同一份原始标签。自动局部框产生大量碎片与重复上下文，本轮未训练检测器。

每个权重只用 20 张校准帧确定阈值，依次最大化逐帧通过数、减少整帧漏选、提高阳性图命中数并减少误送。验证集中通过数最高的是原版第 31 轮权重，其权重哈希和阈值确定后才评估 13 张测试开发帧。本机时延包含 GPU 上 12 张原图的模型前向和候选选择，排除解码、传输原图及二级。每帧测 3 次。[验证明细](../../outputs/reports/stage1/camera_selection_val.json) · [测试开发明细](../../outputs/reports/stage1/camera_selection_test.json)

## 结果

| 划分与权重 | 通过帧 | 阳性图命中 | 整帧漏选 | 一级 P95 |
| --- | ---: | ---: | ---: | ---: |
| 验证，原版第 80 轮 | 16/25 | 20/43 | 7/20 | 6.40 ms |
| 验证，浅层版第 80 轮 | 16/25 | 12/43 | 8/20 | 6.51 ms |
| 验证，原版第 31 轮 | 18/25 | 17/43 | 8/20 | 6.62 ms |
| 验证，浅层版第 52 轮 | 17/25 | 16/43 | 6/20 | 6.56 ms |
| 测试开发，冻结的原版第 31 轮 | 7/13 | 5/24 | 8/13 | 6.00 ms |

同为第 80 轮，浅层版没有增加通过帧，少送中了 8 张阳性图。原版第 31 轮在验证集通过帧最多，但阳性命中和整帧漏选依然较差。测试开发集的 7 个通过帧里有 2 帧漏掉全部阳性图，单独看容错通过率会高估效果。

验后仅用验证帧真值枚举每帧分数排序的前 0–5 张，即使给原版第 31 轮每帧选最合适的数量，也只能通过 21/25。浅层版第 52 轮的同口径上限为 19/25。这项诊断表明，调整送入张数无法完全补偿当前模型的排序错误。两个版本均未达到目标，五张上限的路由作为可调用实验路径，未设为项目默认。

## 复现

```powershell
.venv/Scripts/python.exe scripts/data/audit_camera_labels.py --output tmp/camera_label_audit_reproduction
$env:TORCH_HOME = Join-Path (Get-Location) 'tmp/torch'
.venv/Scripts/python.exe scripts/legacy/train_camera_classifier.py --architecture mobile_shallow --size 512 --seed 42 --epochs 80 --output tmp/camera_shallow_reproduction
.venv/Scripts/python.exe scripts/stage1/evaluate_camera_selection.py --checkpoint outputs/runs/legacy/camera_classifier_mobile_512_s42/last.pt tmp/camera_shallow_reproduction/last.pt outputs/runs/legacy/camera_classifier_mobile_512_s42/best.pt tmp/camera_shallow_reproduction/best.pt --output tmp/camera_selection_val_reproduction.json
.venv/Scripts/python.exe scripts/stage1/evaluate_camera_selection.py --split test --checkpoint outputs/runs/legacy/camera_classifier_mobile_512_s42/best.pt --frozen tmp/camera_selection_val_reproduction.json --output tmp/camera_selection_test_reproduction.json
```
