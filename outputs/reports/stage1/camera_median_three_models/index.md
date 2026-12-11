# 三个模型的中位数动态候选比较

统一使用同帧 logits 的 PyTorch 中位数加 margin 作为阈值。候选不足 2 张补到 2 张，超过 6 张截到 6 张。错选和漏选合计最多 1 张计为通过。

| 划分 | 模型 | margin | 通过帧 | 裂纹图命中 | 整帧漏选 | 误送图 | 平均送入 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 验证集 | cross_camera_v1 | 1.0 | 3/25 | 32/43 | 2/20 | 73 | 4.20 |
| 验证集 | cross_camera_v1 | 1.25 | 3/25 | 32/43 | 2/20 | 66 | 3.92 |
| 验证集 | cross_camera_v1 | 1.5 | 4/25 | 31/43 | 2/20 | 64 | 3.80 |
| 验证集 | 旧 grid | 1.0 | 0/25 | 34/43 | 1/20 | 82 | 4.64 |
| 验证集 | 旧 grid | 1.25 | 2/25 | 34/43 | 1/20 | 75 | 4.36 |
| 验证集 | 旧 grid | 1.5 | 3/25 | 34/43 | 1/20 | 72 | 4.24 |
| 验证集 | MobileNet-512 | 1.0 | 2/25 | 34/43 | 1/20 | 95 | 5.16 |
| 验证集 | MobileNet-512 | 1.25 | 2/25 | 34/43 | 1/20 | 87 | 4.84 |
| 验证集 | MobileNet-512 | 1.5 | 2/25 | 33/43 | 1/20 | 82 | 4.60 |
| 测试开发集 | cross_camera_v1 | 1.0 | 1/13 | 18/24 | 1/13 | 39 | 4.38 |
| 测试开发集 | cross_camera_v1 | 1.25 | 1/13 | 18/24 | 1/13 | 36 | 4.15 |
| 测试开发集 | cross_camera_v1 | 1.5 | 2/13 | 18/24 | 1/13 | 32 | 3.85 |
| 测试开发集 | 旧 grid | 1.0 | 2/13 | 20/24 | 2/13 | 43 | 4.85 |
| 测试开发集 | 旧 grid | 1.25 | 2/13 | 20/24 | 2/13 | 40 | 4.62 |
| 测试开发集 | 旧 grid | 1.5 | 3/13 | 19/24 | 2/13 | 35 | 4.15 |
| 测试开发集 | MobileNet-512 | 1.0 | 0/13 | 17/24 | 1/13 | 44 | 4.69 |
| 测试开发集 | MobileNet-512 | 1.25 | 0/13 | 17/24 | 1/13 | 41 | 4.46 |
| 测试开发集 | MobileNet-512 | 1.5 | 0/13 | 15/24 | 1/13 | 40 | 4.23 |

图片统一展示 margin=1.5。绿框为正确送入，橙框为误送，红框为漏送。

## 验证集图片

- [TB_Camera3_000211](TB_Camera3_000211.jpg)
- [TB_Camera3_000275](TB_Camera3_000275.jpg)
- [TB_Camera3_001236](TB_Camera3_001236.jpg)
- [TB_Camera3_001738](TB_Camera3_001738.jpg)
- [TB_Camera4_000035](TB_Camera4_000035.jpg)
- [TB_Camera4_000337](TB_Camera4_000337.jpg)
- [TB_Camera4_000662](TB_Camera4_000662.jpg)
- [TB_Camera5_000766](TB_Camera5_000766.jpg)
- [TB_Camera5_000850](TB_Camera5_000850.jpg)
- [TB_Camera5_001143](TB_Camera5_001143.jpg)
- [TB_Camera6_000020](TB_Camera6_000020.jpg)
- [TB_Camera6_001639](TB_Camera6_001639.jpg)
- [TB_Camera6_001966](TB_Camera6_001966.jpg)
- [TB_Camera7_000298](TB_Camera7_000298.jpg)
- [TB_Camera7_000673](TB_Camera7_000673.jpg)
- [TB_Camera7_001095](TB_Camera7_001095.jpg)
- [TB_Camera7_001128](TB_Camera7_001128.jpg)
- [TB_Camera8_000369](TB_Camera8_000369.jpg)
- [TB_Camera9_000074](TB_Camera9_000074.jpg)
- [TB_Camera9_000356](TB_Camera9_000356.jpg)
- [TB_Camera9_000398](TB_Camera9_000398.jpg)
- [TB_Camera9_000409](TB_Camera9_000409.jpg)
- [TB_Camera9_001327](TB_Camera9_001327.jpg)
- [TB_Camera9_001402](TB_Camera9_001402.jpg)
- [TB_Camera9_001644](TB_Camera9_001644.jpg)

## 测试开发集图片

- [TB_Camera3_000265](TB_Camera3_000265.jpg)
- [TB_Camera3_001322](TB_Camera3_001322.jpg)
- [TB_Camera3_001658](TB_Camera3_001658.jpg)
- [TB_Camera4_000628](TB_Camera4_000628.jpg)
- [TB_Camera4_000850](TB_Camera4_000850.jpg)
- [TB_Camera4_001237](TB_Camera4_001237.jpg)
- [TB_Camera6_001520](TB_Camera6_001520.jpg)
- [TB_Camera7_000770](TB_Camera7_000770.jpg)
- [TB_Camera7_001292](TB_Camera7_001292.jpg)
- [TB_Camera9_000397](TB_Camera9_000397.jpg)
- [TB_Camera9_000903](TB_Camera9_000903.jpg)
- [TB_Camera9_001643](TB_Camera9_001643.jpg)
- [TB_Camera9_001684](TB_Camera9_001684.jpg)

