# cross_camera_v1 · 帧内中位数动态候选

使用此前冻结模型的逐路 logits，调用当前运行时选择器。每帧阈值为 PyTorch median（12 路时取较低的中间值）加 margin。高于或等于阈值的相机入选，少于 2 张补到 2 张，多于 6 张截到 6 张。未使用全局帧跳过条件。

| 集合 | 策略 | 通过帧 | 裂纹图命中 | 整帧漏选 | 误送图 | 平均送入 | 张数分布 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 验证 | 原全局阈值 | 15/25 | 16/43 | 7/20 | 12 | 1.12 | 0张×8帧、1张×10帧、2张×3帧、3张×4帧 |
| 验证 | median_margin=1.0 | 3/25 | 32/43 | 2/20 | 73 | 4.20 | 2张×2帧、3张×4帧、4张×7帧、5张×11帧、6张×1帧 |
| 验证 | median_margin=1.25 | 3/25 | 32/43 | 2/20 | 66 | 3.92 | 2张×2帧、3张×7帧、4张×8帧、5张×7帧、6张×1帧 |
| 验证 | median_margin=1.5 | 4/25 | 31/43 | 2/20 | 64 | 3.80 | 2张×4帧、3张×6帧、4张×7帧、5张×7帧、6张×1帧 |
| 验证 | 固定前 2 | 11/25 | 22/43 | 2/20 | 28 | 2.00 | 2张×25帧 |
| 验证 | 固定前 6 | 0/25 | 36/43 | 1/20 | 114 | 6.00 | 6张×25帧 |
| 测试开发 | 原全局阈值 | 6/13 | 7/24 | 7/13 | 3 | 0.77 | 0张×5帧、1张×6帧、2张×2帧 |
| 测试开发 | median_margin=1.0 | 1/13 | 18/24 | 1/13 | 39 | 4.38 | 2张×1帧、3张×2帧、4张×3帧、5张×5帧、6张×2帧 |
| 测试开发 | median_margin=1.25 | 1/13 | 18/24 | 1/13 | 36 | 4.15 | 2张×1帧、3张×3帧、4张×4帧、5张×3帧、6张×2帧 |
| 测试开发 | median_margin=1.5 | 2/13 | 18/24 | 1/13 | 32 | 3.85 | 2张×3帧、3张×2帧、4张×4帧、5张×2帧、6张×2帧 |
| 测试开发 | 固定前 2 | 6/13 | 14/24 | 2/13 | 12 | 2.00 | 2张×13帧 |
| 测试开发 | 固定前 6 | 0/13 | 21/24 | 0/13 | 57 | 6.00 | 6张×13帧 |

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
