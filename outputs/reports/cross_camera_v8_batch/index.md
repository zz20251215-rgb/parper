# Cross-camera v8 与 v7 批量复测

验证 25 帧、测试开发 13 帧。错选、漏选合计最多一张算通过。中位数阈值均用 margin=1.5。图片采用允许空候选的 0–6 张策略。一级计时包含 GPU 上 12 张原图的模型前向和全局候选选择。

| 划分 | 模型 | 策略 | 通过帧 | 阳性图命中 | 整帧漏选 | 误送 | 平均张数 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 验证 | v8 | top4 | 0/25 | 32/43 | 0/20 | 68 | 4.00 |
| 验证 | v8 | top5 | 2/25 | 37/43 | 0/20 | 88 | 5.00 |
| 验证 | v8 | median_0_6 | 8/25 | 35/43 | 0/20 | 50 | 3.40 |
| 验证 | v8 | median_2_6 | 5/25 | 35/43 | 0/20 | 57 | 3.68 |
| 验证 | v8 | global_0_5 | 14/25 | 24/43 | 3/20 | 19 | 1.72 |
| 验证 | v7 | top4 | 2/25 | 35/43 | 0/20 | 65 | 4.00 |
| 验证 | v7 | top5 | 3/25 | 38/43 | 0/20 | 87 | 5.00 |
| 验证 | v7 | median_0_6 | 10/25 | 33/43 | 0/20 | 35 | 2.72 |
| 验证 | v7 | median_2_6 | 8/25 | 33/43 | 0/20 | 40 | 2.92 |
| 验证 | v7 | global_0_5 | 18/25 | 17/43 | 7/20 | 3 | 0.80 |
| 测试开发 | v8 | top4 | 1/13 | 21/24 | 0/13 | 31 | 4.00 |
| 测试开发 | v8 | top5 | 1/13 | 23/24 | 0/13 | 42 | 5.00 |
| 测试开发 | v8 | median_0_6 | 7/13 | 22/24 | 0/13 | 22 | 3.38 |
| 测试开发 | v8 | median_2_6 | 7/13 | 22/24 | 0/13 | 23 | 3.46 |
| 测试开发 | v8 | global_0_5 | 9/13 | 19/24 | 2/13 | 7 | 2.00 |
| 测试开发 | v7 | top4 | 1/13 | 22/24 | 0/13 | 30 | 4.00 |
| 测试开发 | v7 | top5 | 1/13 | 23/24 | 0/13 | 42 | 5.00 |
| 测试开发 | v7 | median_0_6 | 9/13 | 22/24 | 0/13 | 13 | 2.69 |
| 测试开发 | v7 | median_2_6 | 9/13 | 22/24 | 0/13 | 14 | 2.77 |
| 测试开发 | v7 | global_0_5 | 8/13 | 8/24 | 7/13 | 1 | 0.69 |

## 验证图片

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

## 测试开发图片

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
