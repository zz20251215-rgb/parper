# Tunnel B 四模型完全动态筛选对照

测量时间（北京时间）　2026-12-05T17:37:09+08:00 至 2026-12-05T17:37:30+08:00
设备　NVIDIA GeForce RTX 5070 Ti Laptop GPU。每帧预先上传 12 张原图，四模型轮换顺序，每帧各测 5 次。计时包含模型前向和返回候选相机，排除解码、图像上传及二级分割。

四个模型沿用本次复测在同一组 20 帧校准集上冻结的独立阈值。达到阈值的相机全部入选，每帧可送 0–12 张。测试开发集 13 帧全为阳性。

## 结论

- **优先保住裂纹图时，v8 在这批测试开发帧表现最好。** 命中 19/24 张阳性图，只漏掉 2/13 个整帧；其余三组各漏掉 7/13 帧。v8 多送一些背景，测试误送 7 张，验证误送 19 张。
- **验证集也显示出命中与误送的取舍。** v8 命中最多的裂纹图（23/43），整帧漏选最少（4/20），误送 19 张背景图。v7 误送最少（3 张），命中 17/43 张裂纹图，整帧漏选 7/20。
- **一级速度以旧 grid 最快。** 测试开发 P95 为 grid 6.34 ms、v1 8.08 ms、v7 18.85 ms、v8 19.25 ms。这次只计一级。
- **000275 四组都返回空候选。** 完全动态规则没有强制送图。虽然允许 0–12 张，本批实际最多送了 5 张。

## 复测结果

| 集合 | 模型 | 阳性图命中 | 整帧漏选 | 误送 | 平均送入 | 一级平均 / P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 验证 | cross_camera_v8 | 23/43 | 4/20 | 19 | 1.68 | 19.30 / 24.37 ms |
| 验证 | cross_camera_v7 | 17/43 | 7/20 | 3 | 0.80 | 18.91 / 24.06 ms |
| 验证 | cross_camera_v1 | 16/43 | 7/20 | 11 | 1.08 | 7.68 / 9.18 ms |
| 验证 | 旧 grid | 19/43 | 7/20 | 10 | 1.16 | 5.90 / 7.38 ms |
| 测试开发 | cross_camera_v8 | 19/24 | 2/13 | 7 | 2.00 | 17.28 / 19.25 ms |
| 测试开发 | cross_camera_v7 | 8/24 | 7/13 | 1 | 0.69 | 17.06 / 18.85 ms |
| 测试开发 | cross_camera_v1 | 7/24 | 7/13 | 3 | 0.77 | 7.11 / 8.09 ms |
| 测试开发 | 旧 grid | 9/24 | 7/13 | 4 | 1.00 | 5.44 / 6.34 ms |

[逐帧分数、候选和耗时数据](results.json)。绿框为正确送入，橙框为误送，红框为漏送。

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

