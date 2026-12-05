# 三个模型的动态候选结果

各模型用同一校准集定阈值，验证和测试开发期间冻结。每帧允许选 0–5 路。绿色为正确送入，橙色为误送，红色为漏送。

| 集合 | 模型 | 通过帧 | 阳性命中 | 整帧漏选 | 空候选帧 |
| --- | --- | ---: | ---: | ---: | ---: |
| 验证集 | cross_camera_v1 | 15/25 | 16/43 | 7/20 | 8 |
| 验证集 | 旧 grid | 15/25 | 19/43 | 7/20 | 9 |
| 验证集 | MobileNet-512 | 18/25 | 17/43 | 8/20 | 12 |
| 测试开发集 | cross_camera_v1 | 6/13 | 7/24 | 7/13 | 5 |
| 测试开发集 | 旧 grid | 6/13 | 10/24 | 6/13 | 6 |
| 测试开发集 | MobileNet-512 | 7/13 | 5/24 | 8/13 | 7 |

## 验证集（25 帧）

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

## 测试开发集（13 帧）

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
