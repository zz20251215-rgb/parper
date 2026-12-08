# 多模型候选路数与分级门控直观对比

## 测试开发集 (test, 13帧)

| 模型与策略 | 阳性命中 | 整帧漏检 | 误送总路数 | 平均送入路数 | 阴性帧跳过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v10_oof large[:13] (p>=0.30, gap=5.0) | 20/24 | 1/13 | 8 | 2.15 | - |
| v11 large[:9] (p>=0.15, gap=5.0) | 16/24 | 3/13 | 6 | 1.69 | - |
| v11 shufflenet_x1_0 (p>=0.15, gap=5.0) | 18/24 | 3/13 | 5 | 1.77 | - |
| v11 small[:9] (p>=0.30, gap=5.0) | 13/24 | 5/13 | 7 | 1.54 | - |

- [TB_Camera3_000265](test_TB_Camera3_000265.jpg) （真值: B F）
- [TB_Camera3_001322](test_TB_Camera3_001322.jpg) （真值: C）
- [TB_Camera3_001658](test_TB_Camera3_001658.jpg) （真值: L M）
- [TB_Camera4_000628](test_TB_Camera4_000628.jpg) （真值: A B C D）
- [TB_Camera4_000850](test_TB_Camera4_000850.jpg) （真值: E I）
- [TB_Camera4_001237](test_TB_Camera4_001237.jpg) （真值: A E I）
- [TB_Camera6_001520](test_TB_Camera6_001520.jpg) （真值: N）
- [TB_Camera7_000770](test_TB_Camera7_000770.jpg) （真值: C D）
- [TB_Camera7_001292](test_TB_Camera7_001292.jpg) （真值: M）
- [TB_Camera9_000397](test_TB_Camera9_000397.jpg) （真值: M）
- [TB_Camera9_000903](test_TB_Camera9_000903.jpg) （真值: B）
- [TB_Camera9_001643](test_TB_Camera9_001643.jpg) （真值: M N）
- [TB_Camera9_001684](test_TB_Camera9_001684.jpg) （真值: H N）

## 验证集 (val, 25帧)

| 模型与策略 | 阳性命中 | 整帧漏检 | 误送总路数 | 平均送入路数 | 阴性帧跳过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v10_oof large[:13] (p>=0.30, gap=5.0) | 29/43 | 1/20 | 12 | 1.64 | 4/5 |
| v11 large[:9] (p>=0.15, gap=5.0) | 27/43 | 3/20 | 23 | 2.00 | 4/5 |
| v11 shufflenet_x1_0 (p>=0.15, gap=5.0) | 26/43 | 1/20 | 25 | 2.04 | 4/5 |
| v11 small[:9] (p>=0.30, gap=5.0) | 23/43 | 4/20 | 24 | 1.88 | 2/5 |

- [TB_Camera3_000211](val_TB_Camera3_000211.jpg) （真值: I L M N）
- [TB_Camera3_000275](val_TB_Camera3_000275.jpg) （真值: 阴性）
- [TB_Camera3_001236](val_TB_Camera3_001236.jpg) （真值: B F G）
- [TB_Camera3_001738](val_TB_Camera3_001738.jpg) （真值: G I L M）
- [TB_Camera4_000035](val_TB_Camera4_000035.jpg) （真值: A B C D）
- [TB_Camera4_000337](val_TB_Camera4_000337.jpg) （真值: A）
- [TB_Camera4_000662](val_TB_Camera4_000662.jpg) （真值: A B C D）
- [TB_Camera5_000766](val_TB_Camera5_000766.jpg) （真值: F）
- [TB_Camera5_000850](val_TB_Camera5_000850.jpg) （真值: L）
- [TB_Camera5_001143](val_TB_Camera5_001143.jpg) （真值: 阴性）
- [TB_Camera6_000020](val_TB_Camera6_000020.jpg) （真值: E F H I）
- [TB_Camera6_001639](val_TB_Camera6_001639.jpg) （真值: 阴性）
- [TB_Camera6_001966](val_TB_Camera6_001966.jpg) （真值: D）
- [TB_Camera7_000298](val_TB_Camera7_000298.jpg) （真值: G）
- [TB_Camera7_000673](val_TB_Camera7_000673.jpg) （真值: A）
- [TB_Camera7_001095](val_TB_Camera7_001095.jpg) （真值: M）
- [TB_Camera7_001128](val_TB_Camera7_001128.jpg) （真值: M）
- [TB_Camera8_000369](val_TB_Camera8_000369.jpg) （真值: G）
- [TB_Camera9_000074](val_TB_Camera9_000074.jpg) （真值: N）
- [TB_Camera9_000356](val_TB_Camera9_000356.jpg) （真值: 阴性）
- [TB_Camera9_000398](val_TB_Camera9_000398.jpg) （真值: C）
- [TB_Camera9_000409](val_TB_Camera9_000409.jpg) （真值: D G H M）
- [TB_Camera9_001327](val_TB_Camera9_001327.jpg) （真值: I L）
- [TB_Camera9_001402](val_TB_Camera9_001402.jpg) （真值: 阴性）
- [TB_Camera9_001644](val_TB_Camera9_001644.jpg) （真值: A B C）
