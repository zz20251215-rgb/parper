# Tunnel B 三个一级模型逐帧排序

每行显示 12 路从高分到低分的顺序。**加粗**为原标注中的阳性相机。竖线左边是前 5 路，右边是超出预算的 7 路。所有排名来自冻结权重，未应用阈值。相同分数按相机清单顺序排列。

| 划分 | 模型 | 固定前 5 阳性图命中 | 固定前 5 整帧漏选 | 事后最优 0–5 路通过帧 |
| --- | --- | ---: | ---: | ---: |
| B 验证集 | cross_camera_v1 | 33/43 | 2/20 | 19/25 |
| B 验证集 | 旧 grid | 34/43 | 0/20 | 21/25 |
| B 验证集 | MobileNet‑512 | 35/43 | 1/20 | 21/25 |
| B 测试开发集 | cross_camera_v1 | 19/24 | 0/13 | 12/13 |
| B 测试开发集 | 旧 grid | 20/24 | 2/13 | 11/13 |
| B 测试开发集 | MobileNet‑512 | 19/24 | 1/13 | 8/13 |

事后最优列使用真值挑选该帧的排名前缀长度。错选与漏选合计最多一张计为通过。它用于诊断排序，代表按当前排序可达到的通过帧数上限。

## 测试开发集单阳性帧

数字是唯一阳性相机的名次。名次越小越靠前。

| 帧 | 唯一阳性相机 | cross_camera_v1 | 旧 grid | MobileNet‑512 |
| --- | --- | ---: | ---: | ---: |
| TB_Camera3_001322 | C | 5 | 8 | 9 |
| TB_Camera6_001520 | N | 1 | 1 | 1 |
| TB_Camera7_001292 | M | 1 | 1 | 1 |
| TB_Camera9_000397 | M | 1 | 1 | 4 |
| TB_Camera9_000903 | B | 2 | 2 | 2 |

## B 验证集（25 帧）

| 帧 | 真值阳性 | cross_camera_v1 | 旧 grid | MobileNet‑512 |
| --- | --- | --- | --- | --- |
| TB_Camera3_000211 | I L M N | **L** **M** F **N** **I** ｜ E H D G A C B | **L** **I** **M** E A ｜ F **N** D B C G H | **L** **M** E **I** F ｜ **N** G H D C A B |
| TB_Camera3_000275 | 无 | N B I L D ｜ M F E C G A H | L F I M G ｜ N E B C H D A | D M E N L ｜ I C H F B G A |
| TB_Camera3_001236 | B F G | H **B** **G** I **F** ｜ E M A L C N D | **F** **B** I **G** H ｜ L M C N E D A | H **B** **F** C **G** ｜ D E I M L A N |
| TB_Camera3_001738 | G I L M | F **M** H **G** **L** ｜ **I** C N D E A B | F **L** E **I** B ｜ **G** A **M** C N D H | **G** **I** F **L** B ｜ E H A D N **M** C |
| TB_Camera4_000035 | A B C D | **B** **A** **D** **C** N ｜ M H E F G I L | **B** **C** F **A** M ｜ L G I **D** N E H | **A** **C** **B** H G ｜ F **D** I E M N L |
| TB_Camera4_000337 | A | **A** M E D B ｜ I G L C N H F | E **A** I L F ｜ N B H M D C G | H **A** G C D ｜ M N I B E L F |
| TB_Camera4_000662 | A B C D | **D** **B** G **C** N ｜ **A** M L I F H E | **B** **C** **D** F L ｜ **A** I M G E N H | **D** I **C** **A** **B** ｜ G N M L F H E |
| TB_Camera5_000766 | F | **F** G L C A ｜ M D B N I H E | **F** L M G B ｜ E C I H D A N | M **F** G B A ｜ E L C D I H N |
| TB_Camera5_000850 | L | **L** I E A C ｜ G F N H B D M | **L** M G C F ｜ I D N H B E A | **L** I E A M ｜ G N F D B H C |
| TB_Camera5_001143 | 无 | L I F M G ｜ A N H B C E D | L M G C F ｜ N B I D E H A | M L I G D ｜ A B F C N H E |
| TB_Camera6_000020 | E F H I | D A B G C ｜ **H** N **E** **I** **F** M L | **F** **E** L G B ｜ A **H** **I** C M N D | **E** **H** **I** **F** G ｜ M D B N L A C |
| TB_Camera6_001639 | 无 | H I M E G ｜ N F L B C D A | N H I C A ｜ B E L G F M D | H I N E D ｜ M F C L G B A |
| TB_Camera6_001966 | D | **D** F M G B ｜ I L A N E H C | **D** M L B C ｜ N F H I E A G | L **D** I F B ｜ M A G N C E H |
| TB_Camera7_000298 | G | **G** H N E F ｜ C M D A L I B | **G** F H M N ｜ C E B L D I A | **G** H E F C ｜ M N D B L A I |
| TB_Camera7_000673 | A | **A** M B C D ｜ G L E I N H F | **A** L B M I ｜ F E C N D G H | L M G B **A** ｜ C I H D E F N |
| TB_Camera7_001095 | M | **M** G N L F ｜ A C H D B I E | **M** L I N G ｜ F E D H A C B | **M** G L B I ｜ C D F N A E H |
| TB_Camera7_001128 | M | **M** N L F G ｜ I B C H D A E | **M** L I N G ｜ B F D C H E A | **M** L I N D ｜ G C F B A H E |
| TB_Camera8_000369 | G | F **G** M A H ｜ I C E B L N D | M **G** L F N ｜ I B C E A H D | F **G** H M E ｜ C N B D A I L |
| TB_Camera9_000074 | N | **N** M L H C ｜ A G F I B D E | M **N** I L E ｜ A H F G B D C | **N** M F L G ｜ I B H C D A E |
| TB_Camera9_000356 | 无 | F C H D G ｜ N I A E B L M | N I L H E ｜ F M D A G B C | D C F G M ｜ L B N H E I A |
| TB_Camera9_000398 | C | D **C** I A N ｜ E L B M F H G | **C** D L N M ｜ B H I F G E A | M B F G L ｜ E I **C** N A H D |
| TB_Camera9_000409 | D G H M | **H** **D** N **M** C ｜ I L **G** F B E A | **H** N **D** **G** **M** ｜ C L I F E A B | **M** **D** **H** F N ｜ **G** L C B I A E |
| TB_Camera9_001327 | I L | **L** A M N **I** ｜ H B D G C F E | **L** **I** M N D ｜ C E F H B A G | **L** F M N B ｜ H E D A C G **I** |
| TB_Camera9_001402 | 无 | F M H L N ｜ D I G A B E C | L I F E A ｜ B N M D H G C | F L N H G ｜ M B D C I A E |
| TB_Camera9_001644 | A B C | N H F M G ｜ L **B** **A** D **C** I E | L M F G **B** ｜ I **C** E N H D **A** | **B** N G H L ｜ F **A** M I E **C** D |

## B 测试开发集（13 帧）

| 帧 | 真值阳性 | cross_camera_v1 | 旧 grid | MobileNet‑512 |
| --- | --- | --- | --- | --- |
| TB_Camera3_000265 | B F | **F** H G D E ｜ **B** A C L N I M | **F** G H E N ｜ **B** L M C D A I | H **F** N **B** D ｜ G M L C E I A |
| TB_Camera3_001322 | C | N F E L **C** ｜ I G B H M A D | L I N M F ｜ E B **C** H A G D | M N D F H ｜ G B L **C** I E A |
| TB_Camera3_001658 | L M | **M** **L** G N C ｜ E B I A F D H | **L** I **M** F N ｜ G E H A D C B | F C **L** E A ｜ B **M** G D H N I |
| TB_Camera4_000628 | A B C D | **B** **C** **A** **D** M ｜ L N I G H E F | **B** **C** **A** **D** E ｜ F N M I H G L | **D** **B** **C** N **A** ｜ M G L I H F E |
| TB_Camera4_000850 | E I | **I** G M N L ｜ F D B H C **E** A | M **I** L N **E** ｜ G F C A H B D | **I** N M G F ｜ H C **E** D L B A |
| TB_Camera4_001237 | A E I | **E** **I** G M H ｜ L N F B **A** D C | **I** **E** M L **A** ｜ F N G B H C D | **E** G N **I** H ｜ M **A** L F B C D |
| TB_Camera6_001520 | N | **N** L G D B ｜ M A F I E C H | **N** M L I H ｜ E F D A G B C | **N** B L I G ｜ A C M E F H D |
| TB_Camera7_000770 | C D | **C** H F **D** N ｜ G L M B A E I | **C** G **D** H N ｜ B F L I A E M | L **C** F M **D** ｜ I G B E A H N |
| TB_Camera7_001292 | M | **M** I L N G ｜ H A C F D E B | **M** L N G I ｜ F D B C H A E | **M** G N F H ｜ L I C A B D E |
| TB_Camera9_000397 | M | **M** H N L F ｜ I C A B E G D | **M** N L G H ｜ I D F E C A B | G C F **M** H ｜ L B A N I D E |
| TB_Camera9_000903 | B | F **B** A H I ｜ N L D G C M E | F **B** L N M ｜ G C A I E H D | F **B** A I G ｜ D H L C N E M |
| TB_Camera9_001643 | M N | L H B **M** G ｜ C **N** D F A I E | **N** L **M** A I ｜ H E F D B G C | **M** H F G E ｜ L I C **N** A D B |
| TB_Camera9_001684 | H N | **N** I L C F ｜ **H** D M G B A E | I L G C M ｜ **H** **N** D F E B A | I L **N** C **H** ｜ G M A F D B E |

权重使用三个原运行目录中的 best.pt。cross_camera_v1 的旧投影层键名在内存中对应到当前实现，复算出的 38 帧前 4 相机集合与历史记录完全一致。
