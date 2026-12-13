# 隧道多相机两级级联裂纹分割：JCR Q2 论文研究计划与实验规范

本文档为 `feat/q2-paper-experiments` 分支的共享规范基线，整合一线实验审计、Paul Klay 16 Golden Rules 与 `mikutyan4/P-Accept` Stage A/B/C/D 防否决协议，作为后续实验、图表、论文初稿与多轮审查的唯一口径来源。

---

## 1. 目标期刊与投稿定位（已锁定）

- **主投期刊**：*Sensors* (MDPI, JCR Q2, 2025 JIF 4.0, Instruments & Instrumentation)。定位契合多传感器同步成像巡检、结构健康监测（SHM）与诚实局限分析。
- **备选期刊**：*IEEE Access* (JCR Q2)。
- **暂不首选**：*Journal of Real-Time Image Processing* (Springer) 需边缘嵌入式（Jetson/TensorRT）FP16 一致性实测，当前仓库仅有笔记本 RTX 5070 Ti Eager FP32 实测，暂不强行声明 edge real-time。
- **拟定英文主标题**：*When Does Camera Gating Improve Crack Segmentation? Cross-Camera Evidence Ranking with Calibrated Skipping for Multi-Camera Tunnel Lining Inspection*

## 2. 核心科学贡献（严格避免 incremental repackaging）

每条贡献绑定明确的可证伪实验与替代解释对照：

1. **C1 同步多相机集合级门控与校准零路跳过**：将 12 路同步相机建模为置换等变集合（Cross-Camera Self-Attention + 帧内相对特征 `tokens - frame_mean`），解耦排序头与独立概率头，使用按帧分组 OOF 拟合 Platt 校准以允许纯阴性帧整帧零路输出。以「逐路独立分类器」「单排序头固定 top-k」「全 12 路 + 二级 `tile_head` 自门控」「grid top-6」「随机 k」「Oracle」为正面替代解释对照。
2. **C2 门控增效与提速的精确切换条件（Paul Klay Rule 11 Switching Value）**：
   - **精度切换条件（精确恒等式）**：设全 12 路分割真阳性像素为 $T$、误报像素为 $F$、漏报像素为 $N$，全覆盖微平均 $\text{Dice}_{\text{full}} = \frac{2T}{2T + F + N}$。引入门控后减少误报 $\Delta F \ge 0$、损失真阳性 $\Delta T \ge 0$（转入漏报，故总正样本 $T+N$ 不变），则门控提升全局微平均 Dice（$\text{Dice}_{\text{gate}} > \text{Dice}_{\text{full}}$）当且仅当：
     $$\frac{\Delta F}{\Delta T} > \frac{2}{\text{Dice}_{\text{full}}} - 1$$
     当 $\Delta T = 0$ 且 $\Delta F > 0$ 时无条件成立。归一化对数交换比 $R = \log_{10}\!\left(\frac{\Delta F / \Delta T}{2/\text{Dice}_{\text{full}} - 1}\right)$ 满足 $R > 0 \iff \Delta\text{Dice} > 0$。
   - **算力切换条件**：设一级全帧推理耗时 $t_1$、单相机二级推理边际耗时 $t_2$、平均选路数 $\bar{k}$，则门控 GPU 净提速当且仅当 $t_1 < (12 - \bar{k})\,t_2$；加速比上限由 $12\,t_2 / t_1$ 锁死。
   - **实证覆盖**：在至少 6 个二级模型（仓库已有 UNet、ResNet34-UNet、RefineUNet、CrackHybrid v1/v3/v4 + 外部基线 DeepLabV3+、SegFormer-B0、EfficientCrackNet/DeepCrack）× 4 个评测域（B-val、B-test、A、C）验证全部数据点严格落于切换条件象限内。
3. **C3 跨隧道评测协议与阴性误报治理**：以 TACK Tunnel B 训练，先在冻结的 Tunnel A/C 100 组（81 阳 / 19 阴）执行预注册零样本盲测；若触发预设崩溃判据，单独隔离执行三层诊断、目标域重校准、留一隧道（LOTO: B+A→C, B+C→A）与目标域少样本标注量恢复曲线（$k \in \{0, 5, 10, 20\}$），给出恢复同域 90% 性能的标注切换阈值，并量化水渍/析出物（掩膜值 160/200）干扰监督对阴性误报率（Neg-FPR）的贡献。

*注：`CrackHybridUNet` 内部组件（黑帽照明先验、条带卷积、scSE、1/32 自注意力）在论文架构表中逐项标注“沿用/改造/新增”及原始前作引用，以消融实验支撑精度基线，不单独申报为创新。*

## 3. 实验队列与优先级

### P0：零训练实证闭环（最高优先级）
- **P0-0 预注册**：落盘 [preregistration.md](preregistration.md) 并原子提交冻结 commit 哈希。
- **P0-1 A/C 外部数据获取与审计**：从 HuggingFace `TACK-project/TACK_Tunnel_Data`（revision `352da6d82b7d2fb2097ffb93baab2ddbdce820b8`）拉取 Tunnel A 与 Tunnel C 全部 12 路齐全帧（100 组 / 1,200 张 512×512 tile + 1-band 掩膜）至共享只读目录 `D:\Desktop\Tunnel\writeparper\data\external\TACK_Tunnel_AC\`，生成与 B 严格同构的 `manifest.json`，校验掩膜值集合 `{0,40,160,200}`、与 B 像素哈希零重复、19 帧阴性干扰物（160/200）占比、亮度直方图与裂纹前景占比。
- **P0-2 Tunnel B 划分近重复审计**：对 B 的 train / val / test 进行感知哈希（dHash/pHash）与冻结特征最近邻距离审计，披露同序列相邻帧相似度。
- **P0-3 A/C 冻结零样本评测**：在 `benchmark_camera_cascade.py` 回归逐位复现现有 `v10+v4` B-val/B-test 数值后，冻结全部权重与阈值，在 A/C 跑 6 种路由（全 12 路、`v10` 主运行点、`v10` 仅排序 top-k $k\in\{1,2,3,4,6\}$、Oracle、grid top-6、全 12 路 + `v4` tile 自门控），同时计算微平均 Dice、IoU、clDice、2 px 容差 F1、逐帧宏平均 Dice、Neg-FPR（连通域 $\ge 50$ px 与 $\ge 1$ px 双口径）及 10,000 次帧级配对 bootstrap 95% CI。
- **P0-4 C2 切换条件 24+ 点验证**：已有 6 个二级权重 × 4 域（B-val/B-test/A/C）在全覆盖与 `v10` 门控下的 $(\Delta F, \Delta T, \text{Dice}_{\text{full}}, \Delta\text{Dice})$ 实测。
- **P0-5 时延三口径与算力前沿**：GPU-only、串行解码、多线程解码+预取流水线三口径实测，并测量不同重度二级模型下提速随 $t_2$ 的实测曲线，用 `torch.utils.flop_counter.FlopCounterMode` 统计 FLOPs。

### P1：单变量消融与外部 SOTA 基线（同口径协议）
- 消融与外部基线统一采用“单次全量训练、无 OOF、B-val 校准阈值（并另报固定 0.5）”同族协议，重训同协议完整基线 `v10_noOOF`、`v4_noOOF`（OOF 本身作为 C1 消融项）。
- **Stage 1 消融**：① 去跨相机注意力与相对 token（逐路独立打分）；② 单排序头 + 固定 top-k；③ 去干扰物监督（`distractor_weight=0`）；④ OOF vs B-val 校准（无需训练）。
- **Stage 2 消融**：① 去 `IlluminationDetailStem`；② 去 1/32 全局注意力；③ 去干扰物辅助头与 tile 头；④ tile 门控开/关（无需训练）。
- **外部基线**：在 `.venv` 安装 `segmentation-models-pytorch` 与 `timm`（核查 License 与版本，仅限实验所需），同划分/同增强/同轮数训练 DeepLabV3+、SegFormer-B0 及轻量裂纹专用基线（EfficientCrackNet 或 DeepCrack），同时评测独立分割与挂接 `v10` 门控，补充 C2 散点与精度-时延前沿。

### P2：条件跨域修复（仅在 P0-3 触发预注册崩溃判据时启动，协议与零样本完全分离）
- 按三层诊断树（数据/场景 → 路线/模块假设 → 工程加载）定位瓶颈；
- R1 目标域重校准（A 校测 C / C 校测 A）；
- R2 光度/纹理鲁棒增强重训；
- R3 留一隧道 LOTO（B+A→C, B+C→A）与目标域少样本标注量曲线（$k=0,5,10,20$）。

### P3：可选附录
- DeepCrack 537 张单视角公开基准迁移检验（放附录，如实报告）；
- 关键消融补 2 个随机种子。

## 4. 写作哲学（Paul Klay 16 Golden Rules）与 P-Accept 审查标准

- **叙事结构**：沙漏式引言（Rule 12）→ 先给精确切换条件再讲方法（Rule 11/13）→ 结论句式图题与一图一结论（Rule 14）→ 四象限对称失败分析（Rule 9/10）→ 诚实局限（笔记本地 GPU、eager FP32、无边缘实测、标注宽度敏感性）。
- **LaTeX 源码与编译**：在 `docs/paper/manuscript/` 编写标准学术 LaTeX（可采用 MDPI Sensors 或标准双栏模板），用本机 `.tools/bin/tectonic.exe` 编译输出完整 PDF，视觉检查每一页版式与插图。
- **P-Accept 审查**：复用 `P-Accept` v3.0.0 协议（盲审去标识 + Stage A 刑侦级审计 `fatal_flaw_severity` + Stage B 六维排名 + Stage C 双向正反方辩论 + Stage D 校准），以真实 *Sensors* OA 论文 PDF 池作为参考标尺，执行至少 2 轮异构模型审查并消灭全部 `fatal` 与 `major` 缺陷。
