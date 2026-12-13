# 离线 HTML 深度分析文档与科研插图规范

本文档为隧道裂纹两级级联项目 `docs/html/` 文档重构与科研多面板插图重绘的唯一共享规范（数据源、口径契约、视觉标准、深度分析写作范式与验收门槛）。所有绘图脚本、HTML 文档修订与独立验收均以本文档为基线。

## 1. 共享口径与禁错红线（必须全部满足）

1. **门控档位命名唯一化（纠错 E1）**：
   - `prob_gap`：5 折 OOF 自动保守档，对应 **`p >= 0.03, gap = 5.0`**（`gap_mode=first, max_cameras=6`）；特点为 Val 漏帧 `0/20`、平均 `3.04` 路，但低于背景基线（`0.08–0.10`），纯阴性帧跳过 `0/5`。
   - `prob_03_gap`：推荐工程主档，对应 **`p >= 0.30, gap = 5.0`**（`gap_mode=first, max_cameras=6`）；特点为跨过纯背景基线，Val 跳过 `4/5` 纯阴性帧、平均 `1.64` 路、覆盖 `90.32%`（`93,090 / 103,071` px）、漏帧 `1/20`；Test 开发集平均 `2.15` 路、覆盖 `94.25%`（`26,962 / 28,607` px）、漏帧 `1/13`。
   - 禁止将 `prob_03_gap` 写成 `0.03`；禁止将 `prob_gap` 描述为“仅 gap 无概率门”。
2. **评测口径严格隔离（纠错 E2、E5）**：
   - 任何 Stage 1 选路横向对比表/图必须注明并锁定同一冻结二级模型。当前 `v11_*`（`v11_large_p9_oof`、`v11_small_p9_oof`、`v11_shufflenet_x1_0_oof`）正式级联报告均挂接旧二级 **`MobileNetV3LargeRefineUNet`**，与 `v10_oof` 横向对比时必须使用 `v10_oof + RefineUNet`（Val Dice `55.84%` / Test Dice `47.63%`），严禁将 `v11 + RefineUNet` 标为 `v11 + v4` 或与 `v10_oof + CrackHybridUNet v4`（Val `62.74%` / Test `47.56%`）混排。
3. **模型结构忠实于真实实现（纠错 E3、E7）**：
   - `CrackHybridUNet v4_oof` 架构描述严格对应 `src/stage2/crack_segmenter.py` 与 `docs/stage2/stage2_crack_hybrid_technical_report.md`：包含 `IlluminationDetailStem`（1/1 & 1/2 黑帽暗谷支路）、`MobileNetV3-Large` 编码器、`GlobalSelfAttention2D`（1/32）、`LiteDilatedContext(strip=True)`、`StripSCSEBlock`、`FastRefineBlock` 与 `tile_head`（OOF 校准阈值 `pix=0.40, tile=0.10`）。严禁照搬旧 `RefineUNet` 模块表。
   - `v7–v8` 为单帧 12 路空间跨相机排序（`Large[:13] + Dilated/StripContext + 160/200` 干扰物监督），不含动态窗口或多帧时序；`v11_shufflenet_x1_0` 不含 Spearman 排序损失。
4. **独立指标与缺失值诚实性（纠错 E4、E6）**：
   - `CrackHybridUNet v3_oof` 独立指标从 `outputs/runs/stage2/stage2_crack_hybrid_v3_oof/metrics.json` 读取（Val Dice `56.99%` / Prec `59.06%` / Rec `55.07%`；Test Dice `47.88%` / Prec `42.80%` / Rec `54.34%`），严禁用 `v10 + v3` 级联 Dice 静默顶替独立 Dice，严禁将缺失值画成零高度柱。
   - 数据集统计严格以实测为准：全集 128 组（Train 90 / Val 25 / Test 开发集 13）；仅 1 路阳性的完整画面在全集 128 组中为 **39 组**（非 139 帧）。
   - 13 组 `test` 统一称 **“测试开发集（13 组全阳性）”**，在边界章节集中交代其已参与多轮迭代且无纯阴性帧，不在每段结论后重复堆叠免责声明。
5. **路径契约对齐 `main` 重构目录**：
   - 源码：`src/{core,stage1,stage2,cascade,legacy}/`
   - 脚本：`scripts/{data,stage1,stage2,cascade,tools,legacy}/`
   - 产物：`outputs/runs/{stage1,stage2,legacy}/`、`outputs/reports/{stage1,stage2,cascade,data_audit,legacy,model_architecture}/`
   - 文档：`docs/{stage1,stage2,cascade,legacy}/` 与 `docs/html/`

## 2. 绘图后端与产物契约

- **技术栈**：纯 `.venv` 既有 `matplotlib 3.11.2 + numpy 2.5.4 + Pillow 13.0.0`（零新增依赖）。
- **脚本入口**：`scripts/tools/build_report_figures.py`（支持 `--figures fig02 fig03 fig06` 选择性生成或全量生成）。
- **架构图规则**：遵循 `AGENTS.md`，模型架构图继续复用 PlotNeuralNet 正式产物（`docs/html/assets/images/cross_camera_ranker_v10_architecture.png`、`cascade_audit_v2_architecture.png`），不以 matplotlib 替代架构图。
- **双格式同步输出**：
  1. 矢量 **SVG**（`svg.fonttype = 'none'`）输出至 `docs/html/assets/charts/<name>.svg`，供离线 HTML 相对路径无损引用；
  2. **300 DPI PNG** 输出至 `tmp/chart_previews/<name>.png`（`.gitignore` 忽略目录，不污染 Git 状态），用于人工与顾问视觉巡检（核查文字重叠、裁切、对齐、留白与信息密度）。

## 3. 视觉设计规范（出版级克制风格）

1. **全站锁定语义色板**（Okabe-Ito 科研色盲友好变体，所有图与所有子面板语义严格一致）：
   - 主线方案 / 验证集（Val）：深海蓝 `#1B4F72`（强调） / 钢蓝 `#2E86AB`（实线、实心标记）
   - 测试开发集（Test） / 关键警示：赤陶橙 `#C85A17`（虚线或空心/菱形标记）
   - 轻量候选 / 正向增益 / 阴性抑制：青松绿 `#1F7A6E`
   - 失败退化 / 漏检 / 水渍误报：砖红 `#B83A3A`
   - 历史淘汰基线 / 参考线 / 解码固定项：中性灰 `#64748B`（线条）与 `#CBD5E1`（填充）
   - 辅助强调 / 析出物或次级系列：靛紫 `#6D597A`、暖琥珀 `#D9822B`
2. **排版与字体**：
   - 中文字体栈：`['Microsoft YaHei', 'SimHei', 'DejaVu Sans']`（Windows 上 `Noto Sans SC` 为 Variable Font，Matplotlib 会回退到 100 极细字重导致发虚，故首选固定字重饱满的 `Microsoft YaHei`），`axes.unicode_minus = False`。
   - 画布宽幅多面板（双栏 `12.0 × 4.8–5.4 in`、三栏 `13.5 × 4.6–5.0 in`、复合 `12.5 × 6.8 in`），适配 HTML 1040px 阅读容器；使用 `layout='constrained'` 或精确 `GridSpec` 留足面板间距与底注空间。
   - 关闭上、右坐标脊线（`spines.top/right = False`），仅保留极浅水平虚网格（`#E2E8F0`, `lw=0.7`）。
   - 字号阶梯：主标题 `13–14 pt` Bold（左对齐，直给诊断结论而非空泛名称）、副标题/口径说明 `9.5 pt` `#475569`、面板标题 `(a) ...` `10.5–11 pt` Bold、轴标题 `9.5–10 pt`、刻度与 Direct Label `8.5–9 pt`、数据来源底注 `8 pt` `#64748B`。
3. **高信噪比原则**：
   - **Direct Labeling 优先**：关键折线末端、工作点、拐点直接贴附避让标签，减少孤立图例；禁止将长文字硬塞进小圆气泡内。
   - **参考线与注释带**：标出关键物理基线（如 `grid`/`evidence_v1` 基准线、`0.08–0.10` 背景概率带、58 ms 解码固定墙、帕累托前沿）。
   - **统计诚实性**：气泡大小按面积比例（`s` 与数值线性，即半径 $\propto \sqrt{\text{value}}$）；柱状图一律从 0 起算；极小分段（<1 ms）合并为“路由/回传及其他”并标注精确毫秒，禁止出现肉眼不可见图例噪音。

## 4. 新版 9 张深度科研插图规划（Fig 1 – Fig 9）

| 编号 | 文件名 | 核心问题与多面板结构 | 精确数据来源（`main`） | 切片归属 |
| :--- | :--- | :--- | :--- | :--- |
| **Fig 1** | `fig01_dataset_physics.svg` | 3 面板：(a) 阳性切块裂缝像素对数分布与极细区（`<=300 px`）；(b) 每帧阳性路数（0–6 路）分布与固定 top-k 浪费/漏检区；(c) 裂缝/水渍/析出物像素体量与 3×4 相机阳性空间热图 | `outputs/reports/data_audit/camera_label_audit/geometry.json`、`data/processed/TACK_Tunnel_B/full_frames/manifest.json` | Slice 2 |
| **Fig 2** | `fig02_stage1_evolution_and_stability.svg` | 2 面板：(a) Stage 1 `v1`–`v10_oof` 四代演进轨迹（浅色阶段背景带 + `grid`/`evidence_v1` 基准虚线 + Val/Test `win_rate` 与 `k=4` 覆盖）；(b) 训练稳定性对比（`v8` 单帧剧震 vs `v10_oof` `batch_frames=4 + EMA` 平滑收敛，标标准差 `σ`） | `outputs/runs/stage1/cross_camera_ranker_v{1..10*}/comparison.json`、`v8/history.json`、`v10_oof/history.json` | **Slice 1** |
| **Fig 3** | `fig03_oof_calibration_and_gating_mechanism.svg` | 3 面板：(a) Platt 校准前后分布与 ECE/NLL 改善 + 阳性相机与纯阴性帧最大概率分布（标 `0.08–0.10` 背景基线及 `p=0.03`/`p=0.30` 阈值线）；(b) 150 组 OOF 门控帕累托前沿（平均路数 vs 候选覆盖率，色标阴性跳过率，星标两档工作点）；(c) 帧内排序分断崖剖面（多裂纹帧 vs 纯阴性帧） | `outputs/runs/stage1/cross_camera_ranker_v10_oof/oof_calibration.json`、`outputs/reports/cascade/camera_cascade_v10_oof.json` | **Slice 1** |
| **Fig 4** | `fig04_v11_backbone_pareto_and_failure.svg` | 2 面板：(a) `v10_oof` 与 `v11` 三主干时延（均值+P95误差棒）vs Val/Test `prob_03_gap` 覆盖率哑铃帕累托图（面积映射参数量 + 标注算子瓶颈）；(b) 关键退化帧 `TB_Camera4_000662` 4 模型 × 12 路相机排序热图/位次反转解剖 | `outputs/runs/stage1/cross_camera_ranker_v{10,11*}_oof/comparison.json`、`outputs/reports/cascade/camera_cascade_v{10,11*}_oof.json`、`outputs/reports/stage1/cross_camera_v11_compare/results.json` | Slice 2 |
| **Fig 5** | `fig05_historical_routes_elimination.svg` | 2 面板：(a) 统一效率-覆盖平面（送检占比 vs 覆盖率，同挂接旧 `RefineUNet`：全 12 路、单路分类器、固定 `grid` top-k、单阈值 301 点扫描、`v8`、`v10_oof`）；(b) 同口径级联最终 Dice/Recall 对比（严格隔离旧二级与 `CrackHybridUNet v4`） | `outputs/reports/legacy/tile_gate_adapted_cascade_*.json`、`outputs/reports/cascade/camera_cascade_threshold_b.json`、`outputs/reports/legacy/dynamic_roi_grid_v1_*.json`、`outputs/reports/cascade/camera_cascade_v10_oof.json` | Slice 2 |
| **Fig 6** | `fig06_stage2_error_decomposition.svg` | 3 面板：(a) 阴性块误报像素语义分解（`纯0` vs `160水渍` vs `200析出物`，揭示水渍 FP 7× 压降）；(b) 阳性切块按尺寸分桶（`1–300` / `301–1000` / `>1000 px`）Dice 分组折线（暴露极细裂缝共性短板）；(c) 独立 Dice vs 挂接 `v10_oof` 级联 Dice 坡度图（从 `v3/metrics.json` 补齐 `v3_oof` 真实独立值） | `outputs/reports/stage2/stage2_crack_hybrid_v{1,2,4_oof}_bench.json`、`outputs/runs/stage2/stage2_crack_hybrid_v3_oof/metrics.json`、`outputs/reports/cascade/camera_cascade_v10_crack_hybrid_v*.json`、`outputs/reports/cascade/camera_cascade_v10_oof.json` | **Slice 1** |
| **Fig 7** | `fig07_e2e_latency_amdahl_and_scaling.svg` | 2 面板：(a) Val/Test 全 12 路 vs 级联水平分段耗时瀑布（标 58 ms 解码固定墙占比 49%→64%，合并 <1 ms 项）；(b) 190 条逐帧延迟随选中路数 `k=0..6` 缩放散点+中位线（标级联盈亏平衡点与 `k=0` 跳过收益） | `outputs/reports/cascade/cascade_latency_v10_p030_stage2_v4_20261208_preloaded.json` | Slice 2 |
| **Fig 8** | `fig08_difficulty_v3_cooccurrence_and_error.svg` | 2 面板：(a) 6×6 困难集标签共现矩阵热图（60 行复合难例结构）；(b) 逐块裂缝像素数（对数 X）vs 二级 Recall（Y）散点图（区分一级命中/漏选与贴边，标双阶段联合盲区） | `outputs/reports/data_audit/difficulty_set_v3/manifest.json` | Slice 2 |
| **Fig 9** | `fig09_cross_tunnel_domain_shift.svg` | 2 面板：(a) Tunnel B Val → Test → Tunnel A/C 的 Dice/Recall/Precision 衰减坡度图（标精确落差 `Δ`）；(b) 跨隧道平均窗口预算与整帧漏检率对比 | `outputs/reports/legacy/dynamic_windows_v2_{val,test,tunnel_ac}.json` | Slice 2 |

实景案例对比图复用（复制至 `docs/html/assets/images/`）：
- `test_TB_Camera4_000628.jpg`、`val_TB_Camera3_000275.jpg`（来自 `outputs/reports/stage1/cross_camera_v10_compare/`）
- `val_TB_Camera4_000662.jpg`（来自 `outputs/reports/stage1/cross_camera_v11_compare/`）

## 5. 文档四段式深度写作范式与页面分工

### 5.1 核心章节写作范式
每个核心分析小节均须按 **「数据现象 → 机理归因 → 具名失败模式与边界 → 工程决策」** 组织，禁止用文字复述表格数字，禁止空洞套话与重复粘贴同套 KPI 摘要。

### 5.2 页面分工矩阵
- **Slice 1 样板页（2 篇）**：
  - `docs/html/cross_camera_v10_technical_report.html`：嵌入架构图、Fig 2、Fig 3 及 2 张实景图；深度剖析四代跃迁、双头解耦、Platt 校准与 `0.08–0.10` 背景基线机制。
  - `docs/html/stage2_crack_hybrid_technical_report.html`：嵌入 Fig 6（Slice 2 补挂 Fig 1/Fig 7）；彻底修正 `CrackHybridUNet` 模块表，剖析阴性水渍 FP 治理、极细裂缝短板与 OOF 校准权衡。
- **Slice 2 全量页（其余 13 篇）**：
  - `index.html`（总门户与决策导航，挂 Fig 2/6/7）、`cross_camera_v11_technical_report.html`（挂 Fig 4 + `val_TB_Camera4_000662.jpg`，彻底纠错 E2/E7）、`camera_cascade_results.html`（挂 Fig 5/3/7）、`stage1_feishu_guide.html`（挂 Fig 1/2/3，纠错 E1/E6/E7）、`project_status.html`（单一事实总账，挂 Fig 8）、`experiment_log.html`（挂 Fig 2/5/8）、`iteration_plan.html`（挂 Fig 8）、`segmentation_roadmap.html`（挂 Fig 5/9）、`dynamic_window_results.html`（挂 Fig 9），以及 4 篇历史归档页（`camera_classifier_results.html`、`camera_selection_round1.html`、`camera_classifier_plan.html`、`dynamic_window_plan.html`）全面对齐新路径与去模板化。

## 6. 验收硬标准

1. **自动化口径与链路断言（`tests/test_html_docs.py`）**：所有引用 JSON 路径存在、无跨二级混比、`prob_gap`/`prob_03_gap` 口径正确、`v3` 独立指标来自 `v3_oof/metrics.json`、所有 SVG 为合法 XML 且相对链接 0 断链。
2. **真实渲染视觉终审**：所有新图表必须输出 300 DPI PNG 并逐张人工/顾问审图，0 重叠、0 裁切、0 溢字、语义配色一致、5 秒可读。
3. **文档深度检查**：核心页符合四段式分析范式，无 E1–E7 历史错误残留。
