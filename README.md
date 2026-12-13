# 隧道裂缝识别

更新：2026-12-13。基于 TACK Tunnel B，当前主线采用每帧 12 张 512×512 相机原图的两级级联：Stage 1 使用跨相机双头证据排序器 `v10_oof`，按概率阈值与 Gap 截断选出候选相机；Stage 2 使用 `CrackHybridUNet v4_oof` 对选中原图做原分辨率分割。v11 提供三组轻量主干消融，`v11_shufflenet_x1_0` 作为轻量备选。主机实验、预加载端到端时延和分批 TorchScript 一致性已完成；独立泛化、CUDA 多输入严格一致性、FP16 与目标设备验收仍未完成。

## HTML 文档入口

离线文档总入口：[docs/html/index.html](docs/html/index.html)。

| 页面 | 内容 |
| --- | --- |
| [工作空间总门户](docs/html/index.html) | Stage 1/Stage 2 当前 KPI、v10/v11 对比、端到端时延、困难集 v3 与 14 篇专题导航 |
| [项目状态](docs/html/project_status.html) | 当前结论、v11 三主干、Stage 2 v4、时延与验收缺口 |
| [实验迭代记录](docs/html/experiment_log.html) | v1–v11、Stage 2 v1–v4、门控与预加载时延时间线 |
| [迭代计划](docs/html/iteration_plan.html) | 当前主线、轻量选型、困难集复核与端到端优化顺序 |
| [Stage 1 技术讲解](docs/html/stage1_feishu_guide.html) | 两级级联设计、v1–v10_oof 演进与 v11 取舍 |
| [12 路相机级联](docs/html/camera_cascade_results.html) | 历史阈值实验、当前推荐门控与轻量备选 |
| [跨相机 v10 技术报告](docs/html/cross_camera_v10_technical_report.html) | 双头证据排序、OOF 校准、门控和 Stage 2 联动 |
| [跨相机 v11 技术报告](docs/html/cross_camera_v11_technical_report.html) | large/small/shufflenet 三主干消融与 `prob_03_gap` 口径 |
| [分割技术路线](docs/html/segmentation_roadmap.html) | 当前两级级联、历史路线与验收门槛 |
| [CrackHybridUNet 技术报告](docs/html/stage2_crack_hybrid_technical_report.html) | Stage 2 v1–v4 架构、指标、时延与 v11 对接现状 |
| [动态窗口实验结果](docs/html/dynamic_window_results.html) | 拼接图平移窗、风险头停选与 Tunnel A/C 跨隧道退化 |
| [相机分类实验结果](docs/html/camera_classifier_results.html) | MobileNetV3/ShuffleNet 校准点、水渍误送与替代原因 |
| [首轮相机筛选](docs/html/camera_selection_round1.html) | 原版第 31 轮、浅层版第 52 轮与 5 路上限 |
| [相机分类实验计划](docs/html/camera_classifier_plan.html) | 单路二分类计划的历史归档 |
| [动态窗口计划](docs/html/dynamic_window_plan.html) | 一级动态选框方案的历史归档 |

## 核心结果

| 对象 | 指标 |
| --- | --- |
| Stage 1 `v10_oof` | Val/Test Pairwise Win Rate 89.92% / 96.15%；参数量 1,062,122；Stage 1 均值/P95 19.78/24.32 ms |
| 推荐门控 `p≥0.30, gap=5.0` | Val 平均 1.64 路、候选覆盖 90.32%、漏帧 1/20；Test 平均 2.15 路、覆盖 94.25%、漏帧 1/13 |
| `v11_large_p9` | 396,826 参数；Stage 1 均值/P95 16.66/19.49 ms；Test Win Rate 92.74%；`prob_03_gap` Test 覆盖 87.05%、漏帧 3/13、Dice 49.11% |
| `v11_small_p9` | 458,042 参数；Stage 1 均值/P95 7.99/9.39 ms；Test Win Rate 86.75%；`prob_03_gap` Test 覆盖 69.17%、漏帧 5/13、Dice 40.78% |
| `v11_shufflenet_x1_0` | 549,406 参数；Stage 1 均值/P95 12.45/13.51 ms；Test Win Rate 93.16%；`prob_03_gap` Test 覆盖 88.85%、漏帧 3/13、Dice 48.53% |
| Stage 2 `CrackHybridUNet v4_oof` | 2,032,956 参数；独立 Val Dice 59.54%、Test Dice 46.33%；TorchScript bs=1/2/6 最大差 0.0 |
| `v10_oof + v4_oof` | Val 级联 Dice 62.74%、Recall 58.46%；Test 级联 Dice 47.56%、Recall 50.89% |
| 预加载端到端 | Val 均值/P95 89.63/101.85 ms、11.16 FPS；Test 94.43/104.55 ms、10.59 FPS |
| 相对全 12 路 | Val 均值节省 28.44 ms（24.09%）；Test 节省 25.21 ms（21.07%） |

`prob_03_gap` 指概率阈值 0.03 与 gap=5.0 同时生效；`prob_gap` 只应用 gap=5.0。v11 正文与表格引用时保留策略名，不把两组选路结果拼接。

## 数据与推理协议

1,536 张 512×512 图片组成 128 组同步画面，每组 12 路：

```text
A B C D
E F G H
I L M N
```

系统每帧接收 12 张相机原图。Stage 1 输出每路概率与排序分数，经概率阈值和 Gap 截断得到相机 ID 列表；Stage 2 只处理选中原图，掩膜按相机 ID 返回。2048×1536 拼接图用于展示和历史评估。训练/验证/测试开发划分为 90/25/13 组，完整画面阳性/阴性为 82/8、20/5、13/0。测试开发集已参与多轮开发，最终泛化结论使用独立盲测集。

## 图表脚本与产物

图表生成入口：[scripts/generate_stage1_charts.py](scripts/generate_stage1_charts.py)。

```bash
python scripts/generate_stage1_charts.py
```

脚本读取 `outputs/runs/cross_camera_ranker_*_oof/comparison.json`、`outputs/reports/cascade_latency_*_preloaded.json` 与已有实验报告，输出 `docs/html/assets/charts/` 下的 8 张 SVG。HTML 页面通过相对路径引用图表，不依赖外部 CDN。图表生成后检查标签、数值、裁切、图注与页面正文的口径一致性。

## 目录

- `src/`：模型、数据、几何与路由实现。
- `scripts/`：训练、评测、图表和辅助工具入口。
- `data/TACK_Tunnel_Data/`：原始数据；`data/processed/TACK_Tunnel_B/`：划分与整图清单。
- `outputs/runs/`：训练权重与逐次运行记录；`outputs/reports/`：评测、端到端时延和困难集分析。
- `docs/`：Markdown 长期文档；`docs/html/`：15 篇离线 HTML 文档与图表资源。
- `tmp/`：临时审计与预览，不作为正式交付物。

## 环境与复现

已有环境为 Python 3.12、PyTorch 2.11.0+cu128、CUDA 12.8。重建环境：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

数据准备与拼接：

```bash
.venv/bin/python scripts/prepare_tack.py
.venv/bin/python scripts/stitch_tack.py
```

Stage 1 训练入口为 `scripts/train_cross_camera_ranker.py`，级联评测入口为 `scripts/benchmark_camera_cascade.py`。Stage 2 训练入口为 `scripts/train_stage2.py`，独立评测与导出一致性入口为 `scripts/benchmark_stage2.py`。输出目录必须不存在，使用新的运行名。预加载时延报告来自 `outputs/reports/cascade_latency_v10_p030_stage2_v4_20261208_preloaded.json`，其计时边界不含本地文件读取、网络获取、标注 I/O、评分、模型加载和进程启动。

针对性检查：

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## 验收边界

- 测试开发集 13 组全为阳性且已参与多轮开发，独立同域时段、外部场景与阴性整帧盲测未完成。
- 困难集 v3 含 60 行、27 组；自动标签与视觉抽样完成，逐项人工形态、真实跨块与标签争议记录未完成。
- CUDA 多输入严格一致性未通过；FP16、ONNX、INT8 与目标后端未验收。eager FP32 仍是质量基线。
- 预加载时延是主机端测量，目标设备平均/P95、FPS、内存与能耗尚未验收。
- 裂缝宽度、长度、连通性等几何指标尚无物理标定与误差范围。

## 历史与架构图

早期 `grid` 选块、单路分类和拼接图动态窗口文档保留在 `docs/html/` 与 `docs/*.md`，用于解释停止原因和对照指标。历史级联审计图 `cascade_audit_v2_architecture.png` 描述 grid 选块与 U-Net 分割入口；`cross_camera_ranker_v10_architecture.png` 描述当前 v10 双头证据排序器。

PlotNeuralNet 是历史架构图后端。脚本生成 TikZ，经 Tectonic 编译 PDF，再渲染 PNG 检查标签、连线、间距与裁切。布局检查通过后才导出正式产物；预览版本不作为交付物。
