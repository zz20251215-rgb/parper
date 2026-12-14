# Google Colab Pro (NVIDIA L4 + High-RAM) 云端训练配置与运行指南

本文档基于 Google Colab 官方文档、`googlecolab/colab-vscode` 与 `segmentation-models-pytorch >= 0.4.0` 一手核查编写，配合 [notebooks/colab_train.ipynb](../notebooks/colab_train.ipynb) 与 `scripts/paper/run_q2_cloud_suite.py` 使用。

---

## 1. 推荐硬件配置

- **首选配置**：**NVIDIA L4 (24 GB VRAM) + High-RAM**（Notebook `metadata` 已预设 `accelerator: "GPU"`, `colab.gpuType: "L4"`, `colab.machine_shape: "hm"`）。
  - L4（Ada Lovelace, `sm_89`）原生支持 **TF32 + BF16**，训练脚本通过 `--amp auto` 自动启用 `bfloat16` 且关闭 `GradScaler`，24 GB 显存可稳定使用 `batch-size 16`。
  - 整套 Q2 论文 P1+P2 实验队列预计耗时 **1.2–1.6 小时**，约消耗 **7–8 Compute Units**（占 Google AI Pro 月度 200 CU 不足 4%）。
- **备选配置**：A100 (40/80 GB) + High-RAM（适合后续大规模 5 折 OOF / 多种子连跑）。
- **不推荐**：T4（无原生 BF16，耗时约 3–4×）。

## 2. 一键启动方式（推荐浏览器端）

因仓库 `zz20251215-rgb/parper` 为 **PUBLIC**，无需配置 GitHub Token 即可一键打开并免认证克隆：

1. 直接点击链接在 Colab 浏览器打开：
   `https://colab.research.google.com/github/zz20251215-rgb/parper/blob/dev/q2-cloud-experiments/notebooks/colab_train.ipynb`
2. 在顶部菜单确认：`代码执行程序 (Runtime) -> 更改运行时类型 (Change runtime type)` → 勾选 **L4 GPU** 与 **高 RAM (High-RAM)** → 点击保存并连接。
3. 依次运行 Notebook 单元格（或直接点击 `全部运行`）：
   - **Cell 1（环境与硬件校验）**：核对 GPU 型号/BF16、开启 TF32，按 `pip install -q --no-deps timm && pip install -q segmentation-models-pytorch` 安装扩展基线库（不覆盖 Colab 原生 CUDA PyTorch）；
   - **Cell 2（挂载 Drive 与拉取代码/数据）**：挂载 Google Drive（如已通过 VS Code 预挂载则自动复用），将代码克隆至本地高速盘 `/content/parper`，并调用 `scripts/data/prepare_tack_external.py` 在 15 秒内从 HuggingFace 拉取 Tunnel A/C 100 组至本地盘；
   - **Cell 3（轻量自检）**：运行无 GPU/快速集成测试确认代码与数据完好；
   - **Cell 4（一键运行 Q2 云端实验队列）**：调用 `scripts/paper/run_q2_cloud_suite.py`，支持断点续跑（检测 Drive 中的 `DONE.json` 自动跳过已完成任务），每完成 1 个实验立即同步权重、日志与 4 域评测 JSON 到 `/content/drive/MyDrive/tunnel_crack_runs/q2_suite/`；
   - **Cell 5（自动释放 GPU）**：默认开启 `AUTO_UNASSIGN_ON_FINISH = True`，队列全部完成并同步后调用 `google.colab.runtime.unassign()` 自动断开释放 GPU，避免空烧 Compute Units。

## 3. 避坑与运行注意事项

- **保持标签页在线**：关闭标签页后 24h Background Execution 属于 Colab Pro+ / Google AI Ultra 权益；Google AI Pro 需保持浏览器标签页打开。即使意外断连，重连后再次运行 Cell 2 与 Cell 4 即可自动跳过已完成任务断点续跑。
- **严禁直接从 Google Drive 读取训练图片**：`/content/drive` 为 FUSE 挂载，高频读取易触发 429/403 限速；本流程强制全部数据与训练读写均在本地 SSD `/content/parper` 执行，仅在单个实验结束时原子同步产物至 Drive。
- **VS Code `Google.colab` 扩展用户注意**：
  - 安装扩展 `Google.colab` + `ms-toolsai.jupyter` 后，在右上角 `Select Kernel -> Colab -> New Colab Server` 选择 L4 + High-RAM；
  - 扩展模式下不要依赖 `drive.mount()` 弹窗（易挂起），请先通过命令面板执行 `Colab: Mount Google Drive to Server...`，Notebook 会自动检测到已挂载的 `/content/drive/MyDrive` 并跳过 `drive.mount()`；
  - 如需自动回传结果至 GitHub，可在浏览器端 Colab Secrets 添加 `GITHUB_TOKEN`（VS Code 模式下改用本地 `.env`），代码采用临时 `GIT_ASKPASS` 传参，Token 不进日志或 remote URL。
