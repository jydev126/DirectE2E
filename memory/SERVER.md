# 研究服务器

最后更新：2026-12-18

## 1. 连接与硬件红线

- **PPU 服务器（`ssh ppu`）**：
  - SSH 别名 `ssh ppu`（原 `ssh -p 201 yjy@8.130.170.205`，优先使用本机 SSH key；本地 sudo 密码备份于 `memory/private/ppu-server-sudo-password`，权限 `0600`，绝不上传或打印）。
  - 硬件：Intel Xeon x86_64（64 核 cgroup 配额、750 GiB 内存）；8 张 PPU-ZW810E（98,304 MiB/卡）。
  - **物理卡红线**：**仅允许使用物理 PPU 4、5、6、7**（PCI `16:00.0` / `17:00.0` / `1c:00.0` / `1d:00.0`，节点 `/dev/alixpu_ppu4..7`）。禁止对 0–3 做任何查看或干预。所有训练/推理必须经设备护栏核验实际打开节点与 UUID。
- **RTX 5090 服务器（`ssh 5090`）**：
  - SSH 别名 `ssh 5090`（K8s Pod `5090-ada-3-*`，Ubuntu 24.04.4，172 核 Xeon、1.0 TiB 内存、根盘 1.9T；8 张 NVIDIA GeForce RTX 5090 32,607 MiB/卡，驱动 `570.153.02`，可直连外网）。
  - **环境红线**：禁止使用 `5090` 自带的 `/opt/ac2/bin/python`（其 CUDA 13.0 Torch 在 570 消费级驱动上触发 `Error 804: forward compatibility` 不可用），也禁止混用 `ppu` 的 `.venv/`、`env/ppu-env.sh` 或 `work_dirs/ppu_runtime/`。统一 `source env/cuda5090-env.sh` 使用 `.venv-5090/`（官方 PyTorch `cu128`）与独立缓存 `/ada/yjy/.cache-5090`。
  - **5090 依赖**：Python 3.12.3、Torch 2.11.0+cu128、torchvision 0.26.0+cu128、torchaudio 2.11.0+cu128、NCCL 2.28.9。通过阿里云 PyPI 镜像用 uv 补齐原安装清单、pyquaternion 及 `onnx==1.17.0`（兼容 NumPy 1.x，含 timm 1.0.27、hydra-core 1.3.2、shapely 2.0.7）。原有 33 个包版本不变，`uv pip check`（79 个包兼容）、直接依赖导入和 DINOv3 ViT-S 随机初始化 CPU 前向通过。脚本设置 `VIRTUAL_ENV`，避免 uv pip 默认选中共享 PPU 环境。
  - **驱动与通信**：容器 580.95.05 的 `libcuda.so.1` 导致 Error 804。只修正 libcuda 时，单卡首次 NCCL all_reduce 仍在加载 580 的 `libnvidia-ptxjitcompiler.so.1` 后 SIGSEGV（退出码 139）。仅将 PTX JIT 换为 570.153.02 即通过。入口脚本按内核驱动版本在 `/ada/yjy/.cache-5090/cuda-driver-host/<版本>/` 对齐 libcuda、PTX JIT 及 NVVM，无需修改系统或禁用 P2P。
  - **实测范围**：默认 NCCL 配置下，1、2、8 卡分别对 1、1,024、4,194,304 个 FP32 元素各归约 3 次，各 rank 逐元素校验通过。环境验证不代表完整训练或评测。见 [环境入口](../env/README.md#rtx-5090-环境) 和服务器 `work_dirs/cuda5090/`（`check.log`、`orig.log`、`ptx.log`、`nccl-{1,2,8}.log`）。
  - **V4 八卡验证**：服务器 `work_dirs/cuda5090/v4/recheck.sh` 复核，原结果在 `eight/`。第 8 轮 EMA 对照 256 帧，覆盖 val 全部 214 个日志，PPU / 5090 PDMS 为 0.886004 / 0.885954，254 帧同选轨。8×4 的 3 步真实 DDP、AdamW、EMA 通过。V4 专用依赖与只读索引副本仅在该目录，见 [环境说明](../env/README.md#5090-八卡-v4-复核)。原 V4 正式启动器锁定 PPU 四卡。V4-B 使用独立 5090 启动器。
  - **V4-B** 已完成训练和评测。服务器 `work_dirs/e2e/navsim_v4b_road_margin/train/` 保留 `best.pth`（指向 `epoch_7.pth`）与 `epoch_8.pth`。5090 主机导出并执行 v1 评分，另一台主机仅用 CPU 评测 v2。双阶段入口 `env/e2e/v4b_hard.sh` 在 5090 上执行 `export`，在 ppu 上执行 `score`。日志与退出码在 `work_dirs/e2e/navsim_v4b_road_margin/navhard/`。navtest 两端完成凭据见 `work_dirs/e2e/navsim_v4b_road_margin/acceptance/`，冻结预测与双档评分见 `eval_results/e2e/navsim_v4b_road_margin/navtest/`。
- **双机共享目录权限（方案 C）**：
  - 两台机器挂载同一 PolarFS `/ada` 与 `/dataset`，共用 `/ada/yjy/DirectE2E`。因 `ppu` 上 `yjy` 为 `uid=1002`、`5090` 上 `yjy` 为 `uid=1004`，两边已建统一共享组 **`yjy_shared`（GID `2000`）** 并加入 `yjy`。
  - 仓库已配 `git config core.sharedRepository group`，`5090` 已配 `git config --global --add safe.directory /ada/yjy/DirectE2E` 及 `~/.bashrc` 默认 `umask 002`、`PYTHONDONTWRITEBYTECODE=1`、独立缓存 `/ada/yjy/.cache-5090`。
  - 若 `5090` Pod 重建导致 `/etc/group` 重置，只需补跑 `sudo groupadd -g 2000 yjy_shared && sudo usermod -aG yjy_shared yjy` 即可恢复。

## 2. 路径与存储

- **项目目录**：`/ada/yjy/DirectE2E`（PolarFS，`/ada` 与 `/dataset` 同属 1.0P 盘；根盘仅 465G，禁止写大文件到根盘）。
- **原厂 SDK 缓存**：`/ada/yjy/ppu-sdk`（`~/.bashrc` 已配置环境变量，原 `.bashrc` 备份在 `temp/bashrc.before-ppu-restore.20261208_152142`）。
- **共享与个人数据**：
  - nuScenes（只读）：`/dataset/nuscenes`（软链至 `data/nuscenes`）。
  - NAVSIM 原始数据：`/dataset/yjy/navsim`（原包在 `_archives`）。
  - OSS 个人备份根：`/mnt/oss/userdata/yjy/backup`（恢复说明见本地 `temp/deliverables/OSS_BACKUP_RESTORE.md`）。

## 3. 核心只读缓存与运行时（勿误删）

| 路径 | 用途 |
| --- | --- |
| `.venv/`、`work_dirs/ppu_runtime/` | PPU 原厂 Torch `2.9.0+ali.10.ppu2.1.0.cu130` + 编译好的 MMCV 1.6.1 运行环境（仅 `ssh ppu`） |
| `.venv-5090/`、`/ada/yjy/.cache-5090/` | RTX 5090 独立 `uv` 环境（PyTorch `cu128`）与独立缓存（仅 `ssh 5090`，入口 `source env/cuda5090-env.sh`） |
| `work_dirs/navsim_runtime/` | NAVSIM v1.1 与 v2（`navsim-0a380a9`）devkit 环境 |
| `work_dirs/v5a_runtime/packages/` | `timm 1.0.27` 等独立依赖（V4-A / V5 共用） |
| `temp/v5a/ml-depth-pro-2-main/` | Depth Pro 2 源码（被 `build_ego3d_cache.py`、`build_v5b_cache.py`、`v5a_navtest.py` 硬编码引用） |
| `work_dirs/navsim/v2a/cache/` | NAVSIM 几何标签与缓存 |
| `work_dirs/navsim/road_sdf_v4_76m/` | V4/V4-A/V5 共用 76 m 道路 SDF 缓存（103,288 帧） |
| `work_dirs/navsim/metric_cache_navtrain/` | 模型无关官方 navtrain metric cache（只读引用 `work_dirs/e2e/navsim_depth_scorer/metric_cache_val/`） |
| `work_dirs/navsim/epdms_navtest/` | NAVSIM v2 单阶段 navtest metric cache |
| `eval_results/e2e/navsim_navhard_two_stage/` | V4 等模型的 v2.2 双阶段只读基准，含 `preflight/`、`assets/`、`metric_cache/`、`protocol.py`、`score.py` 与 `runtime.sh`。V4-B 另写 `eval_results/e2e/navsim_v4b_road_margin/navhard/` |
| `eval_results/e2e/navsim_v4b_plateau/` | Ep7 纯 CPU 重排独立结果。只读复用 `navsim_v4b_road_margin/` 的验证候选、测试分片与 navhard 聚合前仿真块。保留 `lock.json`、`navhard/audit.npz`、`navhard/replays/` 及配对结果。日志在 `work_dirs/e2e/navsim_v4b_plateau/` |
| `work_dirs/e2e/navsim_v5b_shell/cache/` | 103,288 帧双教师特征缓存（543 GiB，V5-C 只读复用） |
| `work_dirs/e2e/navsim_depth_listwise_scorer/manifests_v3/` | NAVSIM val 清单（交互回放服务依赖） |
| `ckpts/` | 预训练权重（`nuImages R50`、`drivor`、`v4a`、`v5a`） |

## 4. 当前活跃任务与常驻服务

- **V5-D** 仅在 `ssh ppu` 上运行，物理 PPU 4–7。项目根目录下 `work_dirs/e2e/navsim_v5d_surf_field/` 保存 `units.json`、`stage1.{pid,exit}`、`gate_cache.log`、`coverage.json` 和 `gate/summary.json`。门禁入口 `bash env/e2e/v5d_run.sh stage1`，全量入口 `bash env/e2e/v5d/stage2.sh`。后者用 `chain.{pid,exit}` 标记完整流水线，`stage2.{pid,exit}` 标记全量缓存与训练，`train/iterations.jsonl`、`train/curve.json`、`train/best.ckpt` 记录正式步、逐轮验证和最优 EMA。先查当前状态，勿重复启动。

- **V4-L 与 V4L-Navcart**　5090 上 V4-L 父进程 2750477、torchrun 2756040。已部署[控制入口](../env/e2e/navcart/control.sh)。初始 PID 为 5090 监控 2900155、调度 2903095、ppu 纯 CPU 工作进程 1559276、个人电脑拉取 928708。重启后以状态文件与进程身份为准。共享目录 `work_dirs/e2e/navsim_v4l_navcart/auto/` 与评测输出目录由 yjy_shared 组协作。原 V4-L 接受脚本仅对上述父进程且存在 handoff.json 时让出评测。旧 CPU 等待器随原 run.exit 退出，缺少旧 ready 导致的 acceptance/cpu.exit=1 需与新调度状态区分。不要再启动旧评测或改动已绑定源码。

- **V4-A** 已停训。BN 修复版训练记录和 Ep9 EMA 位于 `work_dirs/e2e/navsim_v4a_bnfix_frozen/train/`，评测日志在同级 `ep9_eval/`，结果在 `eval_results/e2e/navsim_v4a_bnfix_frozen/`。
- **交互回放服务**　本机执行 `bash env/evaluation/start_evaluation.sh` 将 `127.0.0.1:18761` 转发至 `work_dirs/val_replay/runtime/http.sock`，同目录 `service.pid`、`service.log`。[/research](http://127.0.0.1:18761/research) 与 `bash env/evaluation/research.sh list` 读取独立 CPU 索引。每轮自动注册结束后等 60 秒，策略和日志在 `work_dirs/val_replay/research/{auto.json,registration.log}`，快速 val 默认关闭。新模型清单位于 `eval_results/replay_exports/{split}/`。导入和复核见[使用说明](../env/README.md#正式评测结果与场景分析)。根路径保留 12 个训练目录、11 套配置及 11 条验证记录。
- **TensorBoard**：`bash env/e2e/tensorboard.sh`（固定 `127.0.0.1:6006`，软链汇总在 `work_dirs/tensorboard/runs/`，每 30 秒自动刷新）。
