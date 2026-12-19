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
  - **V4 八卡验证**：服务器 `work_dirs/cuda5090/v4/recheck.sh` 复核，原结果在 `eight/`。第 8 轮 EMA 对照 256 帧，覆盖 val 全部 214 个日志，PPU / 5090 PDMS 为 0.886004 / 0.885954，254 帧同选轨。8×4 的 3 步真实 DDP、AdamW、EMA 通过。V4 专用依赖与只读索引副本仅在该目录，见 [环境说明](../env/README.md#5090-八卡-v4-复核)。V4 系列新训练使用 5090 四卡分组。V4-B 使用独立 5090 启动器。
  - **V4-B** 已完成训练和评测。服务器 `work_dirs/e2e/navsim_v4b_road_margin/train/` 保留 `best.pth`（指向 `epoch_7.pth`）与 `epoch_8.pth`。5090 主机导出并执行 v1 评分，另一台主机仅用 CPU 评测 v2。双阶段入口 `env/e2e/v4b_hard.sh` 在 5090 上执行 `export`，在 ppu 上执行 `score`。日志与退出码在 `work_dirs/e2e/navsim_v4b_road_margin/navhard/`。navtest 两端完成凭据见 `work_dirs/e2e/navsim_v4b_road_margin/acceptance/`，冻结预测与双档评分见 `eval_results/e2e/navsim_v4b_road_margin/navtest/`。
- **双机共享目录权限（方案 C）**：
  - 两台机器挂载同一 PolarFS `/ada` 与 `/dataset`，共用 `/ada/yjy/DirectE2E`。因 `ppu` 上 `yjy` 为 `uid=1002`、`5090` 上 `yjy` 为 `uid=1004`，两边已建统一共享组 **`yjy_shared`（GID `2000`）** 并加入 `yjy`。
  - **共享文件**。两端 `yjy` 都已生效 GID `2000`。共享目录使用 setgid，普通会话实测子目录和文件均继承该组。PolarFS 显式设置继承位时用 `sg yjy_shared`，否则即使命令成功也可能丢失该位。核查和按属主修复见[双机共享权限](../env/README.md#双机共享权限)，跳过外部链接、私密路径和平台独立环境（含 `packages`、`v2packages`）。5090 端全量只读复查 701,585 个文件和 140,872 个目录，待修项为 0。两端 [6 项回归](../env/tests/test_shared_permissions.py)均通过。
  - **NAVSIM 训练索引**。`work_dirs/navsim/navtrain.sqlite` 为 `1002:2000 0660`，父目录 `2775`。两端均已用 `O_RDWR` 和 SQLite `mode=rw` 打开原库，查询 train 85,109、val 18,179，未写原库。SHA-256 与既有只读副本 `work_dirs/cuda5090/v4/navtrain.sqlite`（`0440`）相同。新建索引用 [env.navsim.build_index](../env/navsim/build_index.py)，在私有目录复用训练锁定的 `data.py`，以 `yjy_shared 0660` 发布。两端已用单日志各建 6 条样本的临时库，交叉写入、读回和完整性检查通过。
  - 仓库已配 `git config core.sharedRepository group`，`5090` 已配 `git config --global --add safe.directory /ada/yjy/DirectE2E` 及 `~/.bashrc` 默认 `umask 002`、`PYTHONDONTWRITEBYTECODE=1`、独立缓存 `/ada/yjy/.cache-5090`。
  - 若 `5090` Pod 重建导致 `/etc/group` 重置，只需补跑 `sudo groupadd -g 2000 yjy_shared && sudo usermod -aG yjy_shared yjy` 即可恢复。

## 2. 路径与存储

- **项目目录**：`/ada/yjy/DirectE2E`（PolarFS，`/ada` 与 `/dataset` 同属 1.0P 盘；根盘仅 465G，禁止写大文件到根盘）。
- **仿真数据分层**。5090 的原始归档仅放 `/mnt/oss/userdata/yjy/DirectE2E/{simscale,alpasim}/`（ossfs2）。热数据在项目 `data/simscale/{manifests,shards,cache}/`、`data/alpasim/{manifests,nuplan_test,navtest,data/trafficsim-models,catk}/`。下载回读 SHA-256 后发布，未完成的 `.part` 不算可用。按训练包重打 ZIP64，评测按场景选择解包。禁止根盘、只读 NAVSIM、备份树或原版 SDF 写入。挂载显示可用 1012T 和 10,485,760 个 inode，不能当作个人配额。
- Recovery-0 元数据 `simscale_recovery_v1.0-0_meta_datas.tar.gz` 为 2,550,009,486 字节，SHA-256 `0d851618dbf9b647a1d637a1bea956210b703eef497b60b2c21d4bb8b70d192d`。历史传感器共 44,866 条、45 包 422,401,644,566 字节。首批仅 0–2 包 28,333,627,936 字节。包 2 的 OSS 写入中断后已重取尾段并完整回读（`work_dirs/simscale_check/repair2.log`）。热分片 SHA-256 及来源日志见 `work_dirs/simscale_check/audit-0-1-2.json`（SHA-256 `ee8b9020dbb762b2618735e5a3bc37e8a3088d51868138d5a9b189a6beb7ad1a`），原包哈希见 `data/simscale/manifests/packages.json`。试片 ZIP SHA-256 `3c302cb287336ed155e9e88e966c885059ae62b4aabeb323a2f03694d10e7bd2`。
- **AlpaSim**。工作区 `work_dirs/alpasim_runtime/` 内部 `src` 固定 NVlabs/alpasim 的 `e2e_challenge` 提交 `c11c5f4b6255e8c5686ee70ae9fb2efdfe8c8280`，`services` 来自主线 `8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d`。独立 `venv` 用 Python 3.12.3、Torch 2.8.0+cu128、torchvision 0.23.0。独立 `cuda/` 的 nvcc 12.8.93 通过 sm_120 编译，证据 `toolkit.log`。只读驱动 570.153.02 的 shim。独立环境中 gsplat 1.5.3、trajdata 1.4.3、MTGS 0.1.0、runtime 1.116.0、gRPC proto 0.54.0，服务进程使用主线 proto 0.57.0、controller 1.51.0、TrafficSim 0.2.0。见 `work_dirs/alpasim_runtime/{requirements.txt,preflight2.log,compile.log}`。缓存、HOME、Rust 和临时文件均在该工作区。`5090.before` 与 `5090.after` 的 uv pip freeze SHA-256 均为 `07c4324e6dc89ec88c9e9cb8d7ef6b69583e8e71d1f78750010c91ca80602c3b`。原 WorldEngine `bd2b67e81b650bc369df2717fc299ac7f66226ae` 环境搁置。
- NuPlan 包索引 `data/alpasim/manifests/archives.json` SHA-256 `76d028ae756389ab6d120d5515fec42564c6742d9f90d6af7f55a55d8f6a115c`。配置、轨迹与 15 个 MTGS 归档共 491,452,372,208 字节。HF 直连未通，同名 ModelScope 路径返回 404，hf-mirror 支持 HTTP 206。配置包 SHA-256 `9c93aa6a2c6bf5576f197248a47ac33c1eb2c4b4df5c6a0fa73b4a5b802192e8`，轨迹包 `3a87fffa0d8be9e900dc52cbc6a82bf0efcc85e38aebee284e39479732887a17`。`MTGS_asset/navtest/assets/part001.tar.gz` 为 34,048,870,163 字节，SHA-256 `047e5b5305cb7b146b837c94f3bcb163173bf576ba6e9f325888e563ff8d61a5`。只解出 6 场 30 个 MTGS 文件 2,705,067,712 字节。热清单 `data/alpasim/manifests/pilot.json` SHA-256 `0ec9d9e451ea49e69813dcc51bee44122d8185c157dd78b3ceb74ab83786570b`，见 `part001.log`、`mtgs6.log`。主线 CAT-K `catk_v120/latest.ckpt` 为 `7c5a89bc6e876c025a82572b72f87ca97dd75fe5f57245dbf2b63fc3b3c4455e`。其余 Git LFS 哈希与回读见 `catk-assets.log`。
- 真实 MTGS 复测 `work_dirs/alpasim_check/dummy02/` 仅用空闲物理卡 7，运行前 1 MiB、0%、无计算进程，退出后 1 MiB。见 `work_dirs/alpasim_runtime/dummy02.log`。SQP 明细在 `backend/sqp.jsonl`，场景 `24567f5ad57455c4` 的运行 ID 为 `1a698b8e-faed-11f1-b60b-00163e0824a4`。ASL SHA-256 为 `36407e62403821deeed01abc8f982002f40f288f216d9db1752175836c3b2f8b`，metrics.parquet 为 `9132ef1cdb8c6e2a19dba32ac2b38b781ce1a6c5da6f583273dc34e61e3cb80b`。独立检查文件在 `work_dirs/alpasim_runtime/`，其中 `dummy02-delivery.json` 与 `dummy02-exposure.json` 通过，`dummy02-handover.jsonl` 返回 1，SHA-256 `1e3dcedd37c5f04f71932cb84f23ed4a0babaf0d1c84f79ebf0e6c400c85da0d`。
- **AlpaSim 30 场固定回归集与批测产物**：清单 `data/alpasim/manifests/reg30.json`（30 场，150 个已校验 MTGS 文件 + 30 个 CAT-K `.pt` 缓存）。8×5090 并行闭环基线结果在 `eval_results/alpasim/{v4_ep8_reg30,v4l_ep9_reg30}/{aggregate.json,per_scene.csv}`，SimScale 8×5090 100 步 DDP 门禁证据在 `work_dirs/simscale_check/v4_ddp_gate100/{summary.json,steps.jsonl}`。
- **V4 Ep8 EMA 单场实测**。5090 `work_dirs/alpasim_runtime/` 下 `trace{1,2}.log`、`cpu-trace{1,2}/backend/`、`trace-{handover.jsonl,delivery.json}` 为两场 CPU 复核。真实闭环只用空闲物理卡 7，开始和退出均 1 MiB、0%、无计算进程。见 `v4ema01-preflight.log`、`v4ema01.log`、`v4ema01-postflight.log`。模型严格加载第 8 轮 EMA 21,280 次更新，SHA-256 `bf3a9bdd51140004358631190a221444f2e175cb467eeb8a3398ab182aec5ba3`。主环境 freeze 与 `5090.before` 一致。运行及 `v4ema01-{exposure.json,delivery.json,handover.jsonl}` 对应退出码均 0。候选轨迹计数和 JPEG 核对见 `v4ema01-asl-audit.json`。
- 真实产物在 `work_dirs/alpasim_check/v4ema01/`。服务和逐车轨迹在 `backend/{services.log,handover.jsonl,tracks.jsonl,sqp.jsonl}`，局部规划在 `driver/`。场景目录 `rollouts/2021.05.25.14.16.10_veh-35_00083_00485-24567f5ad57455c4/f1a7c894-faef-11f1-b60b-00163e0824a4/` 中 `rollout.asl` SHA-256 为 `eb0ac1907fd986942c00bde6bdd195347b9634e337692f5182101e5464daafbf`，`metrics.parquet` 为 `1b30001739c84e02a6b2120807d31fe3b7ea657f35990a2db8d4292efecf44c6`，时间戳为 Int128，已用 Polars 读回并导出 `metrics.csv`。同目录有 `metrics-audit.json`、`summary.json`、`observations.json`、`tracking.jsonl`、`frames.json`、`mtgs-*.jpg` 和 `camera/`。项目根目录执行 `sha256sum -c work_dirs/alpasim_runtime/v4ema01.sha256` 可复核 92 个文件。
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
| `work_dirs/navsim/v4.1/gt/` | 5090 已发布独立 GT，约 84 GiB。入口 [V4.1](../env/README.md#navsim-v41-独立-gt)。同级 `check_full.json`、`src.sha256` 和 `build_source/` 保留核验及首次生成源码 |
| `work_dirs/navsim/v2a/cache/` | 历史 NAVSIM V2-A 几何标签与缓存，旧模型使用，勿覆盖 |
| `work_dirs/navsim/road_sdf_v4_76m/` | 仅用于迁移和复算原始实验的历史道路图 |
| `work_dirs/navsim/metric_cache_navtrain/` | 模型无关官方 navtrain metric cache（只读引用 `work_dirs/e2e/navsim_depth_scorer/metric_cache_val/`） |
| `work_dirs/navsim/epdms_navtest/` | NAVSIM v2 单阶段 navtest metric cache |
| `eval_results/e2e/navsim_navhard_two_stage/` | V4 等模型的 v2.2 双阶段只读基准，含 `preflight/`、`assets/`、`metric_cache/`、`protocol.py`、`score.py` 与 `runtime.sh`。V4-B 另写 `eval_results/e2e/navsim_v4b_road_margin/navhard/` |
| `eval_results/e2e/navsim_v4b_plateau/` | Ep7 纯 CPU 重排独立结果。只读复用 `navsim_v4b_road_margin/` 的验证候选、测试分片与 navhard 聚合前仿真块。保留 `lock.json`、`navhard/audit.npz`、`navhard/replays/` 及配对结果。日志在 `work_dirs/e2e/navsim_v4b_plateau/` |
| `work_dirs/e2e/navsim_v5b_shell/cache/` | 103,288 帧双教师特征缓存（543 GiB，V5-C 只读复用） |
| `work_dirs/e2e/navsim_depth_listwise_scorer/manifests_v3/` | NAVSIM val 清单（交互回放服务依赖） |
| `ckpts/` | 预训练权重（`nuImages R50`、`drivor`、`v4a`、`v5a`） |

## 4. 当前活跃任务与常驻服务

- **5090 V4.1 / V5.1**　[双组队列](../env/README.md#navsim-v41-独立-gt)首批 V4.1-L、V5.1-C。调度进程 3460601 和 3460602，状态在 `work_dirs/e2e/navsim_v4.1_kinematic/queue/`。按 UUID 分组 0–3、4–7，首批正式 rendezvous 端口 37003、38727，后续由 torchrun 独立分配。逐步日志在各自 `train/iterations.jsonl`。队列仍占用这两组时不要重复启动或分配其它 GPU 任务。

- **V4 P1**　PPU 4–7 已按用户指令停训，固定 Ep8 EMA。见 `work_dirs/e2e/navsim_v4p1/` 下 `train/early_stop.json`、`train/epoch_8.pth` 和 `ep8_source/` 旧配置与源码副本。原始 `train.exit=1` 对应 SIGTERM，`watch/error.json` 为监控发现训练进程退出，勿自动续跑。`watch/best.json` 保留 Ep10 实测最高分。验证候选见 `eval_results/e2e/navsim_v4p1/epoch_8/`。

- **V5-D** 仅在 `ssh ppu` 上运行，物理 PPU 4–7。项目根目录下 `work_dirs/e2e/navsim_v5d_surf_field/` 保存 `units.json`、`stage1.{pid,exit}`、`gate_cache.log`、`coverage.json` 和 `gate/summary.json`。门禁入口 `bash env/e2e/v5d_run.sh stage1`，全量入口 `bash env/e2e/v5d/stage2.sh`。后者用 `chain.{pid,exit}` 标记完整流水线，`stage2.{pid,exit}` 标记全量缓存与训练，`train/iterations.jsonl`、`train/curve.json`、`train/best.ckpt` 记录正式步、逐轮验证和最优 EMA。先查当前状态，勿重复启动。
  - 本次 Ep9 已由 [finish.py](../env/e2e/v5d/finish.py) 显式验收，`train.exit`、`stage2.exit`、`chain.exit` 的 1 是原始 SIGTERM 记录。训练时的全候选评分源码在项目内 `temp/v5d_ep9_release` 隔离复核，避免改动 NAVCart 正在使用的版本。评测锁位于 `eval_results/e2e/navsim_v5d_surf_field/best.json`。不要按训练异常自动续跑。
  - 独立入口 `bash env/e2e/v5d/stage2.sh replay` 只消费已锁定的最佳 EMA。查 `replay.{pid,log,exit}` 及 `acceptance/{validation,test_split,hard_split}.{log,exit}`。检查回放库用 `bash env/evaluation/research.sh verify --run v5d-ep9 --split val`，另两项用 `--run v5d --split navtest` 或 `--run v5d --split navhard`。

- **V4-L 与 V4L-Navcart**　5090 两版均已完训并完成 Ep9 EMA 正式评分。调度日志与交付摘要见 `work_dirs/e2e/navsim_v4l_navcart/auto/{state.json,summary.json,report.md}`。Navcart 的额外标签任务曾因文件权限失败。正式分数分别查 `eval_results/e2e/{navsim_v4l,navsim_v4l_navcart}/` 下的 `navtest/verified.json` 和 `navhard/full/passed.json`。

- **V4-A** 已停训。BN 修复版训练记录和 Ep9 EMA 位于 `work_dirs/e2e/navsim_v4a_bnfix_frozen/train/`，评测日志在同级 `ep9_eval/`，结果在 `eval_results/e2e/navsim_v4a_bnfix_frozen/`。
- **交互回放服务**　本机执行 `bash env/evaluation/start_evaluation.sh` 将 `127.0.0.1:18761` 转发至 `work_dirs/val_replay/runtime/http.sock`，同目录 `service.pid`、`service.log`。[/research](http://127.0.0.1:18761/research) 与 `bash env/evaluation/research.sh list` 读取独立 CPU 索引。每轮自动注册结束后等 60 秒，策略和日志在 `work_dirs/val_replay/research/{auto.json,registration.log}`，快速 val 默认关闭。新模型清单位于 `eval_results/replay_exports/{split}/`。导入和复核见[使用说明](../env/README.md#正式评测结果与场景分析)。根路径保留 12 个训练目录、11 套配置及 11 条验证记录。规划回放按需启动独立 CPU 子进程（v1/v2 各自串行，devkit 会导入 Torch，不加载模型），HTTP 主进程和查询无需 Torch。核验后缓存至 `work_dirs/val_replay/research/traffic/<代码摘要>/<快照>/<token>.json.gz`。八路预览按日志 token 缓存，地图按 80 m 网格取 125 m 半径区域再按帧投影。碰撞帧背景配准明细在 `work_dirs/val_replay/research/drift/`。NAVSIM 旧在线验证链接转入 /research，未匹配正式数据的记录按 job 和 scene 独立保存 val 索引，回放复算不回写正式分数。
- **TensorBoard**：`bash env/e2e/tensorboard.sh`（固定 `127.0.0.1:6006`，软链汇总在 `work_dirs/tensorboard/runs/`，每 30 秒自动刷新）。

- **V5.1-D Temporal**　随上述队列推进，复用旧 `navsim_v5d_temporal` 的已核验教师窗口与额外依赖。增量特征保存在 `work_dirs/e2e/navsim_v5.1d_temporal/cache/`。原中断记录只用于溯源。
