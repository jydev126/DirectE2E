# 研究服务器

最后更新：2026-12-16

## 1. 连接与硬件红线

- **SSH**：`ssh -p 201 yjy@8.130.170.205`（优先使用本机 SSH key；本地 sudo 密码备份于 `memory/private/ppu-server-sudo-password`，权限 `0600`，绝不上传或打印）。
- **硬件**：Intel Xeon x86_64（64 核 cgroup 配额、750 GiB 内存）；8 张 PPU-ZW810E（98,304 MiB/卡）。
- **物理卡红线**：**仅允许使用物理 PPU 4、5、6、7**（PCI `16:00.0` / `17:00.0` / `1c:00.0` / `1d:00.0`，节点 `/dev/alixpu_ppu4..7`）。禁止对 0–3 做任何查看或干预。所有训练/推理必须经设备护栏核验实际打开节点与 UUID。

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
| `.venv/`、`work_dirs/ppu_runtime/` | 原厂 Torch `2.9.0+ali.10.ppu2.1.0.cu130` + 编译好的 MMCV 1.6.1 运行环境 |
| `work_dirs/navsim_runtime/` | NAVSIM v1.1 与 v2（`navsim-0a380a9`）devkit 环境 |
| `work_dirs/v5a_runtime/packages/` | `timm 1.0.27` 等独立依赖（V4-A / V5 共用） |
| `temp/v5a/ml-depth-pro-2-main/` | Depth Pro 2 源码（被 `build_ego3d_cache.py`、`build_v5b_cache.py`、`v5a_navtest.py` 硬编码引用） |
| `work_dirs/navsim/v2a/cache/` | NAVSIM 几何标签与缓存 |
| `work_dirs/navsim/road_sdf_v4_76m/` | V4/V4-A/V5 共用 76 m 道路 SDF 缓存（103,288 帧） |
| `work_dirs/navsim/metric_cache_navtrain/` | 模型无关官方 navtrain metric cache（只读引用 `work_dirs/e2e/navsim_depth_scorer/metric_cache_val/`） |
| `work_dirs/navsim/epdms_navtest/` | NAVSIM v2 单阶段 navtest metric cache |
| `work_dirs/e2e/navsim_v5b_shell/cache/` | 103,288 帧双教师特征缓存（543 GiB，V5-C 只读复用） |
| `work_dirs/e2e/navsim_depth_listwise_scorer/manifests_v3/` | NAVSIM val 清单（交互回放服务依赖） |
| `ckpts/` | 预训练权重（`nuImages R50`、`drivor`、`v4a`、`v5a`） |

## 4. 当前活跃任务与常驻服务

- **V4-A 正式训练**：`bash env/e2e/v4a_auto_pipeline.sh start-reviewed`（已启动，勿重复运行）。查看 `work_dirs/e2e/navsim_v4a/auto/{stage,pipeline.pid,train.log}` 与 `work_dirs/e2e/navsim_v4a_frozen/train/iterations.jsonl`。
- **交互回放服务**：`bash env/evaluation/start_evaluation.sh`（本机自动建 SSH 转发至 `127.0.0.1:18761`，服务器套接字 `work_dirs/val_replay/runtime/http.sock`，PID 在 `service.pid`，挂载 12 套模型与 `eval_results/val_replay/` 下 11 条记录）。
- **TensorBoard**：`bash env/e2e/tensorboard.sh`（固定 `127.0.0.1:6006`，软链汇总在 `work_dirs/tensorboard/runs/`，每 30 秒自动刷新）。
