# 研究服务器

- 仅允许物理 PPU 4、5、6、7。用户已再次纠正本轮设备分配；禁止用环境遮罩或逻辑编号替代实际映射核验。V2-A 必须经 `env/navsim/launch_v2a.sh` 启动：项目级预加载保护拒绝打开前四卡节点，进程启动核验实际节点仅为 4–7；只处理本项目进程，不干预其他任务。

最后更新：2026-12-12

- Listwise Stage 2静态11项、真实8-token动态与物理4–7四卡100步均通过；证据、TB、checkpoint位于
  `work_dirs/e2e/navsim_depth_listwise_scorer/stage2_gate/`。峰值allocated约3.21GiB/卡，reserved约4.78GiB/卡。
  完整val双基线与15项放行审计通过；Stage 3于2026-12-12 00:22:27–09:52:08 CST完成，pipeline_status=complete。
  正式训练/日志/TB在`work_dirs/e2e/navsim_depth_listwise_scorer/stage3_train/`，以`pipeline_status.json`判定实时状态。
  从seed0训练8epoch，已选epoch5 EMA并完成单次navtest、官方top-1复算和独立交付审计；所有正式进程已结束。
  最终结果在`eval_results/e2e/navsim_depth_listwise_scorer/navtest/`；原厂SDK/Torch未修改，冻结底座state SHA不变。

- Stage 1模型无关官方navtrain metric cache新路径为`/ada/yjy/DirectE2E/work_dirs/navsim/metric_cache_navtrain/`，
  绑定官方源码、split、地图与raw log SHA；旧1069帧`work_dirs/e2e/navsim_depth_scorer/metric_cache_val/`只读引用。
  depth候选/标签及运行日志独立位于`work_dirs/e2e/navsim_depth_listwise_scorer/`。
  共享根的`metadata/metric_cache.csv`供官方Loader读取全部103288条（含旧1069绝对路径引用），`token_index.json`提供模型无关split/log/path/SHA索引；迁移项目路径须重建索引。
  Stage 1于2026-12-11 17:42–21:43 CST完成（32 CPU worker metric构建、物理4–7四卡导出、24 worker官方评分），退出码0；启动来源见`full_run.json`，最终状态见`full.exit`与`completed.json`，不把启动记录中的running字段当作实时状态。

## 当前连接

- V2-A 受保护计算预检通过：逻辑 0/1/2/3 的 UUID 与物理 4/5/6/7 的 PCI
  `0000:16:00.0 / 0000:17:00.0 / 0000:1c:00.0 / 0000:1d:00.0` 逐一匹配，
  实际打开节点仅 `/dev/alixpu_ppu4..7`。证据 `work_dirs/navsim/v2a/physical_device_guard.json`。
  管理接口错误返回 0 卡，原生 CUDA 返回正确的 4 卡；项目进程内采用原生计数回退，
  未改动安装的 Torch/SDK。旧作业的物理归属不能由新预检倒推，门禁在保护下重跑。


- 2026-12-08 本次只读核查：Intel Xeon x86_64；系统呈现 66 个逻辑 CPU（0–65），当前 online 为 0–63，cgroup CPU 配额 64 核；内存总量与 cgroup 上限均为 750 GiB。系统枚举 8 个 PPU 节点 0–7；仅查询允许的物理卡 4–7，型号均为 PPU-ZW810E，显存各 98,304 MiB。
- 用户规定默认只可使用物理 PPU 4–7；未经明确说明，禁止对 0–3 做任何操作，不干预任何运行在前四卡的线程或任务。设备遮罩可能被启动脚本覆盖，启动前必须检查实际设备映射；禁止通过重启或清理处理前四卡任务。

- SSH：`ssh -p 201 yjy@8.130.170.205`（2026-12-08 已再次验证 SSH key 登录成功）。
- 2026-12-11：验证回放服务使用项目 `work_dirs/val_replay/runtime/http.sock`，本机现有 SSH 转发
  `http://127.0.0.1:18761/` 实测可用。`nuscenes_base.json` 的“训练版本”同时注册
  `nuscenes_base_train_v2`（无深度）与 `nuscenes_base_train_v3_depth_filter`（深度，默认），各自加载原训练配置；
  `nuscenes_gtrs_scorer.json` → `nuscenes_gtrs_scorer_train`，并保留三份旧 BEV-Planner 配置与历史任务。
  推理 worker 默认物理 6、7，每个单卡进程预加载节点保护并核验真实设备；四组功能验收实测各进程仅打开指定的物理 4/5/6/7。
  启动与离线导出命令原位维护于 [env/README.md](../env/README.md#验证集推理与交互回放)，服务 PID 记录在服务器同目录 `service.pid`。
- 2026-12-09：TensorBoard 监听服务器 `127.0.0.1:6006`，HTTP 200，加载 `v2a_det_seg`（`work_dirs/navsim/v2a/full_train/tb`）和 `directe2e`（`work_dirs/e2e/navsim_base_train/tb`）。本机访问可用 `ssh -F /dev/null -p 201 -L 6006:127.0.0.1:6006 yjy@8.130.170.205`。服务状态可能变化。

- 2026-12-08 用户运行完项目恢复脚本。实查 `/ada` 和 `/dataset` 均为 PolarFS，
  `/mnt/oss/userdata` 为 OSS；项目备份对恢复目录的 rsync 只读 size-only 比对差异 0，
  64 个链接全部匹配且无悬空；FB-MMP final EMA 与 NAVSIM step1000 SHA256 均匹配原记录。
  NAVSIM 数据未丢失：131/131 原包大小匹配，四地地图、日志、图像、许可证存在，
  索引 SQLite quick_check=ok、103288 样本；未重新哈希所有数据包或遍历所有图像。
- 已按用户要求在 `/home/yjy/.bashrc` 追加原个人 SDK 路径与库环境变量，语法及交互 shell 验证通过，
  原文件备份放项目 `temp/`。用户随后明确授权 sudo 复制 SDK；已复制到 `/ada/yjy/ppu-sdk`，
  改复制件属主而未改系统 SDK 或 Torch。原厂 Torch `2.9.0+ali.10.ppu2.1.0.cu130` 实测 import 成功、
  识别 8 张 PPU-ZW810E、最小反向梯度 `[0,2,4,6]`。新项目本地写入保护已编译；旧项目外
  兼容组件与 rsync 不存在，系统 `/usr/bin/rsync` 可用。固定旧版 OpenMMLab 源码已下载，
  项目内 `env/restore_ppu_runtime.sh` 已重建运行依赖与预检（exit 0，日志 `work_dirs/ppu_runtime/restore.log`）。
  MMCV 120/120 编译完成；MMCV PPU NMS、BEVPoolv2 前反向、模型构建、nuScenes 数据/map 均通过。
  nuScenes baseline final EMA 单帧轨迹与原同 token 逐坐标完全一致；FB-MMP final EMA 同帧选轨和
  32 提案也均零坐标差、两轴归因有限（`work_dirs/ppu_runtime/smoke_fb_mmp.json`）。
  NAVSIM train/val 各一真实样本、
  step1000 EMA 严格加载及单样本 `(1,8,3)` 有限预测通过。未执行正式训练或全量评测。
- 用户：`yjy`。
- 个人 PFS 工作区：`/ada/yjy`。
- 项目目录：`/ada/yjy/DirectE2E`；2026-12-04已按用户授权同步本地根目录源码
  布局及单一Git仓库（`main`，基线`61d4298bc5f8379241ffa4438b202906894b0da5`）。
  直接在根目录`source env/ppu-env.sh`并使用`env/train.py`/评测CLI；不再进入
  `bevplanner/`。数据、权重、原venv与SDK保持原位。
- 服务器源码同步与迁移证据见[STATUS](STATUS.md)；历史研究Git保留在
  `.git/legacy/bevplanner.git`。本地私密目录不上传。
- 数据 PFS：`/dataset`；当前已核对 `/dataset/nuscenes` 有 samples、sweeps、
  v1.0-trainval、maps、can_bus。优先 keyframe 根仍存在；DirectE2E 使用
  完整根下的对应子目录链接（未审计所有 sweep 文件）。
- 数据个人目录：2026-12-04 确认 `/dataset/yjy` 属用户 yjy，
  与 `/dataset/nuscenes` 同属 PolarFS；NAVSIM 原始数据目标为
  `/dataset/yjy/navsim`，原包在 `_archives`；项目日志、manifest、
  解包标记及派生文件仍在 DirectE2E。NAVSIM v1.1 运行时位于项目下的
  `work_dirs/navsim_runtime`，使用 `source env/navsim-env.sh`。数据审计见 STATUS。
- 2026-12-04 一次性容量核查（未查看下载进度）：`/dataset`、`/ada`
  同属 1.0P PolarFS，`df -h` 可用 1021T，使用率 1%；`df -i`
  可用 inode 10,485,760（使用率 30%）。根文件系统可用仅 465G，
  数据不得写到根盘。系统无 `quota` 命令，未单独验证个人配额。
- OSS 挂载：`/mnt/oss`；实际共享数据包在 `/mnt/oss/dataset/dataset/`
  （nuScenes 原始包为 `nuScenes/`）。2026-12-04 按 NAVSIM/OpenScene/
  nuPlan/navtrain/navtest 等标准命名查共享数据目录深度 5 无匹配，
  未找到待解压数据。未进入其他用户目录，不默认访问其他服务器目录。
- OSS 用户备份根为 `/mnt/oss/userdata/yjy/backup`（fuse.ossfs2）；
  `/mnt/oss` 本身是根盘。用户实测共享 `/mnt/oss/dataset/dataset` 写入报只读，
  NAVSIM 最终改存个人备份根下 `navsim/`。用户已停止未完成的解包数据传输，
  授权删除该OSS副本的maps/navsim_logs/sensor_blobs/许可证，改传约632GiB原始压缩包
  到 `navsim/_archives/`，排除 `*.part`。用户提供成功输出：sent678.25G、total678.08G、
  平均212.78M bytes/sec，并显示“压缩包备份完成”；尚未独立重算OSS全部包哈希或核查旧副本清理。
- 项目备份 `DirectE2E/` 已核查34,360个普通文件存在且大小一致；
  两旧基线与FB-MMP的final raw/EMA、NAVSIM step1000共7份权重SHA256全部一致。
  64个软链接保存在 `DirectE2E.symlinks.tar`，逐项匹配源链接且临时解包实测通过。
  后生成的 `temp/backup-symlinks.tar` 不在项目副本内，但其内容已单独存档。
  原权限清单 `DirectE2E.modes.json`（51,093条）与 `restore-DirectE2E.sh`
  已补存OSS并核对SHA256；脚本语法及拒绝覆盖现存项目的保护通过，未做全项目恢复。
- OSS 不支持原先的目录设时操作，备份使用 `-r --no-times`；`--size-only`
  仅按大小跳过，不能识别同大小内容变化。普通rsync不保存链接或socket，链接另存tar，
  不全局加 `-L`。NAVSIM最终备份为 `_archives` 压缩包，恢复后按原脚本映射解包；
  使用独立恢复manifest目录，避免沿用旧解包标记跳过恢复。
- 非交互PATH无rsync，现有 `/ada/yjy/bin/rsync`（3.2.7）依赖 `/ada/yjy/local`。
  项目外SDK、厂商Python/Torch、OpenMMLab依赖及共享nuScenes不在项目备份内；
  `/ada`、`/dataset` 为PolarFS，重启后先核查原数据是否仍在，不直接覆盖。
  用户要求的恢复说明位于本地 `temp/OSS_BACKUP_RESTORE.md`，不纳入Git。
- 本地密码记录：`memory/private/ppu-server-sudo-password`（从
  `../UniAD/work_dirs/.ppu-server-sudo-password` 原样复制；仅记录为 sudo
  密码，不推断为 SSH 登录密码，未测试 sudo，文件权限 0600）。
- SSH 认证优先使用本机现有 key；不复制私钥、不把密码打印进日志/聊天，
  不将 `memory/private/` 同步到服务器或提交 Git。
