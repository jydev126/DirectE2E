# 研究服务器

- 仅允许物理 PPU 4、5、6、7。用户已再次纠正本轮设备分配；禁止用环境遮罩或逻辑编号替代实际映射核验。V2-A 必须经 `env/navsim/launch_v2a.sh` 启动：项目级预加载保护拒绝打开前四卡节点，进程启动核验实际节点仅为 4–7；只处理本项目进程，不干预其他任务。

最后更新：2026-12-15

- NAVSIM V5-C 隔离目录 `work_dirs/e2e/navsim_v5c_latent/`，验收输出
  `eval_results/e2e/navsim_v5c_latent/`。入口 `bash env/e2e/v5c_run.sh units`、
  `bash env/e2e/v5c_run.sh gate`。后者先比较验证批量，再从 V5-B 全量只读目录取 3,200 帧。
  `units.exit` 与 `val_probe.exit` 为 0。100 步后 veh 趋势未通过，训练进程返回 2，
  torchrun 的 `gate.exit` 为 1。用户已批准唯一例外。本地提交后使用
  `bash env/e2e/v5c_run.sh seal --allow-gate-waiver veh_stable` 生成 `waiver.json`，
  按部署哈希同步至服务器。后台 `nohup setsid bash env/e2e/v5c_run.sh full` 持有
  V5-C 独占锁及 V5-B 只读共享锁，防止旧任务重启，成功训练后串行执行 `v5c_accept.sh`。
  看 `pipeline.{pid,log,exit}`、`stage`、`devices.log`、`train.log`、`train/tb/`、
  `accept.{stage,log,exit}`。不重复启动，不覆盖门禁或重建缓存。

- NAVSIM V5-B 在服务器 `work_dirs/e2e/navsim_v5b_shell/`。入口 `env/e2e/v5b_run.sh` 的
  `units.exit`、`gate_cache.exit`、`gate.exit`、`benchmark.exit` 均为 0。不要重复启动。
  用户要求结束 B 启动 C。已向核实身份的 torchrun PID `4097156` 发送 SIGTERM，
  主 PID `4009567` 已退出并释放独占锁。`train.exit`、`pipeline.exit` 均为 1，
  `stage` 保留末阶段 train，未进入验收。不要依据 PID 文件或 stage 判断其仍在训练。
  `full_cache.exit` 与 `verify_cache.exit` 均为 0，完整扫描记录在 `cache/verified.json`。
  看 `stage`、`pipeline.{pid,log,exit}`、`train.log`、`accept.{stage,log,exit}` 和对应退出码。
  缓存与训练 TensorBoard 在 `cache/tb`、`train/tb`。
  门禁和压测证据已同步至本地同路径，帧文件只在服务器。保持部署清单和源码不变。
  教师只读复用现有权重、Apple 源码和 timm 1.0.27。CPU 预检时将 ONNX Runtime 1.24.4 和
  flatbuffers 25.12.19 按 wheel 哈希离线装入该工作目录的 packages，不修改原厂 Torch 或原环境。
  当前 PyTorch 实现不依赖这两个包。正式验收入口 `env/e2e/v5b_accept.sh`。

- 八摄 V5-A 服务器工作目录 `work_dirs/e2e/navsim_v5a_ego3d/eight_cam/`。
  `cache/full_{train,val}.json`、`gate/summary.json` 已通过。`stage` 与 `accept.stage` 均为
  `complete`，`train.exit` 与 `accept.exit` 均为 0。训练 12 轮，见 `train/{curve,completed}.json`，
  最佳为第 7 轮 `train/best.ckpt`，仅含 EMA 和元数据。门禁和训练的 TensorBoard 路径分别是
  `gate/tb` 和 `train/tb`。全量缓存与训练串行执行，训练阶段只读缓存。启动与依赖见
  [八摄入口](../env/README.md#navsim-v5-a-八摄线性-3d-rope)。
  教师在 `ckpts/v5a/`，独立依赖在 `work_dirs/v5a_runtime/packages/`，Apple 源码在
  `temp/v5a/ml-depth-pro-2-main/`，测试时仍需保留。未修改原厂 Torch 或 SDK。
  验收入口 `env/e2e/v5a_accept.sh`，查看 `accept.{pid,stage,log,exit}`。曾在 PolarFS 阻塞等待锁时报错 512，
  改用 pidfd 等待持锁启动器退出，再尝试非阻塞获取锁。结果在
  `eval_results/e2e/navsim_v5a_ego3d/eight_cam/navtest/`。该轮验收已完成，不重复启动。
  已核验服务器 `predictions.npz` 与 `frozen.json` 的哈希绑定，取回 `summary.json`。

- 全训练 TensorBoard 入口 `bash env/e2e/tensorboard.sh` 已同步服务器并实测，固定
  `127.0.0.1:6006`，默认停止本项目旧实例并后台重启。按当前用户、项目路径和端口识别，
  不停止其它服务。CPU 入口跳过厂商 sitecustomize，显式使用 TensorFlow stub，不导入 Torch。
  训练事件通过软链接汇总到 `work_dirs/tensorboard/runs/`，跳过依赖和已知数据/评测缓存，
  保留原相对目录；索引与 TensorBoard 各每 30 秒刷新。直接读整个 work_dirs 会因大型缓存
  长时间没有仪表盘；TensorBoard 2.20 的 scalar 采样设 0 会返回空曲线，现设 100 万点。
  服务器已核对 34/34 事件目录加载、31 个目录有标量、Scalars/Time Series 激活。
  V4 `train/total` 的 1,596 点及末步 31,920 与原事件一致，旧服务退出，新服务无 PPU 句柄。
  PID、服务日志及验证记录在 `work_dirs/tensorboard/`；本机 SSH 转发和命令见
  [env](../env/README.md#查看全部训练-tensorboard)。

- NAVSIM v2 单阶段 `navtest` 环境位于 `work_dirs/navsim_runtime/navsim-0a380a9/`，
  需显式切换 devkit 和导入路径，原 `env/navsim-env.sh` 仍默认 v1.1。两版缓存互不兼容。
  `work_dirs/navsim/epdms_navtest/` 保存 v2 的 `metric_cache/`、缓存和评分日志、退出码及
  `reference/verified.json` 的官方 Agent 路径对照。逐帧与汇总输出在
  `eval_results/e2e/navsim_epdms_navtest/`，固定源轨迹及输入哈希见 `predictions.npz` 和 `frozen.json`。
  只需 CPU，命令和环境见 [env](../env/README.md#navsim-v2-单阶段-navtest-epdms)。

- V4 独立目录 `work_dirs/e2e/navsim_v4_kinematic/`，门禁 A 的 500 帧回放及逐帧 ADE 见
  `gate_a/anchor_val.npz`，控制锚点在 `anchors/`。道路缓存 `work_dirs/navsim/road_sdf_v4_76m/`
  在服务器保存完整分片，本地只有清单及校验记录。门禁 B 经 `env/navsim/launch_v2a.sh` 核验设备节点仅物理 4–7，
  单测与四卡 100 步门禁均通过，证据在 `gate_b/`。12 轮正式训练已完成，见 `train/completed.json`，
  日志 `train/train.log` 和 `train/iterations.jsonl`，TensorBoard `train/tb/`，权重 `train/epoch_{ep}.pth`。
  手动 CPU 入口 `env.e2e.v4_official` 已完成 val。结果根目录为 `eval_results/e2e/navsim_v4_kinematic/`，
  选轮和五折记录在 `official_summary.json`，逐候选轨迹和官方评分保留在服务器各 `epoch_*/`。
  测试入口 `env.e2e.v4_navtest`，导出经 `env/navsim/launch_v2a.sh` 和设备核验，v1.1 评分只用 CPU。
  测试日志在工作目录 `navtest/`。第 8、12 轮 v1.1 测试已完成，服务器结果根目录下
  `navtest/epoch_{8,12}/` 各保留四份 rank NPZ、锁定记录及 PDMS，复用时不重复导出。
  第 8 轮 EPDMS 通过 `env.e2e.summarize_v4_navtest --freeze-epoch 8` 单独锁定实际选轨，
  复用已有 navtest v2 缓存。工作目录与结果根目录下的 `navtest/epdms_epoch_8/` 分别保存
  日志及退出码、轨迹和评分。已完成，恢复时不重复提取或打分。见
  [单轮操作](../env/README.md#v4-第-8-轮单阶段-epdms)。
  临时验证集 v2 缓存构建已停止，片段移到项目 temp，未用于评分。

- V3-A 单次终评已完成，独立记录在 `eval_results/e2e/navsim_v3_potential/navtest/` 的 frozen.json、device_*.json、done_*.json、verified.json 和 delivery.json。原训练流水线 complete_val_only 只描述训练与 val。CPU 道路诊断在其上级目录的 road_dac_gap_audit.json。未修改任何缓存。

- 2026-12-12 已核对并停止 Listwise Scorer v2 的调度、训练进程及原项目 TensorBoard。
  旧 v2 的 pipeline_status 启动记录不再代表实时状态，最后更新见 train/iterations.jsonl 的 step 3963。
  根目录 18 份历史通信转储移到 temp/pccl_dumps/。
  V3-A 的独立入口为 `bash env/navsim/launch_v2a.sh -m env.e2e.v3_run`，工作目录
  `work_dirs/e2e/navsim_v3_potential/`，已完成 12 epoch 和全量 val（`pipeline_status=complete_val_only`），读取 `gate_v3/pipeline_status.json`、`gate_v3/summary.json`
  与对应阶段 iterations.jsonl。当前快照、权重线性测试、分阶段日志均在 gate_v3/。
  根目录 pipeline_status.json、gate/ 和 gate_v2/ 只对应前两次门禁。
  设备按既有护栏校验节点与静态 UUID。原厂 Torch 的严格确定性模式拒绝原生 grid_sample 及自适应平均池化反向，
  V3-A 在自身训练作用域使用确定性四邻域反向和整除窗口分块平均，不改旧模型或 SDK。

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
- 验证回放服务使用项目 `work_dirs/val_replay/runtime/http.sock`，本机 SSH 转发
  [nuScenes](http://127.0.0.1:18761/) 和 [NAVSIM](http://127.0.0.1:18761/?dataset=NAVSIM) 实测可用。
  NAVSIM 读取 `work_dirs/e2e/navsim_depth_listwise_scorer/manifests_v3/val_manifest.json`、
  `work_dirs/navsim/v2a/cache/` 和只读原始数据，注册 V2-A、Base、Depth、Listwise v1、V3-A、V4。
  验证记录和视图在 `eval_results/val_replay/<任务 ID>/`，样例核对在 `work_dirs/val_replay/navsim_compat/`。
  `nuscenes_base.json` 的“训练版本”同时注册
  `nuscenes_base_train_v2`（无深度）与 `nuscenes_base_train_v3_depth_filter`（深度，默认），各自加载原训练配置；
  `nuscenes_gtrs_scorer.json` → `nuscenes_gtrs_scorer_train`，并保留三份旧 BEV-Planner 配置与历史任务。
  HTTP 和调度进程以空设备遮罩、预加载节点保护运行。NAVSIM 地图由 CPU 子进程只读打开。
  推理默认物理 6、7，单日志使用首卡。NAVSIM 经 `env/navsim/launch_v2a.sh` 在导入 Torch 前
  限到指定单卡，启动核对节点和 UUID。样例进程分别实查仅打开指定的物理 6 或 7。
  12 月 12 日曾记录旧 HTTP 进程持有允许范围外的句柄。12 月 14 日首次切换前已核对身份和任务空闲，
  停止旧进程前未复核其句柄，无法追溯当时状态。随后切换前后均核验服务无加速器句柄，新进程已加载保护库。
  启动与离线导出命令原位维护于 [env/README.md](../env/README.md#验证集推理与交互回放)，服务 PID 记录在服务器同目录 `service.pid`。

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
