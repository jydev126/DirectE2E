# DirectE2E 环境与实验入口

源码位于项目根目录。以下设备命令在服务器个人项目中执行，实际入口与
依赖位置见 [SERVER](../memory/SERVER.md)。正式训练/全量评测仍须按项目规则授权。
当前默认仅能使用物理 PPU 4–7，禁止对 0–3 或其运行任务做任何操作。
启动前核对设备选择；`CUDA_VISIBLE_DEVICES` 遮罩后的逻辑编号从 0 开始，
而 `--gpus`、回放服务 `--devices` 会为子进程重新设置物理设备，不能仅依赖外层遮罩。

## 双机共享权限

PPU 与 5090 的 `yjy` 分别为 UID 1002、1004，项目共用 `yjy_shared`（GID 2000）。
共享目录保留 setgid，使子目录和文件继承组。配合 `umask 002`，普通新目录为
`2775`，普通新文件为 `0664`。私密资料、各自的虚拟环境、运行时和依赖目录保持隔离。
共享文件发布时应让组权限与所有者一致。临时文件常以 `0600` 创建，外部复制也可能
保留源权限。发布前检查组和权限，避免直接以私有权限重命名到公共路径。

传入两端共用的源码或产物时，PPU 入口可用 `rsync -rtO --no-perms --chmod=g=u`，
5090 无 rsync 时可在发送端用 `tar --mode=g=u -cf -`，接收端在目标共享目录用
`tar --no-same-owner --no-overwrite-dir -xf -`。只传需要共享的路径。实测这两种方式
在已设置组继承的目录新建文件时均让组权限与属主一致，已有文件的权限需另行核查。

[权限工具](shared_permissions.py)默认只检查项目树，跳过软链接、独立环境、私密路径和特殊文件。
多重硬链接若需要修改会单列并跳过。运行前检查新增的环境目录是否已包含在排除项中。
需要修复时，在对应文件所属的机器上使用 `--apply`。两边都有待修项时分别执行，再从任一端复查。
PolarFS 下显式设置目录 setgid 时要以共享组作为有效组，否则可能丢失该位。

```bash
cd /ada/yjy/DirectE2E
/usr/bin/python3 -IB env/shared_permissions.py
sg yjy_shared -c '/usr/bin/python3 -IB env/shared_permissions.py --apply'
/usr/bin/python3 -IB env/shared_permissions.py
```

只读检查退出码 0 表示通过，2 表示仍有待处理项（`pending_1002` / `pending_1004`），
1 表示遇到错误或需要单独核查的硬链接。修复不改文件内容、所有者或其他用户权限。
同一数据库和实验目录仍应单端写入，训练期间只读使用已发布索引。

## SimScale 与 AlpaSim（5090）

以下命令均在 `ssh 5090` 的 `/ada/yjy/DirectE2E` 执行。存储、版本、当前验证范围见 [SERVER](../memory/SERVER.md#2-路径与存储) 和 [STATUS](../memory/STATUS.md)。禁止正式训练，不启动或修改 Navcart、PPU 或 WorldEngine 任务。

### SimScale

`env/simscale/cpu.sh` 强制 CPU，复用 5090 现有 V4 native 路径和 NAVSIM v1.1。只读共享地图，锁文件位于项目检查目录。V4.1 合成标签单独写入 `work_dirs/simscale/v4.1/cache/`，每包按实际最大目标数存储，混合批使用 `env.e2e.v4_1.data.collate`。先跑试片，扩量命令只接受明确列出的 Recovery-0 历史包号，按已有的 `hist.json` 和 `packages.json` 选包，复用已校验的文件。

```bash
bash env/simscale/cpu.sh env.simscale.cache recovery0-32
bash env/simscale/cpu.sh env.simscale.projections
bash env/simscale/cpu.sh env.simscale.review
bash env/simscale/cpu.sh env.simscale.test_mixed
bash env/simscale/cpu.sh env.simscale.expand 0 1 2
bash env/simscale/cpu.sh env.simscale.expand 0 1 2 --apply
bash env/simscale/cpu.sh env.simscale.audit 0 1 2
```

- `work_dirs/simscale_check/projections` 的 raw 是原图，calib 为标定投影，pinhole 是去掉畸变项的对照。黄色为三图层道路并集边界（假设局部 z=0），绿色为当前有效框。蓝色与粉色按当前相机投影 +1、+4 s 全量有效框，使用各时刻原始高度与 z，不应同当前车影重合。以日志位姿字段对齐，未使用底行全零的辅助变换矩阵。
- `mixed(real_train, manifests, names, transform, empty_labels)` 接受真实训练 Dataset、官方清单目录、热分片名、AgentInput 特征函数与占位标签函数。V4 默认参数及 V4-L 双分辨率调用见 `env/simscale/test_mixed.py`。例如传入 `["recovery0-hist-000", "recovery0-hist-001", "recovery0-hist-002"]`，不要叠加有重复样本的试片。签名、哈希或来源冲突时拒绝读取。另传 `filter_anomalies=True` 只排除人工已标异常（当前 4 条），默认 False 保留风险标记。
- 合成行始终有 `is_synthetic=True, depth_valid=False, render_risk=True`，`render_anomaly` 只标抽检已见异常。NAVSIM v1.1 即便关掉点云也会构造 Path，仅读取时在历史副本填空串，传感器配置关闭点云。用 `env.simscale.loss.training_forward(net, x, y, weights, syn_imi=False)` 传递掩码。合成行仅对安全头做 Road、NC、前向余量的 BCE 与排序，不使用合成目标轨迹、伪标签、平滑、模仿压制或深度监督。掩码拒绝开启合成模仿。共享表征仍可接收安全梯度。
- 默认第三通道沿用 V4 的 headway。可显式传 `third_target="ttc"`，使混合批两种来源统一改用 1 秒内的离散碰撞时间标签。从当前状态和未来各轨迹节点按定速、航向不变外推 0.5 和 1 秒，检查相应有效动态框。该项还要求 NC 通过。只在 4 秒内有框处判断，不能替代官方 TTC 评测。该适配层没有改动原训练脚本。

### AlpaSim

官方挑战分支的 NuPlan 预设跳过 TrafficSim，默认非线性控制器。主线包含 SQP 和 CAT-K，原生入口要求 USDZ。Garage 可参考单机服务编排，但原预设未解决这两项。这里直接使用官方事件循环、渲染和评估服务，采用独立本机进程解决协议差异。仅作本地对照。参考 [官方挑战提交](https://github.com/NVlabs/alpasim/tree/c11c5f4b6255e8c5686ee70ae9fb2efdfe8c8280)、[主线服务提交](https://github.com/NVlabs/alpasim/tree/8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d)、[Garage](https://github.com/valeoai/Alpasim_garage) 和 [NuPlan 资产](https://huggingface.co/datasets/OpenDriveLab/AlpasimChallenge2026_nuplan_track)。两套协议的描述符不能在同一 Python 进程注册。

- `bash env/alpasim.sh <命令>` 默认隐藏所有 GPU。仅在 `auto/state.json`、任务队列、`nvidia-smi` 占用和计算进程都核实空闲时才用 `ALPASIM_GPU=<物理编号>`。启动器把单卡转为 UUID，拒绝已占用的卡。所有服务仅监听回环地址。首次准备空目录可运行 `bash env/alpasim/checkout.sh`，独立环境已存在时不要重装。
- `work_dirs/alpasim_runtime` 的 `src` 为挑战提交，主线 `git archive` 导出到 `services` 并以 `COMMIT` 记录版本。独立 venv 的构建脚本为 `bootstrap.sh`、`extras.sh`，主线服务的单独目标目录由 `service-build.sh` 生成，均位于 `env/alpasim/`，通过上述入口运行。编译器由 `python -m env.alpasim.toolkit` 在项目内准备，`python -m env.alpasim.compile` 在隐藏设备的情况下编译 gsplat。
- 下载器按 LFS 哈希回读。仅在另行决定全量同步时才给 `env.alpasim.assets` 传 `--fetch all`，该参数只同步归档。试验集选取挑战清单前 6 条。不要并发复用同一目标文件。遇到中断保留 `.part`，先排查写入者及哈希。确认写入进程结束后，下载与扩包均支持 `--resume`，重取末块并对新对象做完整校验。

```bash
bash env/alpasim.sh python -m env.alpasim.assets --fetch configs nuplan_test part001
bash env/alpasim.sh python -m env.alpasim.catk_assets
bash env/alpasim.sh python -m env.alpasim.subset cache
bash env/alpasim.sh python -m env.alpasim.subset assets
bash env/alpasim.sh bash env/alpasim/preflight.sh
bash env/alpasim.sh python -m env.alpasim.v4
bash env/simscale/cpu.sh env.alpasim.check_input
bash env/alpasim.sh bash env/alpasim/mode.sh challenge -m env.alpasim.check_dynamics
bash env/alpasim.sh bash env/alpasim/mode.sh bridge -m env.alpasim.scene 6
bash env/alpasim.sh bash env/alpasim/mode.sh challenge -m env.alpasim.client cpu-wire-new
bash env/alpasim.sh bash env/alpasim/mode.sh challenge -m env.alpasim.test_episode cpu-integration-new
bash env/alpasim.sh bash env/alpasim/mode.sh challenge -m env.alpasim.check_mtgs
# 只读 CPU 回放曝光几何。V4 使用已记录的局部规划重建回包，不重新推理
bash env/alpasim.sh bash env/alpasim/mode.sh challenge -m env.alpasim.check_exposure work_dirs/alpasim_check/v4ema01
# 两场 CPU 测试图及一场真实 V4 的送达和接管核验
bash env/alpasim.sh bash env/alpasim/mode.sh challenge -m env.alpasim.check_delivery work_dirs/alpasim_runtime/cpu-trace{1,2} work_dirs/alpasim_check/v4ema01
bash env/alpasim.sh bash env/alpasim/mode.sh challenge -m env.alpasim.check_tracks --handover work_dirs/alpasim_runtime/cpu-trace{1,2} work_dirs/alpasim_check/v4ema01
```

- `scene.py` 用挑战分支 trajdata 读取 NuPlan 场景，主线 CATKSceneAdapter 和 Rust 模块处理轨迹、地图和 ID。单场服务使用官方 CAT-K 权重和 16 步历史窗口。前两次回放仅取已有历史。全局预热截至 1.517 s，仍在场且历史足够的车辆在此时接管。余下车辆先用原始 10 Hz 观测初始化，快门终点插值不计数。满 5 点即从第 5 点单独预测，保留原生 5 点静止保护。预测前截断该车后续日志，未接管车辆不进入有效预测掩码。后续只提交 CAT-K 预测。全段不足 5 点记录在 `short_track_unhanded`。保留车道相对高程变化，以观测车框中心为高程基准。
- `backend/handover.jsonl` 记录逐车交接、初始化和预测回包、每个窗口有效历史及合并前的官方 XY。用 `check_tracks --handover` 对照 ASL、各时刻的 `tracks.jsonl` 前缀、模型输出和回包，分阶段报告相邻速度差及适配误差。检查通过不能证明原始轨迹平滑。原日志跳动及模型输出的速度变化均不平滑或回填。旧 `dummy01` 送达失败、`dummy02` 静止保护失败，保留作对照。CPU 的 `test_episode` 使用测试图，仅核验运动及请求，默认场景索引 0，运行名后可加索引 1。
- `Driver(policy, transform, log)` 接受可调用模型。默认变换用四个完整 2 Hz 时刻的八路 RGB、相机标定、后轴位姿、车身速度及加速度。MTGS 使用曝光开始的位姿，控制器在曝光结束时决策。以已收到的自车位姿在平面上线性插值并按最短圆弧插值航向。把起点到终点的变换左乘每帧相机安装外参，标定本身不变。自定义 transform 的第六个参数为这四个 4×4 矩阵。缺少时间覆盖、曝光不同步或相机重复即拒绝。去掉官方路由末尾的 NaN 填充，按最后有效点相对方位 ±20° 区分直行、左、右，无有效路由点时未知。策略返回 8×3 局部 SE2，回包附当前原点。保留挑战相机、地图路由和跳过地面物理的设置，将强制日志预热改为 1.5 s 以收齐历史。NuPlan 初始记录是车体系向量，在数据源层旋转进地图坐标以匹配运行时初始化，接收的速度和加速度按车体系使用。图像进模型前为 RGB uint8，V4 内部翻转通道后按权重的均值和标准差归一化一次。V4 通过私有 socketpair 调用只读 `.venv-5090` 子进程，EMA 权重 SHA-256 为 `bf3a9bdd51140004358631190a221444f2e175cb467eeb8a3398ab182aec5ba3`。
- 0.54 客户端以本次查询位姿为回包末点。新车首帧还携带服务已提交的上一观测点，`ExposureSensors` 在运行时仅存终点时使用该点构造首帧曝光。要求与曝光起止时间精确一致，校验提交的终点，不修改 CAT-K 的内部预测。用 `check_delivery` 分别核对原运行和复测，测试图仅验证请求，不能证明渲染质量。
- 真实渲染前先核对 `mtgs_alignment.json` 中各场景的 `unresolved`，存在缺少对应模型的动态目标时停下报告。首场因 4 个未匹配对象暂停。单场入口为 `ALPASIM_GPU=<空闲卡> bash env/alpasim.sh bash env/alpasim/mode.sh challenge -m env.alpasim.rollout dummy 1 <新运行名>`。本次仅在两场 CPU 核验后对索引 1 运行一次 `v4`，保留原始速度变化风险。输出目标为 `work_dirs/alpasim_check/<运行名>/` 中 `backend/{services.log,sqp.jsonl,tracks.jsonl}` 和 `rollouts/<场景>/<UUID>/{rollout.asl,metrics.parquet,observations.json,tracking.jsonl,summary.json,mtgs-*.jpg}`。抽取起点、中段、与原日志偏离最大及首点跟踪偏差最大时刻和安全异常帧。Driver 端的估计位移不作执行真值。执行对照取预热之后的控制器真实状态，0.5 s 为实际跟踪，长时距含后续重规划。舒适性用车身纵横加速度与差分 jerk RMS 描述。

- 已完成的 `v4ema01` 可在 CPU 上从 ASL 重新导出抽帧。以下命令按已有 summary 中的时刻更新八路拼图和 `camera/<微秒>-<相机>.jpg` 原始 JPEG，不重跑闭环。

```bash
bash env/alpasim.sh bash env/alpasim/mode.sh challenge -m env.alpasim.evidence work_dirs/alpasim_check/v4ema01
```

## RTX 5090 环境

在 `ssh 5090` 的新会话中执行以下命令。每次启动 Python 前都要先加载环境，
已加载旧驱动库的 Python 进程需重新启动。

```bash
cd /ada/yjy/DirectE2E
source env/cuda5090-env.sh && uv pip check --python .venv-5090/bin/python
```

[cuda5090-env.sh](cuda5090-env.sh) 按 `/sys/module/nvidia/version` 选择宿主机
的 CUDA 驱动、PTX JIT 和 NVVM 库，通过用户目录中的版本化软链优先加载。
若脚本报缺库，先核对 Pod 的驱动挂载。仅激活虚拟环境仍会用到容器的 580 兼容库。

本次补装的直接依赖清单位于服务器 `work_dirs/cuda5090/requirements.in`，
`before.txt` 固定原有 Torch、CUDA 等包，`after.txt` 记录安装后版本。
在相同的 cu128 基础环境上需要重装这些依赖时，先检查解析计划，确认不替换原有包：

```bash
uv pip install --dry-run --python .venv-5090/bin/python \
  --index-url https://mirrors.aliyun.com/pypi/simple \
  -c work_dirs/cuda5090/before.txt -r work_dirs/cuda5090/requirements.in
```

去掉 `--dry-run` 执行安装。复查 NCCL 时，先确认目标卡空闲，
再依次用 `1`、`2`、`8` 作为进程数运行以下命令。脚本会在通信前核验设备节点及 UUID。

```bash
OMP_NUM_THREADS=1 python -m torch.distributed.run --standalone --nproc-per-node=1 work_dirs/cuda5090/verify.py
```

### NAVSIM V4.1 独立 GT

5090 项目根目录下的 `work_dirs/navsim/v4.1/gt/release.json` SHA256 为 `77d89aa59ce4abd00d4cde264025db122069b1d6527103669e9c0f235c470243`。目录中有 SQLite、清单、原行序、真人与冻结伪 GT、权重及独立几何分片。生成过程中只读导入基线数据，日常读取无需 V2-A 缓存。原始传感器数据和 V5 教师特征保持共享。

```bash
cd /ada/yjy/DirectE2E
sha256sum work_dirs/navsim/v4.1/gt/release.json
bash env/e2e/v4_1/cpu.sh test_gt
bash env/e2e/v4_1/cpu.sh check --full --workers 24
```

[核验](e2e/v4_1/check.py)在 CPU 上使用固定控制量和历史 V4 Ep8 候选，比较时才打开旧缓存。首次离线构建按 `cpu.sh build --workers 64`、`cpu.sh publish` 顺序完成，发布后禁止覆盖。首次生成的源码在 `work_dirs/navsim/v4.1/build_source/`，随后入口移至 [build.py](e2e/v4_1/build.py)，几何源码与首次生成时的 SHA256 一致。

新训练入口需显式使用 [V41Dataset 和 collate_labels](e2e/v4_1/data.py) 与 [V4.1 损失](e2e/v4_1/losses.py)。未来框槽位按单时刻独立排列，不承担跨时刻 ID 对应。张量按批内最大框数补齐。R = −1 表示未知，使用 [metrics.py](e2e/v4_1/metrics.py) 排除未知值。独立[回放制标](e2e/v4_1/replay.py)从实际导出的 rank 分片读取。navhard 仅在有日志真值的阶段制标。历史模型的训练入口委托给同一[训练程序](e2e/v4_1/train.py)。`arch_version` 只表示视觉结构。原始图像、锚点和教师特征均不提供碰撞监督。

在 5090 项目根目录，以下命令依次检查配置、运行 CPU 测试和查看队列。

```bash
bash env/e2e/v4_1/run.sh cpu -m env.e2e.v4_1.entry l check
bash env/e2e/v4_1/run.sh cpu -m unittest env.e2e.v4_1.test_gt env.e2e.v4_1.test_pipeline
Q=work_dirs/e2e/navsim_v4.1_kinematic/queue
tail -n 6 "$Q"/worker{0,1}.log
```

已授权且两组空闲时，`bash env/e2e/v4_1/start.sh` 启动两个脱离终端的工作进程。独立单任务使用 `bash env/e2e/v4_1/run.sh cpu -m env.e2e.v4_1.entry l train --group 0`。单次调用只指定一组，内部按 GPU UUID 分配四卡并独立选端口。不要再外套 torchrun。键 `l c n d v a p t` 分别为 V4.1-L、V5.1-C、Navcart、单帧 D、V4.1、冻结 A、P1、Temporal。两组首选顺序为 `lnavdpt` 和 `cdvnapt`，共享领取记录，每个模型只由一组执行。

每任务先独立 100 步，记录输入哈希、前后 20 步损失和显存，再从头训练。每轮 2,660 步，全局批量 32。Ep5 起每轮完整 EMA 验证，连续两次相邻 PDMS 严格下降停止。每轮保存完整训练状态与 `last.json`，验证后的最高分对应 `best.json`。断点按已完成的整轮恢复。单任务错误写入对应领取记录并继续其他任务。修复后可在原分组空闲时用单任务的 `resume --group <组号>` 恢复已通过门禁的任务，保留中断日志。训练中逐步损失以 `train/iterations.jsonl` 为准，训练结束后由评测入口补写 TensorBoard 事件。运行日志见各自的 `gate/`、`train/` 和 `accept/`，部署前的配置按原 SHA 保存于 `work_dirs/val_replay/research/sources/`，只用于核验历史快照。

[评测程序](e2e/v4_1/post.py)按最佳 EMA 导出完整 val、navtest、navhard，校验四分片顺序，执行官方分数、几何重算与 SQLite 回放注册，每个 split 抽查三条。正式放行凭据是各模型评测目录的 `complete.json`。

### 5090 八卡 V4 复核

在 `ssh 5090` 的项目根目录执行。第一条只查输入哈希，第二条使用全部 8 张空闲卡，
在 `work_dirs/cuda5090/v4/verify-*/` 新建输出。原验证证据在同级 `eight/`。

```bash
bash work_dirs/cuda5090/v4/recheck.sh --check
bash work_dirs/cuda5090/v4/recheck.sh
```

该入口在服务器 `work_dirs/cuda5090/v4/` 下维护专用运行环境。它加载
`env/cuda5090-env.sh`、`packages/` 的 MMCV 1.6.1 / MMDetection 2.26.0 / MMSegmentation 0.29.1、
`devkit/` 的 NAVSIM 兼容依赖及共享只读 NAVSIM、nuPlan 源码。
`prepare.py` 生成 `native/`，仅导入 V4 所需模块、提取原 EMA 函数并延迟导入旧 BEVPool 扩展。
V4 走原生 NativeLSS。索引使用哈希核验过的只读副本 `navtrain.sqlite`。

`eight/probe.py` 核验设备和 UUID，严格加载第 8 轮 EMA 做固定 256 帧回归，
随后从 nuImages 初始化做 8×4 的 3 个训练更新。`eight/score.py` 在 CPU 上对两端所选轨迹重新评分。
原 `v4_train.py` 锁定 PPU 四卡和既有输出目录。正式 5090 作业需使用独立八卡启动入口、设备核验及新输出目录，
按项目规范先做 100 步门禁。不要用原 PPU 启动器在 5090 上开训。

## 当前 PPU 服务器环境

```bash
cd /ada/yjy/DirectE2E
source env/ppu-env.sh
CUDA_VISIBLE_DEVICES=4 python env/preflight.py --config configs/bev_next/bev_planner.py
CUDA_VISIBLE_DEVICES=4 python env/verify_bevplanner.py --config configs/bev_next/bev_planner.py
```

已恢复项目 `.venv`、数据链接及 BEVPoolv2 扩展、但项目外旧依赖丢失时，
先核实个人 SDK `/ada/yjy/ppu-sdk` 可用，再执行 `CUDA_VISIBLE_DEVICES=4 bash env/restore_ppu_runtime.sh`；
该脚本仅重建项目内旧版 OpenMMLab、Shapely 及写入保护，最后执行预检。
若 BEVPoolv2 扩展也丢失，再在该环境下用 `MAX_JOBS=2 python env/build_bev_pool.py` 重建。
全新 `.venv` 的普通兼容包还需单独准备，不能用此脚本替代完整环境安装。

- uv venv 使用 `/opt/ac2/bin/python --system-site-packages`；复用厂商
  Torch `2.9.0+ali.10.ppu2.1.0.cu130`，不运行会替换 Torch 的旧依赖清单。
- 原 venv 的限定兼容包曾只读复制自旧个人环境；2026-12-08 该外部环境已丢失。
  重建入口将固定版本 MMCV1.6.1、MMDet2.26.0、MMSeg0.29.1、MMCls0.25.0
  及 Shapely 兼容组件置于 `work_dirs/ppu_runtime/`，不改 UniAD。当前恢复实测状态见 SERVER。
- 使用个人 `/ada/yjy/ppu-sdk` 与其 runtime cache；应用缓存、编译和 tmp
  在项目内。`PYTHONPATH` 直接指向项目根；项目内 libc write guard 源码及编译件分别位于
  `env/ppu_write_guard.c` 和 `work_dirs/ppu_runtime/ppu_write_guard.so`，限制常见文件写入路径，
  不是内核级沙箱。
- BEVPoolv2 编译输出 `mmdet3d/ops/bev_pool_v2/bev_pool_v2_ext.so`，不入 Git。
- `data/nuscenes` 外层属于本项目，原始 samples/sweeps/maps/CAN/元数据
  子目录只读链接共享数据。infos 在本项目外层生成，不覆写共享数据。

## 查看全部训练 TensorBoard

在服务器运行（无需 `source` 环境）：

```bash
cd /ada/yjy/DirectE2E
bash env/e2e/tensorboard.sh
```

固定监听 `127.0.0.1:6006`，每次运行默认停止本项目在 6006 的旧 TensorBoard 并后台重启。
扫描 `work_dirs/` 中的训练输出，涵盖 nuScenes、NAVSIM 的 `tb/`、旧基线 `tf_logs/` 和门禁日志，
跳过依赖目录及已知数据/评测缓存。事件文件以软链接汇总至 `work_dirs/tensorboard/runs/`，
避免 TensorBoard 遍历大型缓存；Runs 名称保留相对目录，按需筛选正式训练。
目录索引与 TensorBoard 各每 30 秒刷新，新增训练自动出现。每条标量曲线最多显示 100 万点，
启动检查等待实际标量标签可用。只读取原始事件，不启动训练，不加载 Torch/TensorFlow 或使用 PPU。
使用现有 Python/TensorBoard 依赖，不自动安装；可用 `TENSORBOARD_PYTHON` 指定解释器。

在自己电脑另开终端保持 SSH 转发运行：

```bash
ssh -p 201 -N -L 6006:127.0.0.1:6006 yjy@8.130.170.205
```

浏览器打开 [TensorBoard](http://127.0.0.1:6006)。若本机 SSH 配置报权限错误，可加 `-F /dev/null`。
服务日志与 PID 为 `work_dirs/tensorboard/tensorboard.log`、`tensorboard.pid`。
重启只识别当前用户、本项目、端口 6006 的 TensorBoard；端口被其他程序占用时报错，不停止其他任务。

## 训练与恢复

配置与输出必须显式选择。初始化和恢复是两个互斥参数，入口不会寻找最新权重。
相对路径在启动时解析；模型配置内的数据路径相对项目根目录。

`bev_planner.py` 是当前无状态基线；`bev_planner_ego_query.py` 直接继承它，
只改变自车状态融合方式。两者共用 indexed infos，新训练和恢复使用同一配置。
配置不指定卡型或卡数；`--gpus` 必须显式选择设备，global batch 默认32，
启动时按实际卡数分配每卡batch（例如4卡×8、2卡×16；当前只允许使用后四卡）。
显存不足时可用 `--cfg-options global_batch_size=8 data.workers_per_gpu=2`
调整总batch和worker；入口同步换算每epoch步数、保存、验证和EMA保存间隔，
保持epoch预算。总batch必须能被卡数整除，学习率不会自动缩放。
改变总batch是实验协议变更，不能与原batch32结果直接当作同设置比较。

其他服务器使用其已配置的Torch/CUDA及OpenMMLab环境，直接调用Python入口；
`ppu-env.sh`、`bootstrap.sh`、`preflight.py` 是当前PPU服务器专用工具，
不在其他硬件上套用。数据和初始化权重路径可通过 `--cfg-options` 覆盖。
只验证了当前PPU栈；配置可选择其他卡数不代表已验证其他硬件运行。

```bash
# 仅校验参数、解析配置和记录命令，不启动训练
python env/train.py --config configs/bev_next/bev_planner.py \
  --work-dir work_dirs/my_experiment --gpus 4,5,6,7 --seed 0 --dry-run

# 从指定 checkpoint 恢复；移除 --dry-run 才执行
python env/train.py --config configs/bev_next/bev_planner.py \
  --work-dir work_dirs/my_resume --resume-from /path/to/raw.pth \
  --ema-checkpoint /path/to/matching_ema.pth --gpus 4,5,6,7 --dry-run
```

- 仅初始化模型用 `--load-from PATH`；backbone initializer 仍是配置中的
  `model.img_backbone.init_cfg`，可用 `--cfg-options` 显式覆盖其 checkpoint。
- `--resume-from` 恢复 raw/optimizer/iteration，推进 sampler；EMA counter
  根据 checkpoint 的实际 iteration 计算。提供 `--ema-checkpoint` 时校验
  两份权重完成步数一致；省略时从恢复的 raw 重置 EMA，并在 provenance 标明。
  BEV历史/RNG未完整保存，仍不承诺逐位恢复。
- `--cfg-options key=value ...` 支持 MMCV 的覆盖语法。checkpoint 选择集中在
  CLI；若配置另设非空 `load_from`/`resume_from`，入口报错避免歧义。
- 每次执行在指定 work-dir 下产生独立 `attempt_*`，记录解析后配置、源码/
  权重哈希、命令、日志和退出状态；`launch.lock` 避免同一run并发启动。
- 同一 `env/train.py` 的 `--smoke` 强制两步、0 worker、无验证；
  数据子集用 `--cfg-options` 指定。smoke不能代替正式指标复现。

## 推理与 checkpoint 比较

```bash
# 两帧最小验证：报告会标记为 subset
python env/evaluation/val_curve.py \
  --config configs/bev_next/bev_planner.py \
  --checkpoints /path/to/raw.pth /path/to/ema.pth --labels raw ema \
  --out eval_results/my_probe --gpus 4 --workers 0 --limit 2

# 完整 split；选定哪些 epoch 就显式传哪些文件，按参数顺序展示
python env/evaluation/val_curve.py \
  --config configs/bev_next/bev_planner.py \
  --checkpoints /path/to/epoch1.pth /path/to/epoch2.pth \
  --labels epoch1 epoch2 --out eval_results/my_curve --gpus 4,5,6,7
```

`--limit` 为每个 rank 的帧上限，默认0表示全量；每个完整scene只属于一个rank。
样本数、scene数及有效未来数来自所选配置的数据，未固定为某次实验数量。
当前指标读取器仍针对 BEV-Planner 的 nuScenes 6点/3s `metric_dict` 协议；
切换到不同输出协议的模型时需要对应适配，不能仅换配置宣称支持。

完整评测先对第一个rank运行两帧预检。每个 checkpoint 有独立 label 目录，
保存逐帧预测、预期 token/mask、汇总、完成标记及 provenance；根目录输出
`summaries.json`、`epoch_val.csv`、`validation.png`。

缓存身份包含解析后配置、实际源码（含dirty文件与BEVPool扩展）、标注文件及
权重 SHA256，不以 Git HEAD 作为唯一判断。身份不匹配或旧产物无身份时拒绝
复用并要求新输出目录；匹配缓存也重新检查文件哈希、token/mask、scene分配和
数值完整性。原始相机图像未逐文件哈希，仍以共享数据只读前提为边界。
历史评测目录保留原 provenance，不把旧 HEAD 改成新仓库提交。

`infer.py` 为单rank底层入口，要求 `--config --checkpoint --out`，可选择
`--rank --world-size --workers --limit --cfg-options`；其独立输出没有曲线级缓存
凭证，正式比较用 `val_curve.py`。单rank入口的 `--world-size` 默认1；
分布式入口显式传入实际rank数量。

若要等待指定训练完成：
`bash env/evaluation/run_after_train.sh --run-dir RUN --config CONFIG --checkpoints CKPT ... --out OUT`。
该入口等待选定run的锁，并检查最后一个attempt的退出状态。

## 取回、绘图与诊断

```bash
python env/evaluation/collect_fixed_curve.py --host USER@HOST --port PORT --remote-python /opt/ac2/bin/python \
  --remote-dir /absolute/project/eval_results/my_curve \
  --dest eval_results/my_curve --figure figure/my_validation.png

python env/evaluation/plot_train.py --config configs/bev_next/bev_planner.py \
  --logs /path/to/first.log.json /path/to/resumed.log.json \
  --end-iters 6153 10548 --out figure/my_training.png \
  --data-out work_dirs/my_run/plot_data
```

取回前在服务器核验完成状态、身份、逐rank哈希及汇总；重复执行覆盖相同产物。
不再自动插入报告或memory章节。多段训练日志必须显式提供各段保留的最后步数，
避免把回滚尾段计入均值。以上数字只是历史run的示例参数，不是程序默认值。

- `metrics.py PREDICTIONS --config CONFIG`：官方指标汇总及单独声明的
  nuScenes-PDMS3几何proxy；它不是NAVSIM官方PDMS，子集诊断加 `--preflight`。
- `diagnose.py --mode MODE --config CONFIG --checkpoint CKPT --out OUT`：有限样本
  BN/pool/坐标诊断；`--mode audit --predictions DIR ... --checkpoints CKPT ... --out OUT`
  可检查已选预测和权重。BN对照mode会有意改变推理行为，仅供诊断。
- `verify_geometry_fix.py --camera CAMERA.pt --out RESULT.json --ppu`：实际几何函数回归。
- `audit_labels.py --data-root DATA --out RESULT.json`：nuScenes split及标签核验。
- `verify_initializer.py --config CONFIG --checkpoint INIT.pth`：backbone初始化对照。
- `full_data_preflight.py --config CONFIG`：所选配置的真实pipeline检查。
- `resume_preflight.py --config CONFIG --checkpoint CKPT --world-size N`：sampler恢复检查。

## 数据准备

`prepare_infos.py --data-root data/nuscenes --workers 16` 调用官方 nuScenes
converter/get_gt，以完整scene分片；官方split数量检查仍保留，这是数据协议约束。
`serialize_infos.py SOURCE.pkl [--expected-count N]` 生成只读indexed records；
`make_smoke_infos.py --shards-dir DIR --out FILE.pkl --scenes 8` 生成指定smoke集合。

NAVSIM使用 `download_navsim.py MANIFEST --workers 6`；manifest必须位于项目内，
数据目标为已授权的 `/dataset/yjy/navsim`。地图恢复和辅助解包均要求显式
`--run-dir RUN`，分别运行 `recover_navsim_maps.py`、`accelerate_navsim_extract.py`。
下载/解包工具不加载模型，因此不接收模型配置或checkpoint。
131包、SHA256、地图CRC、路径过滤及完整包marker规则沿用原实现；
数据和实验状态见 [STATUS](../memory/STATUS.md)；NAVSIM 8 epoch 全量训练尚未启动。

## 两个 nuScenes final EMA 的输入诊断

在项目根目录 `source env/ppu-env.sh`，为每个配置选择对应的 final EMA 和独立输出目录。
可选参数 `--reference` 中的 `REFERENCE` 指向同一 checkpoint 已通过完整性核验的逐 rank 推理目录，其中含 `rank*.jsonl`。

```bash
CUDA_VISIBLE_DEVICES=4 python env/evaluation/blind_test.py --config "$CONFIG" --checkpoint "$EMA" \
  --out "$BLIND_OUTPUT" --device 0 --workers 3 --shards 2
CUDA_VISIBLE_DEVICES=4 python env/evaluation/bev_attribution.py \
  --config "$CONFIG" --checkpoint "$EMA" --reference "$REFERENCE" \
  --out "$ATTRIBUTION_OUTPUT" --figures "$FIGURE_OUTPUT"
```

Blank BEV 在规划头入口生效。`image_black` 是原始 RGB 黑图经原管线归一化后的输入，
不是归一化后的零输入。`image_zero` 在归一化之后使用 `torch.zeros_like`；`image_shuffle`
按目标 token 的确定性散列从其他 val 场景抽取一帧六相机图像，只替换图像，保留目标帧标定、
command 与标签，并记录 donor token/scene。三个图像分支分别维护独立的 encoder/head 历史，
按目标场景边界重置。Ego Blind 将 query 使用的九维状态置零。各条件的逐帧输出、PDMS3
和差值在相应输出目录。归因默认每种 GT 运动类别选 6 帧，回放从场景起点到目标帧的历史。
`--all-valid` 可改为对完整 3s 未来的每一帧归因。每个轴输出相对热图和 `--raw-vmax 0.001` 的固定线性色标原始幅值图，标题含原始 q99/max。
`summary.json` 保存逐帧及聚合的相关性、20 次随机 5% 删除对照和 Ego/BEV 能量。
能量定义为对每个 waypoint 的 `sum((Input×Grad)^2)` 再取时距均值；另除以各自元素数比较。
LOO 指六次“当前帧单相机替换为黑图”，此前历史保持 clean，最后对六张归因图取均值。
相关性反映局部梯度结构；不能用相对色阶证明视觉语义或因果重要性。
轨迹只做 LiDAR ego → CAM_FRONT ego 刚体变换，不叠加 `lidar2ego_translation`。
各例核验 pred/GT 同起点及独立齐次变换残差 <1e-6 m；静止例另断言起点距 CAM_FRONT 原点
<0.05 m。运动例保留真实的约 35 ms 位姿时差，不把该物理位移当作错误或人为归零。

## NAVSIM v1.1

| 实现文件 | 职责 |
|---|---|
| [build_index.py](navsim/build_index.py)、[data.py](navsim/data.py)、[audit_inputs.py](navsim/audit_inputs.py) | 共享建库、官方 SceneLoader、后轴标签、train/val 索引、32 张图的标定与文件审计 |
| [navsim_planner.py](../mmdet3d/models/navsim_planner.py) | 视觉 EMA 加载、逐帧 LSS、四帧 BEV 融合、command/status 与 8 点 SE2 损失 |
| [训练配置](../configs/navsim/bev_planner.json)、[train.py](navsim/train.py) | 全量训练、DDP、累积、EMA 验证与 checkpoint |
| [agent.py](navsim/agent.py)、[evaluate.py](navsim/evaluate.py) | AgentInput、官方 metric cache/PDMS、CSV token 完整性检查 |
| [navsim-env.sh](navsim-env.sh)、[setup.sh](navsim/setup.sh)、[requirements-ppu.txt](navsim/requirements-ppu.txt)、[prepare_runtime.py](navsim/prepare_runtime.py) | PPU 依赖隔离、固定版本源码、地图只读连接与入口检查 |

训练和原版 PDMS 采用 v1.1 官方 navtrain/navtest。单阶段 EPDMS 使用下文独立的 v2 运行目录和缓存。nuPlan v1.2、官方过滤器和 PDM 源码位于独立的项目运行目录。
在新的同型 PPU 项目环境按以下顺序准备。现有服务器已生成的索引可直接使用。

```bash
cd /ada/yjy/DirectE2E
bash env/navsim/setup.sh
source env/navsim-env.sh
python -m env.navsim.build_index --index work_dirs/navsim/navtrain.sqlite
```

共享建库要求父目录对 `yjy_shared` 有读写和进入权限。新入口在私有临时目录调用
V4 和 V5-D 锁定的 `data.py`，校验完成后以 `yjy_shared 0660` 原子发布，拒绝覆盖已有索引。
直接调用旧的 `env.navsim.data` 仍会生成 `0600` 文件。权限回归用
`/usr/bin/python3 -B -m unittest env.tests.test_shared_permissions`。

索引逐日志调用 SceneLoader，要求 train/val 的并集覆盖官方全部 token，且两侧日志互斥。
服务器完整索引含 85,109 个训练样本与 18,179 个验证样本。
它保存后轴局部坐标标签和四帧相机元数据。加载样本时从原始路径读取 32 张 RGB 图，
按每相机畸变、裁剪后的内参和真实刚体外参建立 LSS 投影。地图锁、依赖与缓存均使用项目内路径。
数据定义见 [NAVSIM v1.1 splits](https://github.com/autonomousvision/navsim/blob/v1.1/docs/splits.md)。

在服务器的项目根目录执行全量训练：

```bash
source env/navsim-env.sh
EMA=work_dirs/bevplanner_b/ppu4_bs32_seed0_20261204_2118/iter_10548_ema.pth
CUDA_VISIBLE_DEVICES=4,5,6,7 python -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m env.navsim.train --config configs/navsim/bev_planner.json --index work_dirs/navsim/navtrain.sqlite \
  --visual-ema "$EMA" --out work_dirs/navsim/train
```

独立配置设为 8 个完整 epoch、每卡 2 个样本、四卡累积 4 次、有效 batch 32、seed 0。
输入使用 4 workers/rank、prefetch_factor=2；rectification 的 LRU 容量为 512，
按图像尺寸、内参与畸变参数的精确值复用，训练与 Agent 共用同一函数。
缓存/并发调整前后 8 个真实样本、256 张图的映射、内参与全部输入张量逐元素相同。
四卡 DistributedSampler 每个训练 epoch 补齐 3 条记录，产生 2,660 次更新，末次使用 24 条。
验证分片不补齐，每个 epoch 用 EMA 验证独立 val 的全部样本，逐样本归并 loss、ADE 和 FDE，保存 raw、EMA、
优化器、epoch、步数和日志。训练目标为 8 点位置 L1 加环绕到 ±π 的 heading 绝对误差。
优化器为 AdamW，backbone LR 1e-5，其余模块 1e-4，1000 步 warmup 后 cosine 衰减。
同一命令用 `--resume work_dirs/navsim/train/epoch_N.pth` 替换 `--visual-ema "$EMA"` 即可从 epoch 边界恢复。
选择 `--smoke` 时使用独立输出目录；该选项缩短训练与验证，并在 checkpoint 中标记。
Checkpoint 同时保存 resolved visual config（含 mean/std/input_size/grid_config、实际视觉模块与
共享预处理规格）及其 SHA256；Agent 与 resume 均在加载权重前核对。缺少绑定的旧 checkpoint
不能静默通过新 Agent。精度开关在配置与运行日志中显式记录，Agent 沿用 checkpoint 配置。

正式配置吞吐验证使用同一条四卡命令，将输出改为独立目录并追加 `--benchmark-updates 200`。
它仍使用完整 train index、正式学习率日程和有效 batch 32，在第 200 个 optimizer update 后停止，
随后测量 20 个验证 batch，不生成训练 checkpoint。`metrics.jsonl` 逐 update 记录各 rank 最大的
`data_time`/`iter_time`，`benchmark.json` 排除前 10 次 warmup 后报告吞吐，并外推 21,280 次更新
和八次全 val 的耗时；估计不含 checkpoint I/O。最终实测数值与启动条件见 [STATUS](../memory/STATUS.md)。

轻量闭环采用相同四卡命令、独立输出目录、追加 `--stop-after-updates 1000`，
保持完整 8 epoch LR 日程但仅执行 1,000 次更新。每 100 步汇总所有 rank 的样本平均 loss，
每步检查 loss/梯度有限；停止后完整 EMA val，`step_1000.pth` 同时含 raw、EMA 和优化器。
中途 checkpoint 标记 partial_epoch、禁止 epoch-boundary resume；不当作完整 epoch。

用官方 navtest metric cache 和训练 checkpoint 运行评分：

```bash
source env/navsim-env.sh
python -m env.navsim.evaluate cache --cache-dir work_dirs/navsim/metric_cache --workers 8
CUDA_VISIBLE_DEVICES=4 python -m env.navsim.evaluate score --cache-dir work_dirs/navsim/metric_cache \
  --checkpoint work_dirs/navsim/light_acceptance/train/step_1000.pth --weights ema \
  --balanced-subset --out eval_results/navsim/light_acceptance
```

缓存目录按官方 split 分隔；全量缓存独立于模型，构建通过后应直接复用，
无需每版重建。`--balanced-subset` 固定选每个官方 log 的中部 token，保存 136 条
log/token 和原始预测轨迹；官方 CSV 的每个 token、valid 和子项均值均须核对。
该选项是子集抽测而非全量 navtest 正式成绩。

既有单 token PDM smoke 的 score=0，权重来自仅 6/4 个训练/验证样本的 smoke；该结果只证明官方评分链路可运行，不是模型性能证据。

## NAVSIM v2 单阶段 navtest EPDMS

此节在服务器项目根目录执行。使用 [NAVSIM 源码 0a380a9](https://github.com/autonomousvision/navsim/tree/0a380a9063d7162ec93d0f51e9990ebac585f720)
的 `navsim/` 和 LICENSE。源码压缩包 SHA256 为
`3355be7bcb321224f07a957d90c27eb6ae2d5789e096c9eb7be608a566aab5fd`，
解包目录为 `work_dirs/navsim_runtime/navsim-0a380a9/`。沿用项目 nuPlan 和依赖，不安装新 Torch。
在独立 shell 中移除 v1.1 的导入路径，指定新缓存与输出目录。不要替换训练环境中的官方源码。

```bash
source env/navsim-env.sh
export PYTHONPATH="${PYTHONPATH//:$NAVSIM_DEVKIT_ROOT:/:}"
export NAVSIM_DEVKIT_ROOT="$NAVSIM_RUNTIME/navsim-0a380a9"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
export NAVSIM_EXP_ROOT="$DIRECTE2E_ROOT/work_dirs/navsim/epdms_navtest"
cache_dir="$NAVSIM_EXP_ROOT/metric_cache"
out_dir=eval_results/e2e/navsim_epdms_navtest
input_spec="$out_dir/inputs.json"
```

`inputs.json` 显式指定已完成训练的配置、权重、校验值、历史导出和候选表。更换输入时另选输出目录。
仅首次建 v2 缓存时执行第一条命令，缓存的 `probe.json` 通过后即可与评分并行。每个缓存目录和评分目录分别只启一个写入进程。

```bash
nice -n 8 python -u -m env.e2e.navsim_epdms_cache --cache "$cache_dir" --workers 32
python -m env.e2e.navsim_epdms_inputs --inputs "$input_spec" --out "$out_dir"
nice -n 13 python -u -m env.e2e.navsim_epdms --cache "$cache_dir" \
  --predictions "$out_dir/predictions.npz" --out "$out_dir" --workers 34
python -m env.e2e.navsim_epdms_reference --cache "$cache_dir" \
  --out "$out_dir" --work "$NAVSIM_EXP_ROOT/reference"
python -m env.e2e.summarize_navsim_epdms --out "$out_dir" --cache "$cache_dir" --devkit "$NAVSIM_DEVKIT_ROOT"
```

缓存使用官方 `MetricCacheProcessor`，按源文件、地图、标注、采样和分片哈希核验。单阶段评分采用默认
`non_reactive`，逐预测调用官方 `pdm_score`，合并分片后按完整日志计算相邻帧舒适度并调用 `compute_final_scores`。
保留原 v1.1 PDMS 作为配对参考。验收读取 `metric_cache/completed.json`、输出目录的 `verified.json`、逐帧 CSV 和 `summary.json`。
仅汇总时需要 Python 3.11+ 和 NumPy，可以在本地提供同版本源码与缓存清单复核，无需传输地图或模拟器缓存载荷。
本地 `--devkit` 指向解包后的源码根目录，`--cache` 需要 `identity.json`、`plan.json` 和 `completed.json`。
同级 `reference/verified.json` 存在时额外核对四对跨分片帧。加
`--figure figure/e2e/navsim_epdms_navtest/paired.png` 绘制配对区间和失分构成，需要 Matplotlib 和中文字体。

### V4 第 8 轮单阶段 EPDMS

沿用上面的 v2 CPU 环境、`cache_dir` 与历史六组目录 `out_dir`。第 8 轮使用默认选轨，
从原有四份 rank 导出中提取 v1.1 实际提交的 12,146 条轨迹。只读旧权重记录、候选和评分缓存。
仅首次在空的目标目录执行 `--freeze-epoch 8`，后续从已有 `predictions.npz` 恢复评分。

```bash
valroot=eval_results/e2e/navsim_v4_kinematic
v4out="$valroot/navtest/epdms_epoch_8"
python -m env.e2e.summarize_v4_navtest --val "$valroot/official_summary.json" \
  --baseline "$out_dir" --out "$v4out" --freeze-epoch 8
nice -n 13 python -u -m env.e2e.navsim_epdms --cache "$cache_dir" \
  --predictions "$v4out/predictions.npz" --out "$v4out" --workers 32
python -m env.e2e.navsim_epdms_reference --cache "$cache_dir" --out "$v4out" --work "$v4out/reference"
python -m env.e2e.summarize_v4_navtest --val "$valroot/official_summary.json" \
  --baseline "$out_dir" --out "$v4out"
```

本地在项目根目录运行 `python -m env.e2e.plot_v4_navtest`，需要上述汇总、七组逐帧 CSV、
第 8 轮 v1.1 的 `top1.csv`、NumPy、Matplotlib 和中文字体。输出速度分层、零分切换和失分分解
到 `epdms_epoch_8/diagnostics.json`，图件在 `figure/e2e/navsim_epdms_navtest/v4_comparison.png`。

## NAVSIM V4 P1 单边进度评分

新任务用 [V4.1 P1](../configs/e2e/navsim_v4.1p1.json)，通过[共用入口](#navsim-v41-独立-gt)选择 `p`。以下仅用于读取旧 P1 冻结候选。

- 完整 EMA 验证写 `eval_results/e2e/navsim_v4p1/epoch_<轮>/`。读已保存候选重排时使用 `--inference` 和 `--weights`，无需更改训练配置或重训。以下示例使用 P0 的 H 温度 2、加权模仿差限幅 0.4。仅温度档改用 `T_im`，Top-K 标准化档同时指定 `im_topk` 为 16 或 64、`im_clip` 为正数。未限幅时 `im_clip` 为 null。

```bash
source env/navsim-env.sh
export CUDA_VISIBLE_DEVICES='' LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
python -m env.e2e.v4p1_eval --epoch 8 --weights 0 .05 .1 .2 .4 .8 \
  --inference '{"T_hw":2,"im_clip":0.4}' --out eval_results/e2e/navsim_v4p1/epoch_8/scan.json
```

本次 B1 在训练进程外运行 `env.e2e.p1_watch`，CPU 环境同上。使用 `--pid <torchrun进程号> --start <该进程的/proc/stat第22字段>` 只做身份和评分自测，追加 `--enable` 才启用监控。验证点按配置顺序比较，连续两次严格下降触发，持平或回升清零。逐帧分数保存在工作目录 `watch/epoch_<轮>.npz`。触发后保留原始退出码和独立早停回执，不伪造 12 轮完成标记。原 `--official` 全池重排入口仍校验 12 轮完训，早停后不能直接使用该选项。

本次用户指定停训的旧 GT Ep8 使用同一 CPU 环境。服务器工作目录 `work_dirs/e2e/navsim_v4p1/ep8_source/` 保留原 V4 配置、P1 训练、运行时和测试文件，按发布哈希核对。`python -m env.e2e.p1_ep8` 仅适用这次停训记录，已完成，不覆盖已有评分。复算统计用 `python -m env.e2e.p1_ep8_summary`，读取 `eval_results/e2e/navsim_v4p1/epoch_8/paired/scores.npz` 和 P0 折分，输出同目录 `summary.json`。

默认输出全量、静止与行驶分切的几何及校准诊断。正式完训后单独加 `--official` 并指定新输出文件，按原 V4 的 v1.1 缓存算全候选 PDMS 或校验并复用同轮结果。全量评分只在正式评测获准时执行。

## NAVSIM V5-B 视角壳查询

在服务器项目根目录执行。复用已核验的教师权重、Apple 源码与独立 timm 包，保持原厂 Torch。
PyTorch 回归不依赖 ONNX。所有输出都在 V5-B 独立目录内。以下是 `4df356e` 的门禁命令，
当前工作目录已有通过的证据，不重复启动。

```bash
cd /ada/yjy/DirectE2E
cfg=configs/e2e/navsim_v5b_shell.json
ckpt=work_dirs/e2e/navsim_v4_kinematic/train/epoch_8.pth
out=work_dirs/e2e/navsim_v5b_shell
bash env/e2e/v5b_run.sh units "$cfg" "$ckpt"
bash env/e2e/v5b_run.sh gate "$cfg" "$ckpt"
```

`units` 在 CPU 上执行 `python -B -m env.e2e.test_v5b -v`，检查原始日志中的标定及
真实双教师离线和在线一致性。成功后 `units.json` 绑定测试和被测源码。
`gate` 经设备守卫启用物理 4–7，按 V4 首轮前 100 个全局 batch 生成 3,200 帧缓存，
各卡从缓存独立复读并核对同批次在线提取。每帧 NPZ 和校验和由 token 与 split 索引。
先查 `stage`、`units.exit`、`gate_cache.exit`、`gate.exit` 和同名日志。
门禁证据在 `gate/{release.json,iterations.jsonl,rank_*.json,summary.json,tb/}`。
保留失败证据，不覆盖门禁记录。不要在运行中修改哈希绑定的配置、源码及输入。

Stage 3 已获批。在本地干净 Git 版本运行 `bash env/e2e/v5b_run.sh seal "$cfg" "$ckpt"`，
对照门禁提交核实教师提取、训练数学和全部源文件，生成 `$out/stage3.json`。把该文件与变更的
V5-B 工程代码同步到服务器相同路径。门禁版本、单测和缓存清单保持原始哈希。
以下命令每项只运行一次，前一项成功才继续。已有对应证明文件则先核验，避免重启已有作业。

```bash
bash env/e2e/v5b_run.sh batch_probe "$cfg" "$ckpt"
bash env/e2e/v5b_run.sh benchmark "$cfg" "$ckpt"
nohup setsid bash env/e2e/v5b_run.sh full "$cfg" "$ckpt" </dev/null >>"$out/pipeline.log" 2>&1 &
```

`val_probe.json` 记录每卡 64 帧在两组权重下的批量对照。验证副本仅对 13 个敏感线性层保留
8 帧的矩阵形状。缓存压测用 160 帧，每进程一批 4 帧，按卡合并同时段 PPU 内核区间。
`cache/benchmark.json` 记录每卡并发数选择、实测数据和帧清单。正式缓存复用门禁的 3,200 帧和
压测的 160 帧。每个生产进程先回放 4 帧对照门禁。每帧采用无压缩 NPZ，独立线程异步写入。
`cache/verified.json` 记录完整目录、token 和 103,288 份 SHA256 的统一核验。随后训练读取仅验
token、NPZ 完整性、形状和类型。训练与验证 DataLoader 分别用 8 和 6 个常驻 worker。

`full` 在一个 `launch.lock` 下完成全量缓存、校验和训练，训练成功后自动调用
`v5b_accept.sh` 验收。任一环节失败停止。查看 `pipeline.pid`、`pipeline.log`、`stage`、
`accept.stage`、各环节日志和退出码。TensorBoard 在 `cache/tb`、`train/tb`。正式训练
重新加载 V4 第 8 轮 EMA，门禁优化步不带入训练。
每轮全 val 保存 64 条 FP16 候选和打分，同时保存原始 FP32 选中轨迹与整数索引，避免压缩引入并列后重选。
权重按 PyTorch checkpoint 保存为 `train/best.ckpt` 与 `train/last.ckpt`。
已有完整轮末 checkpoint 且训练中断时，用 `bash env/e2e/v5b_run.sh resume "$cfg" "$ckpt"`
从上个完整轮末恢复 raw、EMA、AdamW 与选轮状态。验收先重算最佳权重及已有输出的哈希，
再导出 navtest、计算官方 PDMS 与单阶段 EPDMS、复算全候选 Oracle 并配对 V4 切片。
验证 Oracle 默认覆盖最佳轮和已完成的第 6、8、10、12 轮。结果位于
`eval_results/e2e/navsim_v5b_shell/{oracle.json,epoch_*/,navtest/}`。

## NAVSIM V5-A 八摄线性 3D-RoPE

配置为 `configs/e2e/navsim_v5a_ego3d.json`，当前任务在服务器
`work_dirs/e2e/navsim_v5a_ego3d/eight_cam/` 下。先读 `stage`、`*.exit` 和
`full_cache.log` 或 `train.log`。已有任务时不重复启动。只在现有环境下运行，禁止替换原厂 Torch。

- [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)
  和 [Depth Pro 2-S](https://huggingface.co/apple/DepthPro2-S) 均用各仓库的 `model.safetensors`。
  按配置改名存入 `ckpts/v5a/`，加载前核验 SHA256。冻结教师使用离线模式。
- [Apple 代码](https://github.com/apple-aiml-research/ml-depth-pro-2) 的
  `src/depth_pro_2` 与许可证保存在项目 `temp/v5a/ml-depth-pro-2-main/`。
  归档 SHA256 为 `b028a97a425537cdaf45dee83bd6ef9fb897bec447e7833583d90db77bfc0e77`。
  仅缓存进程优先加载 `work_dirs/v5a_runtime/packages/` 中独立解包的
  timm 1.0.27、pillow-heif 1.1.1。其余复用原 NAVSIM 环境。
- 原图 1080×1920 校正后逐相机传入真实 fx。Depth Pro 2 用 BF16 自混合精度，
  以互不重叠的整像素块按 25% 分位数汇聚光轴深度，正无穷对应无限远，屏蔽超距。
  DINOv3 用 448×784 的归一化图像，剔除 5 个前缀，平均汇聚 patch。
  八路顺序严格复用 `env/navsim/data.py`。每个 NPZ 含 [3584,384] 与 [3584,3] FP16 及
  [3584] 布尔掩码。八摄通用深度范围 0.5–150 m，自车 z ≤4.5 m，按原位置保留。
  全量 103,288 帧未压缩约 267 GiB。按 token、split、索引、代码、教师、文件校验和检查身份。

从空工作目录复跑时，按下列顺序分阶段执行，先核查抽样和门禁，勿覆盖已有证据。

```bash
cd /ada/yjy/DirectE2E
cfg=configs/e2e/navsim_v5a_ego3d.json
ckpt=work_dirs/e2e/navsim_v4_kinematic/train/epoch_8.pth
out=work_dirs/e2e/navsim_v5a_ego3d/eight_cam
mkdir -p "$out"
ddp=(bash env/navsim/launch_v2a.sh -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 -m)
"${ddp[@]}" env.e2e.build_ego3d_cache --config "$cfg" --stage sample > "$out/sample.log" 2>&1
( source env/navsim-env.sh
  export CUDA_VISIBLE_DEVICES="" LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
  python -m env.e2e.test_v5a -v )
( "${ddp[@]}" env.e2e.v5a_train --config "$cfg" --ckpt "$ckpt" --stage gate
  echo "$?" > "$out/gate.exit" ) > "$out/gate.log" 2>&1
nohup bash env/e2e/v5a_run.sh "$cfg" "$ckpt" > "$out/pipeline.log" 2>&1 < /dev/null &
launcher=$!
```

`gate/summary.json`、`gate/iterations.jsonl` 及 `gate/release.json` 为放行证据。
全缓存和训练都会重新核对门禁及文件身份。全量缓存通过后才从 V4 第 8 轮 EMA 重建模型，
不沿用 100 步参数。固定 4×8、seed 0、AdamW、初始目标学习率 1e−4、1000 步预热、
余弦退火、裁剪 35、EMA 0.999，最多 12 轮。每轮在 18,179 帧 val 上导出 EMA 选轨，
CPU 24 worker 用官方 v1.1 PDMS 评分。训练和门禁各自的 `tb/` 由项目 TensorBoard 收录。
正式训练在 `train/` 写入 `iterations.jsonl`、`val/epoch_*/scores.npz`、`curve.json`、
`best.ckpt` 和结束时的 `completed.json`。分数按 0–1，未舍入 PDMS 严格低于上轮计一次下降，
持平或回升清零。连降三次即停，上限 12 轮。刷新历史最高分立即原子替换最佳 EMA。

在前述启动器已获得 `launch.lock` 后，可单独排队一次训后验收。运行前确认没有同一验收任务。
传入持锁的 `bash env/e2e/v5a_run.sh` 自身 PID，已结束时省略最后的 PID 参数。
验收脚本用 pidfd 等待进程退出，再非阻塞获取文件锁，避免 PolarFS 长等待报错。
它检查缓存、训练的退出码与完整曲线，仅接受与验证最佳分匹配的权重。
训练或检查失败即停止，验收入口不会重新启动训练。

本轮曾在 DDP 启动后追加一次早停指令。仅当运行目录 `train/stop_if_epoch_drops.json` 存在，
其目标轮、前一轮未舍入分数与此前最佳权重 SHA256 都匹配且该轮下降时，独立 CPU 验证进程
才会在完整评分后记录真实曲线、TensorBoard 与 `user_requested_epoch_drop`，以状态 90
通知已加载旧规则的父进程停止。此时 torchrun 将返回非零，保留原始退出码。
验收须核对该特定停止记录、逐步日志数量、曲线和最佳权重，其他非零退出不放行。
若该轮未下降则没有停止效果。全新复跑不复制运行目录内的一次性指令。

```bash
testout=eval_results/e2e/navsim_v5a_ego3d/eight_cam/navtest
nohup bash env/e2e/v5a_accept.sh "$cfg" "$out/train/best.ckpt" "$testout" "$launcher" \
  > "$out/accept.log" 2>&1 < /dev/null &
echo "$!" > "$out/accept.pid"
```

查看 `accept.stage`、`accept.log` 和最终的 `accept.exit`。四卡预检从最佳权重重放 32 帧 val，
要求选中轨迹与训练期同批导出逐坐标相等。测试阶段继续保留两路教师和上文的独立依赖。
对官方 navtest 当前帧八摄在线提取 token，正常轨迹只导出一次，v1.1 与 v2 复用相同选轨。
同时在各自三维标注框内，分别移除最近前车和邻道障碍物有效 patch，另只将同位置 DINO 特征
清零作几何不变的对照。邻道按前方 40 m 内、横向绝对值 (2, 5.5] m 的走廊近似。
v1.1 对正常和移除后轨迹评分；v2 仅对正常轨迹评分并做跨分片官方 Agent 复核。
`summary.json` 的 `paired` 部分用百分制，差值以百分点计，按日志配对重采样 5,000 次。
`occlusion` 仅汇总各自命中帧，`xy` 与 `fde` 为选中轨迹平均和末点位移（米），
`fixed_xy` 保持原选中索引，`collision` 为固定原 64 条候选后碰撞安全概率的平均绝对变化。

已完成验证的轮次可在 v1.1 的 CPU 环境下运行
`python -m env.e2e.v5a_compare_val --config "$cfg" --epoch 7 --out eval_results/e2e/navsim_v5a_ego3d/eight_cam/val`。
只读 V4 第 8 轮默认选轨、选中分项和对应 V5-A 验证导出，按 token 对齐复算轨迹误差、失分和按日志配对区间。

## NAVSIM V2-A

独立配置为 `configs/navsim/bev_planner_v2a.json`。新增入口与 v1 分开，
`env.navsim.train` 按配置中的 `arch_version` 路由；官方 Agent 按 checkpoint 路由，
V2-A 推理模型不实例化辅助头。训练从 nuImages 318 项 backbone 初始化；不能使用旧 BEV EMA。
状态与授权边界见 memory/STATUS.md：用户已授权后台完整训练，只跟踪前 100 updates。
官方 PDM、配对诊断与冻结探针需用户在训练结束后另行通知，训练入口不会自动执行。

V2-A 设备任务一律由 `bash env/navsim/launch_v2a.sh` 启动。它锁定物理 4–7，
通过项目级预加载库拒绝打开前四卡节点，并在设备分配前核验实际节点。当前厂商管理
接口返回错误的 0 卡计数，进程内回退到原生 CUDA 计数；不修改安装的 Torch/SDK。
CPU 缓存任务先在项目根目录 `source env/navsim-env.sh`。
分布式统一使用项目 `python -m torch.distributed.run`，不要使用指向系统 Python 的裸 `torchrun`。
缓存只读取官方图像元数据/标注/地图，不读取 LiDAR 点云；训练只读取只读缓存，不在线解析地图/追踪表。

```bash
python -m env.navsim.build_v2a_cache --index work_dirs/navsim/navtrain.sqlite --out work_dirs/navsim/v2a/cache --workers 24
python -m env.navsim.verify_v2a_cache --device cpu --cache work_dirs/navsim/v2a/cache --out work_dirs/navsim/v2a/cache_audit
python -m env.navsim.plot_v2a_cache --index work_dirs/navsim/navtrain.sqlite --cache work_dirs/navsim/v2a/cache --out figure/navsim_v2a --evidence work_dirs/navsim/v2a/gate2
bash env/navsim/launch_v2a.sh -m torch.distributed.run --standalone --nproc_per_node=4 -m env.navsim.train --config configs/navsim/bev_planner_v2a.json --index work_dirs/navsim/navtrain.sqlite --cache work_dirs/navsim/v2a/cache --nuimages ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth --out work_dirs/navsim/v2a/benchmark --gate benchmark
```

缓存逐 log 提交，完整 manifest 生成前全量训练入口拒绝读取。几何/筛选源码变化时禁止静默
复用不同身份缓存；生成时源码 tar 与 identity 一并保留。百步门禁初始权重为 0.5/1.0，
只在第 100 步测一次三路梯度并求满足 BEV/backbone 两处区间的共同权重；无共同区间时失败。
`env.navsim.summarize_v2a_benchmark --run RUN --config CONFIG --lock-weights` 验证后锁定，拒绝二次校准。
百步门禁完成后，用户明确指定正式训练 `w_det=0.9418537298`、`w_seg=10.0`。
原校准建议 44.9385714452 保留在门禁证据，不能再运行校准覆盖人工设定。
数值和证据边界见 `work_dirs/navsim/v2a/benchmark/benchmark_verified.json` 与 memory/STATUS.md。
使用 `bash env/navsim/start_v2a_training.sh work_dirs/navsim/v2a/full_train COMMIT_SHA` 脱离启动，
保存 `launcher.pid`、`train.log`、`source_commit.txt`；仅启动 `--full` 的完整 8 epoch，
不支持中途恢复/重置 EMA。rank 0 SummaryWriter 的 `<work_dir>/tb` 使用 flush_secs=30，
每 20 updates 写全有效 batch/DDP 平均的 loss_total、8 个分项、裁剪前梯度范数、总路程比、
head/backbone LR 与有限性，每 epoch 写完整 val 指标。所有 rank 在反向前同步非有限检测，
NaN/Inf 立即写 stop_status.json、health/is_finite=0 后共同退出。从 Epoch 2 末起 val 总路程
比 <0.60 停止；原中后期训练 100-update 总路程窗口止损继续保留。每 epoch 保存 raw/EMA/optimizer
及完整 val 指标。全量官方评分继续用 `env.navsim.evaluate score`；Final EMA 真感知诊断用
`bash env/navsim/launch_v2a.sh -m env.navsim.diagnose_v2a --checkpoint CHECKPOINT --index INDEX --cache CACHE --out OUT --probe`。
评分入口支持 `--shard-count` / `--shard-index` 按排序后的 navtest token 确定性分片，
`--device cuda:N` 指定受保护的逻辑设备，`--scoring-mode expected_pdms|calibrated_pdms|legacy` 选择 V2-A
推理选轨公式（默认零拟合 `expected_pdms` = 0.8863，`calibrated_pdms` 为探索性对照 0.8900 / OOF 0.8880，`legacy` 精确复现原始 0.8737）；`--save-raw-head` 额外保存三层全部 64 条提案的
位移、轨迹、航向向量，以及安全和模仿 logits、选轨分数、选中索引与最终轨迹。
每个 `raw_head.npyseq` 是顺序连接的 float32 NPY 数组；`raw_head_schema.json` 标明字段切片，
`raw_head_tokens.json` 标明同序 token。评分入口核验覆盖、有效性、轨迹与 raw 对应后才写索引。
已有全量 raw 落盘时，可用纯 CPU 入口
`CUDA_VISIBLE_DEVICES="" python -m env.navsim.rescore_pdms_raw --raw-root RAW_ROOT --cache-dir CACHE_DIR --scoring-mode expected_pdms --out OUT`
复用同一 `score_proposals` 函数与官方 `pdm_score` 复算全部 12146 token（无需重新前向主干）。
纯 DirectE2E（零检测/分割头 + 6 维 DDC 监督 + `detach_history`）NAVSIM 配置为 `configs/e2e/navsim_base.json`，可先用
`CUDA_VISIBLE_DEVICES="" python -m env.navsim.build_v2a_cache --index work_dirs/navsim/navtrain.sqlite --out work_dirs/navsim/v2a/cache --workers 24 --lane-dir-only`
在既有 103,288 帧缓存上增量补写 `lane_dir.npy`（无需重算 `sdf`/`future_boxes`/`pseudo`），再用
`bash env/navsim/start_v2a_training.sh work_dirs/e2e/navsim_run1 COMMIT_SHA configs/e2e/navsim_base.json work_dirs/navsim/v2a/cache`
启动（目前 6 维 DDC、无辅助头与 `detach_history` 路径尚未在服务器实测）。
四份输出位于同一根目录下的 `shard_0` 至 `shard_3` 时，可用
`bash env/navsim/launch_v2a.sh -m env.navsim.merge_pdms_shards --root ROOT --shards 4`
验证身份、覆盖和逐行均值并合并，同时保留原分片与 raw 文件。原始轨迹与 token 的关联依赖官方
sequential worker 按顺序调用 Agent 和返回全部有效评分；若有失败，入口拒绝输出关联索引。
在 NAVSIM 环境中运行 `python env/navsim/audit_pdms_raw.py --root ROOT --expected 12146 --shards 4`
可独立复算 v1.1 默认评分公式并逐帧检查 raw 选中候选与已评分轨迹；该审计针对进度/TTC/舒适
权重 5/5/2、方向合规权重 0 的评分配置。
冻结探针沿用 1×1/514 参数、Adam 1e-3、BCE、两轮全 train 的协议；NAVSIM 与旧 nuScenes 的
0.1019% 是不同数据集上的参照，不能表述为控制变量完全一致的因果对照。

### navtrain 官方 metric cache 与冻结候选资产

模型无关官方缓存根为 `work_dirs/navsim/metric_cache_navtrain/`：102,219条新PKL，
`metadata/metric_cache.csv`供官方`MetricCacheLoader`读取全部103,288帧；其中旧1,069帧仅引用
`work_dirs/e2e/navsim_depth_scorer/metric_cache_val/`的绝对路径，不移动或覆盖。
`token_index.json`记录split、log、path、SHA，`identity.json`绑定数据集/地图/官方源码，均不绑定模型权重。
索引的登记及官方加载验收记录在`registration.json`。换主干可直接使用同一缓存；迁移项目路径时须重建绝对路径索引。

在服务器项目环境中，`MetricCacheLoader(Path('work_dirs/navsim/metric_cache_navtrain'))`
加载此统一索引。需要重建索引时使用`python -m env.navsim.index_metric_cache --help`，
只接受已通过覆盖和SHA审计的产物，不触发缓存重算。

depth专属候选/标签位于`work_dirs/e2e/navsim_depth_listwise_scorer/{raw,all64}/{train,val}/`，
每256token一片；train333片、val72片。七列固定`[NC,DAC,EP,TTC,Comfort,DDC,PDMS]`，并保存ADE和原生选轨。
原始导出使用物理4–7护栏、确定性TF32、每rank batch2；输入/输出SHA绑定见`manifests_v3/`与
`eval_results/e2e/navsim_depth_listwise_scorer/{train,val}_audit.json`。
`stage1_status.json`及`stage1_delivery.json`为最终交付入口；`full_run.json`是启动时来源记录。
Stage 1完成后停门，Stage 2必须得到用户明确批准；结果见[实验报告](../reports/NAVSIM_DEPTH_LISTWISE_SCORER.md)。

## nuScenes DirectE2E（`configs/e2e/nuscenes_base.json`）

独立于 `configs/bev_planner.py` 与 `configs/bev_next/` 的纯规划 nuScenes base 配置（**零目标检测、零语义分割辅助头与监督**，6 维安全质量头含显式 DDC 顺行监督，默认零拟合 `expected_pdms` 选轨），
直接复用已验证规划主干与规划头模块，脚本位于 `env/e2e/`；`env/e2e/launch.sh` 复用物理 PPU 4–7 预加载保护。
（注：新增 `lane_dir.npy` / 6 维 DDC 监督与默认 `expected_pdms` 切换仅完成本地静态检查，尚未同步服务器测试。）

```bash
# 1. 构建全量 nuScenes 离线监督缓存（纯 CPU，一次性）
cd /ada/yjy/DirectE2E && source env/ppu-env.sh
CUDA_VISIBLE_DEVICES="" python -m env.e2e.build_nuscenes_cache \
  --data-root data/nuscenes --out work_dirs/e2e/nuscenes_cache --workers 24

# 2. 最小单卡物理 PPU 4 验证（可选）
bash env/e2e/launch.sh -m env.e2e.smoke_verify \
  --config configs/e2e/nuscenes_base.json --data-root data/nuscenes \
  --nuimages ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth \
  --out work_dirs/e2e/smoke_verify

# 3. 正式四卡训练（物理 PPU 4,5,6,7，12 epoch，global BS=32；后台脱离启动）
bash env/e2e/start_train.sh work_dirs/e2e/nuscenes_v2a_run1 work_dirs/e2e/nuscenes_cache configs/e2e/nuscenes_base.json
```

## nuScenes 上的 NAVSIM V4 迁移

`configs/e2e/nuscenes_v4_kinematic.json` 复用原模型和六相机数据管线。
服务器工作目录为 `work_dirs/e2e/nuscenes_v4_kinematic/`，结果目录为
`eval_results/e2e/nuscenes_v4_kinematic/`。已有输出只读。复跑时指定新的工作和结果目录。
已准备的 `aligned/` 含两个 split 的 CAN、命令、标注、位移参考点和文件校验记录。
下例的 `W`、`E` 由调用者指定。设备进程在根目录通过保护入口启动，核对物理 4–7 和 UUID。

```bash
set -euo pipefail
: "${W:?指定工作目录}" "${E:?指定结果目录}"
cfg=configs/e2e/nuscenes_v4_kinematic.json
ckpt=work_dirs/e2e/navsim_v4_kinematic/train/epoch_8.pth
ddp=(bash env/navsim/launch_v2a.sh -m torch.distributed.run --standalone --max_restarts=0 --nproc_per_node=4 -m)
common=(--config "$cfg" --inputs "$W/aligned")
(
  source env/navsim-env.sh
  export CUDA_VISIBLE_DEVICES="" LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
  for split in val train; do
    python -m env.e2e.nuscenes_v4_inputs --split "$split" --out "$W/aligned" \
      --data data/nuscenes --cache work_dirs/e2e/nuscenes_cache
  done
)
"${ddp[@]}" env.e2e.nuscenes_v4 "${common[@]}" --checkpoint "$ckpt" --reference --out "$E/direct"
```

在独立 CPU 子 shell 中，`P` 分别取 `$E/direct` 和 `$E/finetuned`。
服务器原 `env/e2e/score_nuscenes_native.py` 缺少 `--available-horizons`。
本次将仓库支持该选项的版本单独同步到工作目录 `scoring/`，SHA256 前缀为 `6ed77db2c623`。

```bash
(
  set -e
  source env/ppu-env.sh
  export CUDA_VISIBLE_DEVICES="" LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  scorer="$W/scoring/score_nuscenes_native.py"
  summary=(python -m env.e2e.nuscenes_v4_summary --predictions "$P" --inputs "$W/aligned")
  "${summary[@]}"
  pids=()
  for i in {0..11}; do
    python "$scorer" --predictions "$P" --rank "$i" --shards 12 --available-horizons &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  "${summary[@]}" --native-shards 12 --native-scorer "$scorer"
)
```

仅当 `direct/summary.json` 的完整 5,119 帧 Avg L2 ≥0.4 m 执行以下步骤。
两步检查与正式训练分别从相同的原始 EMA 初始化。正式训练按预设 3 轮执行，
末轮 EMA 使用训练集重算 BN 统计。完成后对 `$E/finetuned` 运行上面的 CPU 评分。

```bash
train_v4=("${ddp[@]}" env.e2e.train_nuscenes_v4 "${common[@]}" --checkpoint "$ckpt"
          --schedule configs/e2e/nuscenes_v4_finetune.json --direct "$E/direct")
"${train_v4[@]}" --smoke --out "$W/probe"
"${train_v4[@]}" --probe "$W/probe" --out "$W/train"
"${ddp[@]}" env.e2e.nuscenes_v4 "${common[@]}" --checkpoint "$W/train/epoch_3.pth" --out "$E/finetuned"
```

## Phase 0 只读核查

历史Phase 0核查不修改生产模型/管线/配置，无optimizer update；本轮不重复这些核查。复现时先`source env/ppu-env.sh`，
以下显式选择实际实验权重和输出；原始输出放`work_dirs`，投影图放`figure`。
`--out`用于独立诊断目录，重复运行同一审计会更新该目录的JSON/图；保留原始log以区分失败与最终通过。

```bash
python env/evaluation/phase0_baselines.py \
  --no-ego-run work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908 \
  --ego-run work_dirs/bevplanner_b/ppu4_bs32_seed0_20261204_2118 \
  --initializer ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth \
  --out work_dirs/phase0
CUDA_VISIBLE_DEVICES=4 python env/evaluation/phase0_audit.py \
  --config configs/bev_next/bev_planner.py \
  --checkpoint work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908/iter_10548_ema.pth \
  --out work_dirs/phase0/zero
CUDA_VISIBLE_DEVICES=4 python env/evaluation/phase0_depth.py \
  --config configs/bev_next/bev_planner.py \
  --checkpoint work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908/iter_10548_ema.pth \
  --out work_dirs/phase0/depth --figure figure/phase0_depth
CUDA_VISIBLE_DEVICES=5 python env/tests/phase0_geometry.py \
  --depth-audit work_dirs/phase0/depth/depth_audit.json \
  --out work_dirs/phase0/loss_tests.json
```

`phase0_audit.py --supplement-only`仅从已保存数组补算投影空洞差和曝光时差，不重新推理。
CPU float64/PPU float32合成损失函数仅在测试文件，未注册到训练；真实深度每配置使用2次train-mode
加4次eval-mode前后向，均不执行optimizer。训练预算核查读取原始展开配置、日志、checkpoint
optimizer step与EMA counter。报告和准入边界见[Phase 0报告](../reports/BEVPLANNER_SIMPLE_UPGRADE.md)。

带九维状态配置的梯度复核使用同一`phase0_depth.py`，将config换为
`configs/bev_next/bev_planner_ego_query.py`，checkpoint换为
`work_dirs/bevplanner_b/ppu4_bs32_seed0_20261204_2118/iter_10548_ema.pth`，
输出到`work_dirs/phase0/depth_ego_query`，其它样本、seed与精度不变。


## FB-BEV 无Ego多模态规划

新配置 `configs/bev_next/bev_planner_fb_mmp.py` 仅影响新模型。Step 1–5均已完成；完整结果见[独立验收报告](../reports/BEVPLANNER_FB_MMP_RESULTS.md)。
100步测得共享R=0.0403173，depth由0.2单次调整并锁定为0.5；原始门禁展开配置保留0.2。
训练与门禁共用 `env/train_mmp.py`，固定4×8、seed0、FP32/TF32、10548步学习率日程和基线EMA公式。
门禁4单卡两batch；门禁5正式四卡100步。梯度比使用共享img_backbone/img_neck，DDP测量先全rank平均梯度；
测量步使用no_sync后显式平均总梯度，普通步由DDP归约，避免多次梯度查询干扰reducer。

```bash
source env/ppu-env.sh
python env/preprocess/build_nuscenes_mmp_cache.py --anchors-only
CUDA_VISIBLE_DEVICES=4 python env/tests/mmp_gates.py 1
CUDA_VISIBLE_DEVICES=4 python env/tests/mmp_gates.py 2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python env/preprocess/build_nuscenes_mmp_cache.py
python env/tests/mmp_cache_gate.py
CUDA_VISIBLE_DEVICES=4 python env/train_mmp.py gate4 --out work_dirs/fb_mmp/gate4
CUDA_VISIBLE_DEVICES=4,5,6,7 python -m torch.distributed.run --standalone --nproc_per_node=4 \
  env/train_mmp.py gate5 --out work_dirs/fb_mmp/gate5
```

`--anchors-only`为门禁1构建真实初始化模型所需，不生成伪GT。缓存生成仅使用train，完成标记最后写入；
训练期只读缓存，不能在线查地图。门禁2按用户修正格心(30.25,5.25)，结果保存work_dirs/fb_mmp/gates。
图件只在忽略的figure/fb_mmp。实际进度与结果见STATUS及改造报告。


修复后的全流程已完成；原 run 目录保留证据，不再次覆盖运行。历史入口 `env.evaluation.run_mmp_step5` 将物理 0–3 硬编码到子进程，会覆盖外层遮罩；当前禁止运行，除非先将设备选择改为允许的物理卡并核验。

正式入口检查五门禁标记及锁定权重，固定10548更新，按879步保存raw/EMA；不从100步门禁权重续训。
100步曲线由 `env/evaluation/plot_mmp_gates.py --run-dir work_dirs/fb_mmp/gate5 --out figure/fb_mmp/gate5_losses.png` 生成。


修复后训练要求run父目录provenance/snapshot.json预先保存commit、源码tar与关键文件哈希。
训练结束后已自动完成完整配对推理、原生评分/固定切片/进度、24帧归因，以及两组冻结BEV探针。
`pipeline_status.json`为complete。结果曲线仅从已有数值生成：

```bash
python -m env.evaluation.plot_mmp_results --run work_dirs/fb_mmp/step5_fixed \
  --eval eval_results/fb_mmp/step5_fixed --out figure/fb_mmp/results
```

## 正式评测结果与场景分析

本机运行 `bash env/evaluation/start_evaluation.sh`，打开[场景分析](http://127.0.0.1:18761/research)。
已有结果按实验和 split 选择，直接读取相机、地图、轨迹与评分。页面没有模型推理入口。
[验证集推理](http://127.0.0.1:18761/?dataset=NAVSIM)中的 NAVSIM 记录和旧在线链接也进入共用回放页。核对权重、选轨和轨迹后复用匹配的正式记录；只有预测的任务按日志单独导入，碰撞标注为“回放复算”。[nuScenes](http://127.0.0.1:18761/) 保留原流程。

### 从指标找到案例

左栏选择主实验 A 和同协议对照 B、C，选预设或写 SQL 条件，按 Enter 查询。
选择或移除 B、C 会自动刷新评分列与叠图，保留当前命中帧、上下文帧和规划进度。“对照”勾选框只控制叠图。蓝、橙、紫分别为 A、B、C，绿色为专家。勾选“对照”时，“选轨”（实线）、“跟踪”（长虚线）、“Oracle”（点线）和“上帧规划”对所有模型同时生效。Oracle 取各模型已存 v1 PDMS 最高分候选，缺数据时图例标明。全候选、手动点选、碰撞和评测交通按当前分析模型显示。
“规划 4 秒”按 0.1 秒更新自车与评测交通。八路相机按真实时间戳选最近的 2 Hz 实拍帧，显示相对时间与 token，不插帧。画面来自日志中的人驾车辆，不能当作模型偏离人驾路线后的视角。没有对应实拍时明确提示。点击“责任碰撞”跳到首次接触该目标的采样点，红框和编号标出目标。切换“分析模型”可看另一模型的交通与碰撞。“传感器”模式按原帧推进规划起点，方括号键前后切换。相邻原帧预取八路拼图与模型数据，点单路看大图。地图按区域读取，每帧使用自己的真实位姿变换。
交通加载期间可先播放相机和已有轨迹，待交通框就绪后再核对接触。首次打开时独立 CPU 进程从官方缓存和已保存的选轨重放控制器、交通及评分，可能需要等待。结果按快照和帧缓存。navtest 使用非反应式交通，navhard 使用反应式交通。
上方为当前集合的统计。点命中行加载相机和地图，右栏把官方评分与模型预测分开。
切换“分析模型”查看对应候选池，点表头排序，点多行或 BEV 上的轨迹比较加权项。
分差为选轨减备选，正数支持选轨。“检查道路与原日志接触”只做原日志的几何抽样，判断责任碰撞请看“评测交通”。
复制调试 JSON 会带上 URL、原始数值、诊断字段和图层状态。标签、备注和收藏绑定主实验的快照。

- [V4 与 V5-C 同帧对照](http://127.0.0.1:18761/research?run=v4&split=navtest&compare=v5c&where=a.epdms%3E0+AND+b.epdms%3D0&token=00016f8b45c25a1d&inspect=1&candidates=22)中，V5-C 原选 #38，R 约 0.962，DAC、DDC 同时归零。64 条里有 28 条满足 v1 NC、DAC、TTC 均为 1，Oracle #22 的 v1 PDMS 为 0.9988。扣除模仿项后，#10 的分数超过 #38，且 #10 的 R 为 0.9744、v1 PDMS 为 0.9097。这是固定候选上的分数诊断，#10 和 Oracle #22 是两条不同的备选。
- [navhard 第二阶段偏移碰撞](http://127.0.0.1:18761/research?run=v4&split=navhard&compare=v4b&stage=2&where=abs%28a.lateral_m%29%3E%3D1+AND+a.nc%3D0&token=2fb3e2d50e23c577b)可返回父帧，再点任一后继。蓝点为第一阶段跟踪终点，橙点大小表示后继权重，表格对照距离、权重、得分和违规。第二阶段均值、官方加权分、链乘积、双侧均值和全集成绩分别显示。左栏均值按命中输入计算，不能当作双阶段总分。
- 左右键切换命中，上下键切换候选，X 交换 A/B，方括号查同日志原帧，空格播放。三种模式分别推进当前规划 4 s、原传感器时间、命中列表。原帧显示实际时间差，超过 1 s 暂停，未评测帧只显示上下文。S2 不将相邻合成分支串成连续帧。S2 的 0 秒显示合成输入，未来影像按元数据匹配同一日志的原始相机，仅供参考，视角与合成起点不同。鸟瞰图始终按该后继自己的 IDM 仿真更新。如果已打开的旧页面将 S2 起点标成“实拍 GT”、后续显示“实拍 GT 缺失”，刷新保留当前 URL。新版顶部显示“v2.2 双阶段 IDM”，未来相机通过 S1 父帧读取同时间戳的原日志参考。可单看 EC 对应前帧及变换到当前坐标的前帧规划。

### navtest 碰撞帧的背景漂移筛查

在服务器项目根目录沿用 `evaluation/research.sh` 的 CPU 环境，把最后的模块名换成 `env.evaluation.research_drift`，不传参数。输出位于 `work_dirs/val_replay/research/drift/`。脚本读取所有已建投影的完整 navtest 结果，按 token 合并 NC<1 帧。每条日志缓存一次，变更配准算法时应切换缓存目录。

- `summary.csv` 按实验、NC、阈值统计。`frames.csv` 中未扣分的实验留空。以起点为参考，使用完整三维位姿将 LiDAR 变到世界系，剔除标注框外扩 0.6 m 的点。比较 2、3、4 s 的低层与高层背景（相对起点 0.6–2.5、2.5–10 m），在 0.1 m 栅格上搜索 ±2 m 平移。dx、dy 是世界坐标下的偏移，peak、overlap0 是最佳平移和零平移时重叠的格数。
- 两层峰值均至少 100 格且不在搜索边界，位移向量差 ≤0.35 m 才可用。少于两个可用时刻标作 uncertain。至少两个时刻满足两层位移均 ≥0.5 m、峰值相对零平移提升 ≥15%，且跨时刻方向余弦 >0.8，标作 drift。other 表示没有达到判据。该诊断不修改官方 NC。
- `vehicles.csv` 按 track 复核初速 ≤0.2 m/s、对应时刻速度 ≤0.5 m/s 的车辆。evidence 每项为秒数、可核对车辆数、与背景平移之差 ≤0.35 m 的车辆数。不同时间可由不同车辆印证。

### CLI 和 Python

本机脚本用 SSH 别名 `ppu` 进入服务器项目，文件参数都指服务器路径。服务器上也能直接运行。
本机 `--open` 建立转发并用系统浏览器打开首个命中，`REPLAY_OPEN=0` 或服务器执行时只打印地址。
默认 split 为 navtest。输出统计和前十行，`--export` 按扩展名导出全部命中或指定 Top K。

```bash
r=env/evaluation/research.sh
bash "$r" list
bash "$r" discover
bash "$r" index --run v5c --split navtest
bash "$r" verify --run v5c --split navtest
bash "$r" query --run v5c --where 'epdms=0 AND oracle_pdms>.9 AND road_pred>.95' --order oracle_gap --open
bash "$r" compare --a v4 --b v5c --where 'a.epdms>0 AND b.epdms=0' --save v5c-only --open
bash "$r" query --run v4 --split navhard --stage 2 --where 'abs(lateral_m)>=1 AND nc=0' --open
bash "$r" compare --a v4 --b v4b --split navhard --stage 2 --where 'a.nc=0 AND b.nc=0' --group reason
bash "$r" query --run v5c --where 'dac=0 AND road_pred>=.95' --seed 7 --dedupe --limit 20 --save road20 --export work_dirs/val_replay/road20.parquet
bash "$r" query --run v5c --collection road20 --open
bash "$r" set --run v4 --save mine --file temp/tokens.txt
```

`where` 支持 SQLite 只读表达式及相关子查询。主表用 `a`，对照用 `b`、`c`，标签用 `n`。
单字段排序默认降序，也可写 `--order 'a.epdms asc,a.speed desc'`。随机种子优先于排序，之后做日志去重。
候选明细查询比帧索引慢。字段见 [research_store.py](evaluation/research_store.py)。

| 目标 | 条件或排序 |
|---|---|
| 仅 DAC 触发归零、EC 差但单帧较好 | `a.reason='DAC'` 或 `a.ec<1 AND a.nc*a.dac*a.ddc*a.tlc*a.ttc*a.lk*a.hc=1 AND a.ep>.9` |
| 低进度、无安全候选、合规备选被模仿项压过 | `a.ep<.5 AND a.nc=1 AND a.dac=1`、`a.safe_count=0`、`a.dac=0 AND a.imitation_flip=1` |
| 两版归零原因不同、三版均失败 | `a.epdms=0 AND b.epdms=0 AND a.reason<>b.reason`、加 `--c` 后用 `a.epdms=0 AND b.epdms=0 AND c.epdms=0` |
| 轨迹差异、重排改选 | `--order trajectory_delta` 比较 8 点二维平均距离，`a.original_selected<>a.selected` |
| 候选存在性 | `exists (select 1 from candidates x where x.frame=a.rowid and x.pdms>.9)` |

在服务器项目 Python 环境中，以下接口不依赖推理进程。清单中的 token 每行一个，顺序保留。

```python
from env.evaluation.research_query import query, frame, set_cases, link
hits = query('v4', compare='v5c', where='a.epdms>0 AND b.dac=0', order='trajectory_delta')
tokens = [r['token'] for r in hits['rows'] if r['speed'] > 5]
if tokens:
    set_cases('v4', 'navtest', 'moving', tokens)
    sample = frame('v5c', 'navtest', tokens[0])
    print(link(run='v4', split='navtest', compare='v5c', collection='moving', token=tokens[0]))
```

### 评测接入与证据边界

- [适配器](evaluation/research_import.py)按完成标记读取已有评测。V4、V4-A、V4-B、V4-L、V5-C、V5-D 的路径在 [discover](evaluation/research.py)。V4-B 默认、标定、steep、plateau 各有 run，`pool_id` 标识共用候选。服务每轮扫描结束后等待 60 秒。首次启用前的旧结果用 `index --run ID --split SPLIT` 导入。停机期间的新标记会补扫。训练中快速 val 的 `metrics.json` 和仅有几何标签的 `geometry.json` 默认跳过，可把服务器 `work_dirs/val_replay/research/auto.json` 的 `val` 改成 true，保留原 `since_ns`。官方 val 的 `official.json` 和已经锁定的最佳 val 自动发现。注册只读已有产物，不启动全候选仿真。
- 新模型可直接调用 [research_export.py](evaluation/research_export.py) 的 `write_shard(directory, rank, **arrays)`，所有数组首维为帧数。至少给 `tokens, logs, selected, prediction[N,8,3]`。可给 `original_selected, candidates[N,K,8,3], score, head_名称, w_名称, controls, traj_40, states, v1[N,7], all_v1[N,K,7], scene_epdms, scene_dac` 等。坐标为后轴局部 x 前、y 左、航向弧度，states 为全局跟踪状态。统一接口中的选中轨迹需与候选对应行逐值一致。最后由主进程调用 `finish(parts, run_id=..., split=..., model=..., method=..., protocol=..., metric_cache=..., code=..., checkpoint=..., config=..., epoch=..., weight=..., frames=...)`，向 `eval_results/replay_exports/{split}/` 原子发布完成标记。通用接口用于 val/navtest。navhard 需接入原生计划、IDM 验收和双阶段聚合，沿用 `navhard()`。新实验使用不同 ID，协议身份按实际评分代码和缓存确定。
- E1–E3 可用 `bash env/evaluation/research.sh fields --run v4 --file temp/e2.jsonl --definitions temp/fields.json` 导入 CSV、JSONL、Parquet。每行含 `run_id, protocol, split, token, method`，候选级另给 `candidate_idx`，推荐带 `log_name, time_us, snapshot` 供校验。协议串取 `list`，快照取查询返回的 `snapshot`。其他列作为自定义字段，定义 JSON 可选。相同快照、token、候选、method 再导入会更新该行。用 `exists (select 1 from diagnostics d where d.snapshot=:snapshot and d.token=a.token and d.method='e2' and json_extract(d.fields,'$.gap')>0)` 筛选。
- 存储在 `work_dirs/val_replay/research/{split}/`。SQLite 保存帧、候选及压缩数组，`.frames` 为连续帧索引，清单记录来源与 SHA256，原始大日志核对大小与修改时间。构建每 512 帧提交，重新运行可复用已提交批次，通过校验后替换在线文件。查询核对快照，跨实验再按协议、token、日志、时间及阶段对齐。不会每次重新哈希历史文件。若手动改过来源，先 `verify`，核查后 `index --force`。集合、笔记和诊断按快照隔离。查看 `registration.log` 诊断自动注册失败。
- v1 分项用 `v1_*`，v2 用同名无前缀列。Oracle 和 gap 均按全候选 v1 PDMS 计算。缺失为 NULL。V5-C 保留原始 selected 和 FP32 赢家，非赢家和部分评分有 FP16 舍入。历史控制惩罚无法单独恢复时只显示余项。几何检查按地图和原标注采样，原轨迹通常 0.5 s 一点，跟踪轨迹 0.1 s 一点，接触仅在有对应原标注时检查。不得据此推断官方责任、精确 TTC 时刻或 IDM 障碍物行为。
- [生成 x/y 缓存样例](http://127.0.0.1:18761/research?run=v4&split=val&token=b6a71a3972675fe3)在图层中开启。独立评分归因仅支持有完整 FP32 logits 的 V4，在确认设备空闲后手工运行 `bash env/navsim/launch_v2a.sh -m env.evaluation.research_attribution --device 6 --run v4 --token 00016f8b45c25a1d --a 32 --b 22`。固定候选和控制量，复核 logits 后缓存 R/C/H logit、I 对数概率和 A−B 连续分差的 BEV Input × Grad。另可导入真实空间热图 `heatmaps`，以名称映射到 `kind, shape, extent, raw, vmax`，支持 `Attention` 或 `Input × Grad`、128×128 小端 FP32 的 Base64。无原生 BEV 的模型保留原始诊断字段。

### 导入与访问实测

PPU 服务器共享存储上并发导入的墙钟时间，容量仅计 SQLite 主文件。另有每实验数 MiB 帧索引和清单。

| 结果 | 输入数 | 秒 | MiB |
|---|---:|---:|---:|
| navtest V4 Ep8 | 12,146 | 565.4 | 270.9 |
| navtest V5-C Ep7 | 12,146 | 406.6 | 231.7 |
| navhard V4 | 5,912 | 607.0 | 120.6 |
| navhard V4-B 默认 | 5,912 | 524.1 | 126.1 |
| val V4 Ep8 | 18,179 | 558.2 | 412.3 |

V4/V5-C 双表查询热运行约 0.67–1.14 s，命名集合实测 2.12 s。单帧 Python 读取约 0.61–1.35 s，未计图片和地图。
经 SSH 的浏览器从导航到候选表，双模型样本约 3.0–6.4 s，val 样本约 4.6–5.6 s。navhard 重启后样本约 16.5 s，共享盘繁忙时冷加载曾达 60.7 s。
这些为抽样耗时，首次构建帧索引、相机及地图另有延迟。离线单测用 `python -m unittest env.evaluation.test_research`。

## 验证集推理与交互回放

浏览器访问本机 `http://127.0.0.1:18761/`，依次选择数据集、config、训练版本及 checkpoint。
可用 [NAVSIM 入口](http://127.0.0.1:18761/?dataset=NAVSIM) 直接切换。两个数据集各自显示推理记录。

### NAVSIM 验证日志

范围为 navtrain 的 val，按清单中 214 个日志名排序，编号 0001–0214，共 18,179 帧。
“推理范围”可选完整验证集或单个日志。六个模型都已保存日志 0038 的 8 帧样例，
切换 Config 可直接查看。选择 NAVSIM 推理记录时同步显示原配置、权重与推理范围。新推理按日志分卡，单日志只用 `--devices` 的首卡。页面不启动训练、navtest 或官方评分。

| 配置 | 默认回放权重 | 选中候选的预测概率顺序 |
|---|---|---|
| `configs/navsim/bev_planner_v2a.json` | 第 8 轮 EMA，expected_pdms | NC、DAC、TTC、EP、Comfort |
| `configs/e2e/navsim_base.json`、`configs/e2e/navsim_depth.json` | 第 8 轮 EMA，expected_pdms | NC、DAC、TTC、EP、Comfort、DDC |
| `configs/e2e/navsim_depth_listwise_scorer.json` | best_ema.pth，验证集选定第 5 轮 | NC、DAC、EP、TTC、Comfort |
| `configs/e2e/navsim_v3_potential.json` | 验证集选定第 8 轮 EMA，原配置选轨 | 道路、避碰、前瞻 |
| `configs/e2e/navsim_v4_kinematic.json` | 验证集选定第 8 轮 EMA，另有最终第 12 轮样例，均为原配置选轨 | 道路、避碰、前瞻 |

默认列出最终 EMA/raw 和启动参数指定的验证集权重，勾选历史权重展开所有已保存轮次。
Listwise v1 的轮次和 EMA/raw 只切换 Scorer，固定原 Depth 第 8 轮 EMA 及 Stage 1 的 64 条候选，
按验证清单、分片 SHA256、token 和输入逐项校验。普通模型 raw 读 `model`，Listwise raw 读 `raw`。
注册要求完整训练记录与最终权重，未注册短训版和已停止的 Listwise v2。V2-A 仅在加载时去掉训练辅助头。

独立 HTML 导出每帧显示当前八相机、后轴坐标下的 4 s / 8 点专家与预测轨迹、64 条候选、有效伪 GT、地图、
目标框和速度。调试 JSON 同时保留候选与专家航向。日志内的验证样本可能不连续，超过 1 s 的间隔
按 0.5 s 播放并标注实际间隔，时钟显示原始相对时间。模型分项概率不能作为官方 PDMS。
原始相机按清单内的日志读取，地图按 nuPlan 的投影坐标裁剪。跨帧、跨轴色标上限固定为 0.0005715。
推理沿用配置的每卡批量，Listwise 生成器沿用候选缓存的批量 2，日志末批填充不写入结果。
视觉前向只跑一次，按无梯度打分选择序号，再用同一 BEV 对生成器八个路点分别做 x/y 归因。
写入前核对选轨坐标，最大允许差 0.005 m。归因解释固定候选的生成坐标，不解释离散选择。

单日志补算归因和自包含八相机 HTML 可在服务器项目根目录执行，`JOB` 指对应回放任务目录，
`SCENE` 形如 `scene-0038`。补算须保持原源码、数据和权重身份，导出使用已保存结果。

```bash
bash env/navsim/launch_v2a.sh -m env.evaluation.navsim_replay --device 6 --job "$JOB" --recompute "$SCENE"
source env/navsim-env.sh
export CUDA_VISIBLE_DEVICES="" DIRECTE2E_PHYSICAL_PPU_GUARD="4,5,6,7"
export LD_PRELOAD="$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so:$LD_PRELOAD"
python -m env.evaluation.navsim_scene_replay --job "$JOB" --scene "$SCENE" --html "$HTML"
```

### nuScenes 验证场景

`nuscenes_base.json` 的训练版本可切换“无深度监督 · nuscenes_base_train_v2”与
“深度监督 + 尾帧过滤 · nuscenes_base_train_v3_depth_filter”；各自提供 EMA/raw 及历史 epoch。
“显示历史权重”只展开所选训练版本的各轮权重，不能代替版本切换。查看旧结果则在“推理记录”选择标有对应 run 的任务。
权重下拉默认显示最后一步的 EMA 和 raw，勾选“显示历史权重”可选择其他已保存步数。
每次提交创建独立任务，按完整场景分卡执行正常输入的验证推理。每帧从同一次规划前向取得轨迹与两轴归因，
视觉主干关闭梯度，规划头对六个路点的 x、y 分别求 BEV 梯度。轨迹和归因均保存后，场景即可选择回放。
FB-MMP 显示 32 条候选及选轨，`configs/e2e/nuscenes_base.json`（当前深度版）与
`configs/e2e/nuscenes_gtrs_scorer.json` 均显示 64 条候选、选轨，支持 `epoch_*.pth#ema/#raw`
权重拆项与 6 维选中质量概率；两份单轨迹配置显示其 command 对应的路径。页面显式显示训练目录，
推理记录也标出 run，避免同名配置的历史无深度权重与当前深度版混淆。每个 DirectE2E 训练版本优先读取
该目录原有的 `resolved_config.json`，严格匹配 checkpoint 内配置；`configs/e2e/` 中的当前文件仅作为模型入口。
因此不会将当前深度配置套到旧无深度权重，也不为每次历史训练另建一份模型配置。地图、全类目标、
速度、伪 GT 在查看场景时读取或派生。服务侧留存选定模型、权重 SHA256、各场景预测和日志。
完成状态要求核对 150 场景与 6,019 个唯一验证索引、token，以及候选/选轨对应、质量概率和
全部归因网格的有限性。验证集保留场景尾帧，不使用训练期的截断过滤。DirectE2E 严格核对 checkpoint
内配置和 EMA 更新数；新任务绑定实际源码、配置、标注、锚点及权重内容，拒绝覆盖已有分片。

“轨迹与标注”中可独立开关自车、目标框、速度箭头和轨迹。“归因 x · 纵向”和“归因 y · 横向”
来自当前选轨六个未来路点各自的 BEV Input × Gradient 通道 L2 范数，再沿时间取均值。
双选逐格取两轴原始幅值的最大值。浅色 BEV 用靛蓝透明度表示幅值，零值全透明。每个配置跨轴、跨帧使用固定线性色标，
FB-MMP 上限为 0.002227816，两份 DirectE2E 配置统一沿用 0.0005715（取自此前无深度 base 的
`scene-0003` 实测 `p99`，本次不重新按模型/帧缩放），两个单轨迹配置为 0.001。
GTRS 的 x/y 归因针对固定当前选轨索引后的生成轨迹坐标，不是离散 argmax 选轨决策或打分器的归因。
打开场景时页面预读该任务的 `attribution/scene-*.json.gz`，
勾选只控制已保存图层的显示。任务完成前核对归因的权重身份、网格尺寸和全部帧与轨迹的对应关系。生成独立 HTML 时可给
`python -m env.evaluation.mmp_scene_replay` 的 `--predictions` 可传入回放任务目录或其 `predictions/`
目录，自动读入模型身份、EMA/raw 和对应场景归因；仍兼容旧 `rank*.jsonl`。传入
`--scene`、`--data-root`、`--geometry`、`--vocab`、`--out` 和 `--figure-dir` 后导出自包含六相机 HTML。
也可用 `--attribution <场景缓存路径>` 显式选择归因，权重类型不匹配时拒绝导出。

打开“调试”，点击“复制当前帧数据”会暂停回放，并把当前帧已勾选图层的绘制输入复制为 JSON。
其中保留验证索引、sample token、权重 SHA256、六相机文件引用、视窗范围和坐标变换。地图与目标保留画布裁剪前的几何，
归因数组按 `[y, x]` 行优先展开，保留显示饱和前的原始值。双选包含 `x`、`y`、`max` 三个数组。

### 回放服务与连接

在本机项目根目录运行 [启动脚本](evaluation/start_evaluation.sh)，需要 Bash、Python 3、curl 和已配置密钥的 SSH。

```bash
bash env/evaluation/start_evaluation.sh
```

脚本先检查本机模型目录，连接断开时通过 SSH 复用或启动服务器上的回放服务，再建立后台转发。
只监听本机回环地址。终端关闭后仍可使用[场景分析](http://127.0.0.1:18761/research)、[NAVSIM](http://127.0.0.1:18761/?dataset=NAVSIM)
和 [nuScenes](http://127.0.0.1:18761/)。断线后重跑同一命令即可。若端口冲突，可用
`EVALUATION_PORT=18762 bash env/evaluation/start_evaluation.sh`，按脚本输出的地址访问。
脚本也可单独复制到本机运行。启动网页不会提交推理、训练或评分。

只在服务器端启动或检查服务时运行以下命令，不用手动加载环境。

```bash
cd /ada/yjy/DirectE2E
bash env/evaluation/start_evaluation.sh --server
```

脚本复用健康实例，启动时加锁。若已有进程监听但模型目录检查失败，保留原进程并报错。
服务的 `http.sock`、`service.pid` 和 `service.log` 位于 `work_dirs/val_replay/runtime/`。
HTTP、调度及地图渲染只用 CPU，推理默认使用物理 6、7，单日志使用首卡。
在脚本的 `--model CONFIG WEIGHT_DIR` 注册列表里，同一 CONFIG 的不同训练目录对应多个训练版本，
首个目录为默认。用 `--preferred-weight` 指定验证集选定的默认权重。

服务已运行时，也可在本机手动建立转发。

```bash
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:18761:/ada/yjy/DirectE2E/work_dirs/val_replay/runtime/http.sock -p 201 yjy@8.130.170.205
```

nuScenes 独立补算单场景归因使用 `python -m env.evaluation.replay_attribution --job <任务目录> --scene <场景名>`。
在 `source env/ppu-env.sh` 后，须显式设置单张允许卡（如 `CUDA_VISIBLE_DEVICES=6`）、
`DIRECTE2E_PHYSICAL_PPU_GUARD=4,5,6,7`，并将 `$DIRECTE2E_PPU_RUNTIME/navsim_device_guard.so`
加入 `LD_PRELOAD`。该入口同时支持两份 DirectE2E 配置及旧三模型，先复核配置、权重、源码与标注身份，
再核对原选轨/候选/质量并原子保存归因。PPU 重复视觉前向存在微小数值波动，补算始终固定原保存的候选索引，
选轨/全部候选/质量概率分别要求最大差 ≤0.005 m / 0.05 m / 0.002；超限拒绝写入。
每帧保存实际误差及重新打分的索引，不能将补算称为逐位复现。服务启动的推理 worker 自动完成上述设备保护与实际节点核验。

## V4-L 与 V4L-Navcart 无人值守流程

使用[共享队列](#navsim-v41-独立-gt)的 `l` 和 `n`。配置检查可用 `bash env/e2e/v4l_run.sh check`、`bash env/e2e/navcart/start.sh check`。旧 ONNX 的交付不随重训自动覆盖。

[ONNX 交付](../onnx/README.md)在服务器 `work_dirs/e2e/navsim_v4l_navcart/onnx/{preview,best}/`。本机按 manifest 核验后原子发布至 `onnx/models/V4L-Navcart/{preview,best}/`，最终汇总为本机该模型目录下的 summary.json 和 report.md。断网、休眠或关机不影响远端任务。

## NAVSIM V5-D-Temporal 四帧视觉

[设计、覆盖和诊断](../reports/v5d_surf_field/design.md#10-v5-d-temporal-四帧视觉实验)与[独立入口](e2e/v5dt/run.sh)。在 `ssh 5090` 的 `/ada/yjy/DirectE2E` 执行。V5.1-D Temporal 使用[共享队列](#navsim-v41-独立-gt)的 `t`。读取 V4.1 SQLite 与标签，复用已核验的单帧及历史教师特征。门禁通过后补 45,951 个历史特征，新增缓存写入 `work_dirs/e2e/navsim_v5.1d_temporal/cache/`。既有服务器已装下列依赖，空目录复现时先做隔离安装。

```bash
source env/e2e/v5dt/runtime.sh
uv pip install --only-binary :all: --no-deps --target "$W/packages" --index-url https://mirrors.aliyun.com/pypi/simple av==15.1.0 pillow-heif==0.22.0
uv pip install --only-binary :all: --no-deps --target "$W/v2packages" --index-url https://mirrors.aliyun.com/pypi/simple pytorch-lightning==2.5.5 torchmetrics==1.8.2 lightning-utilities==0.15.2
```
