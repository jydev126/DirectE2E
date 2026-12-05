# DirectE2E 当前状态

最后更新：2026-12-05。BEV-Planner 状态已由服务器实时日志与取回产物核验；
NAVSIM沿用已留存快照，未额外跟踪。

## BEV-Planner

当前两个模型均已完成12 epoch / 10,548步训练并保存final raw/EMA。
独立评测使用相同nuScenes val：150场景、6,019帧，其中5,119帧具有完整3s未来。

| 当前config | final EMA Val loss | Avg L2 (m) | CR (%) | CCR (%) |
|---|---:|---:|---:|---:|
| `bev_planner.py` | 0.306327 | 0.567842 | 0.618610 | 4.343296 |
| `bev_planner_ego_query.py` | 0.21723 | 0.32299 | 0.47535 | 3.11910 |

- `bev_planner.py`：当前配置对应既有无状态基线，正式run为
  `work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908`。
  训练于2026-12-04 00:31:09 CST完成，exit0。iter7032主机OOM后从6153
  恢复，采用indexed infos并从raw重置EMA；历史BEV/RNG未完整恢复。
  final EMA可作为项目开环消融主基线。修复后12个raw epoch全量验证已完成，
  全部帧Val loss最低为epoch10（0.30728），未重训。
- `bev_planner_ego_query.py`：run为
  `work_dirs/bevplanner_b/ppu4_bs32_seed0_20261204_2118`，从nuImages视觉初始化，
  planner/optimizer/EMA新建；4×8、4 workers/rank、seed0、FP32/TF32。
  2026-12-05 00:34 CST完成训练迭代；内置末尾验证因MMCV/Torch
  `_use_replicated_tensor_module`不兼容失败，训练attempt exit1。
  随后的独立final EMA全量评测exit0。模型/配置源码哈希与训练一致。
- 两模型的有效结果均已按token、场景、完整未来mask核验；CPU逐帧复算L2
  与原生结果最大差分别4.23e-7m、3.84e-7m，碰撞标记计数与汇总一致。
  单种子、基线恢复时EMA重置等条件限制归因，不能将差异单独归因融合位置。
- PPU batch1两处广播matmul错误已改为显式bmm；batch8的非连续输出已加
  contiguous。真实几何CPU/PPU、batch1/8复核通过。被错误推理污染的旧结果
  和曲线已在本地与服务器删除，仅保留有效结果和固定输入诊断证据。
- 修复后raw/EMA、各175组统计和12个raw epoch结果位于
  `eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/geometry_fixed_20261204/`；
  `bev_planner_ego_query.py`结果位于
  `eval_results/bevplanner_b/ppu4_bs32_seed0_20261204_2118/final_ema/`，均已取回。
  nuScenes-PDMS3仅是未校准的3s开环proxy，不等于官方PDMS。

完整配置、训练历史、指标与证据边界统一见[基线实验](../reports/BEVPLANNER_BASELINE.md)，
算子因果证据见[推理几何修复](../reports/BEVPLANNER_DIAGNOSIS.md)，研究方向见[ROADMAP](ROADMAP.md)。

## 环境与nuScenes

- 本地`/home/jiayu/1_Projects/DirectE2E`；远端`/ada/yjy/DirectE2E`；
  SSH key已验证。实例入口见[SERVER](SERVER.md)。
- 4×PPU-ZW810E，98,304MiB/卡；厂商Python3.12.7、
  Torch `2.9.0+ali.10.ppu2.1.0.cu130`，SDK `/ada/yjy/ppu-sdk`。
  项目独立uv venv复用system site packages，没有替换厂商Torch。
- NumPy1.26.4、MMCV1.6.1、MMDet2.26.0、MMSeg0.29.1、
  nuScenes-devkit1.1.11、YAPF0.40.1；项目mmdet3d1.0.0rc4来自官方工程。
  BEVPoolv2设备前向/梯度与模型构建已通过；详见[环境说明](../env/README.md)。
- 共享nuScenes raw/map/CAN只读链接；原生infos 28,130train/6,019val，
  val完整未来5,119，700/150 scenes与官方split一致；train实际2,800 groups。
  R50 nuImages初始化318/318 backbone entries严格加载通过。
- 全train/val标签独立重算最大误差7.67e-6m/4.98e-6m，未来mask匹配；
  val原pickle与indexed记录逐条核对通过。未穷举核对所有sweep文件。

## NAVSIM数据与运行维护

最新数据快照为2026-12-04 10:54–10:55 CST：131/131包已下载并通过SHA256，
52/131完整解包；current32/32、history12/32、camera3/32、LiDAR2/32、
metadata2/2、maps1/1。四地区地图、索引和LICENSE核验通过，
`map_recovery/exit_status.json` success=true；旧地图失败记录已被恢复结果取代。
尚无全部解包或场景级校验完成证据，不声明训练可用。

- 数据：`/dataset/yjy/navsim`，归档在`_archives`；
  manifest/日志/markers：`work_dirs/navsim_download_20261204_0305`。
- 解压受PolarFS/FUSE写入与close等待限制：1,000次线程采样911次等待FUSE，
  另一组727次落在close；100×192KiB临时写探针close均值17.91ms，
  gzip解码到空设备约92.6MB/s。不能进一步定位存储内部组件。
- 已使用低优先级两线程辅助解包已校验test包，与原train任务隔离，按文件
  边界停止、完整包才写marker。两个LiDAR试包及两个camera包各抽查5文件
  SHA256通过。20s采样原线程15.03MB/s、两个camera线程合计16.61MB/s；
  文件类型不同，不作为严格加速倍数。运维证据在run的`parallel_extract/`。
- 地图ZIP已兼容根目录LICENSE，现有文件按CRC与大小核对，不匹配才原子
  替换；合成ZIP和实际地图恢复通过。下载/解包用法见[env](../env/README.md)。
- 数据准备已获授权；不持续主动跟踪，不启动NAVSIM训练。
  迁移的抽样文献依据与未执行方案仅保留在[ROADMAP](ROADMAP.md)。

## 文档与产物

现有文档原位更新。`reports/`只保留模型基线与推理修复两份实验报告；
`figure/`保留有效训练图和修复后的逐epoch训练/验证图。环境操作放`env/README.md`，运行维护放本文件，
原始/派生数据放忽略的`work_dirs/`和`eval_results/`；用户临时说明放忽略的
`temp/`。不再保留按提问、进度或日期追加的独立报告。

## Git 与实验入口

用户已确认源码提到根目录，单一 `main` 仓库，不按模型拆分。首提交
`61d4298bc5f8379241ffa4438b202906894b0da5` 的根 tree
`636adb86bd0d00ab340a95df6230a20fd9335cb5` 与官方
`01c28d6db56a178ee3a65bf017fe7996360ef026` 完全一致（481个文件），
标签 `upstream/bevplanner-01c28d6`。上移前首提交在本机
`refs/archive/prefixed-baseline`；原研究历史仍在 `.git/legacy/bevplanner.git`。
本地项目适配和`bev_planner_ego_query.py`实现已提交并推送到
`origin=https://github.com/jydev126/DirectE2E.git`，官方仓库保留为`upstream`。
服务器Git仍保留官方根基线与未提交适配；正式run的provenance按实际源码
内容记录哈希，不以两端Git HEAD相同为前提。

当前模型配置为`bev_planner.py`及直接继承它的`bev_planner_ego_query.py`。
四卡与resume中间配置已删除；indexed infos纳入基配置。配置保留global batch32，
卡数由显式`--gpus`选择；启动入口计算每卡batch。恢复用`--resume-from`，
不另建配置。用法与硬件环境边界见[env](../env/README.md)。

配置整理在服务器独立目录`work_dirs/config_consolidation/after/`验证通过：
两模型四卡展开后的73项配置与原有效配置一致（仅设备分配元数据改名）；
18项批量/缓存/EMA回归、1/2/4/8卡共8组dry-run及global batch8的dry-run通过。
两模型各自使用final EMA、相同两帧输入对照，旧新配置的预测、loss及原生指标
最大差均0。仅当前PPU栈做了真实推理；其他卡数是启动参数验证，不代表其他
硬件精度或训练复现。证据为该目录上层的`configuration.json`、`behavior.json`、
`tests.log`；未重训，历史实验产物不改写。

全仓11份Markdown及项目脚本已核查：删除过期Git状态、重复迁移叙述和五个
重复包装入口；旧配置/入口引用、失效本地文档链接、完全重复项目脚本均为0。
当前训练/恢复统一用`env/train.py`，评测用`env/evaluation/val_curve.py`。
上述改动已同步服务器正式项目：18个更新文件SHA256一致，7个废弃文件已删除；
同步核验见`work_dirs/config_consolidation/sync_verification.json`。

2026-12-04已完成根目录迁移及服务器同步；源码、数据、checkpoint、环境和
有效评测产物保持完整。迁移验证包括12项缓存/完整性/EMA回归、PPU preflight、
训练入口dry-run，以及现有raw/EMA两帧预测与原结果最大差0。
源码迁移与同步证据分别在`work_dirs/git_root_cli_20261204_195221/`、
`work_dirs/server_sync_20261204_200928/`；后者的`before/`保留迁移前文件。
运行授权与实验状态见上文；历史provenance不改写。
