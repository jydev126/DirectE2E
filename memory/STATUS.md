# DirectE2E 当前状态

最后更新：2026-12-05。BEV-Planner 状态已由服务器实时日志与取回产物核验；
NAVSIM沿用已留存快照，未额外跟踪。

## BEV-Planner

- 用户已授权直接训练B-only，暂不做消融。Command MLN后新增Linear(9,256)
  加到Query，关闭BEV状态注入与回归前状态拼接；新增配置
  `configs/bev_next/bev_planner_ego_query.py`继承既有PPU/indexed配置。
  batch1/8的head数值与梯度、旧分支同权重回归通过；单卡和四卡真实两步
  smoke均exit0，raw/EMA保存通过。smoke发现既有bmm输出非连续导致batch8
  pooling的view报错，已补一处contiguous，真实几何CPU/PPU复核通过。
  正式run`work_dirs/bevplanner_b/ppu4_bs32_seed0_20261204_2118`：
  4×8、4 workers/rank、seed0、FP32/TF32、12epoch/10,548iter，nuImages
  视觉初始化，planner/optimizer/EMA新建。2026-12-05 00:34 CST到达
  10,548步并保存final raw/EMA；末尾分布式验证因MMCV与Torch封装不兼容、
  `_use_replicated_tensor_module`属性缺失而失败，训练attempt退出码1。
  根据用户请求，既有独立评测入口的两帧预检及final EMA全量val均通过：
  150场景、6,019帧、5,119完整未来帧，exit0。Val loss 0.21723，平均
  L2 0.32299m、CR 0.47535%、CCR 3.11910%；对论文++ ID12的0.35m、
  0.34%、3.16%，分别为−0.02701m、+0.13535和−0.04090个百分点。
  模型结构不同且只有一个种子；基线训练曾回滚重置EMA，不能将差异单独归因
  融合位置。逐帧L2 CPU复算最大差3.84e-7m，碰撞标记计数与汇总一致；
  预测及评测证据已取回`eval_results/bevplanner_b/ppu4_bs32_seed0_20261204_2118/final_ema/`。
  详见[基线实验报告](../reports/BEVPLANNER_BASELINE.md)。
  框架及执行边界见[ROADMAP](ROADMAP.md)。
- 官方NVlabs `01c28d6`；原研究分支`research/bevplanner-ppu`已在本地归档。
  原训练commit `570e501`，恢复commit `d7b4701`；PPU/NumPy兼容、数据转换
  加速和indexed infos不改变模型/标签语义。推理另有两处等价bmm修复。
- 同一run `work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908`
  已于2026-12-04 00:31:09 CST完成12epoch/10,548iter，exit0。
  4 PPU×8、4 workers/rank、seed0、FP32/TF32，final raw/EMA已保存。
- 训练在iter7032保存时发生主机cgroup OOM，从iter6153恢复；indexed mmap
  解决infos复制内存问题，保持并行度与吞吐，之后未新增OOM。
  缺失匹配EMA历史，从6153 raw重置EMA；历史BEV/RNG未完整保存，非逐位恢复。
- 训练有效日志共1,054窗口，排除回滚尾段；epoch1/12均值0.62148/0.29615。
  [有效训练图](../figure/BEVPlanner_train_loss.png)。
- 旧12epoch raw与final EMA验证均受PPU batch1大点集广播matmul错误污染。
  本地旧推理CSV/JSON、Val图及同步脚本已删除，不作过拟合/模型能力依据。
  本地`eval_results/`保留修复后结果及算子/标签/修复对照证据。用户明确
  授权后，远端旧`raw/ema/val_curve`及旧对照图已删除；新结果和诊断对照保留。
- 两处修复为BEV BDA坐标变换与历史网格变换，均改显式bmm。
  真样本batch1坐标对CPU原误差4975.871m，batch8为1.72e-5m；
  同权重8帧L2 6.919→0.424m，4场景160帧/136有效未来3.593→0.636m。
  这些是局部控制实验，非完整复现。
- 修复后第12 epoch 的 **final EMA 可作为项目 nuScenes 开环消融主基线**。
  NVlabs 发布配置的分布式验证直接评测 EMA。对论文表1 ID10，平均
  L2/CR/CCR 分别高 0.01784 m、0.02861 和 0.08330 个百分点。
  相同 150 场景、6,019 个 token、5,119 个完整未来样本已核对，CPU 从
  保存轨迹复算 raw/EMA 的各时长逐帧 L2 与原生结果最大差 4.23e-7 m，
  原生碰撞标记重新计数与汇总一致。单训练种子、断点恢复及缺少同权重
  NVIDIA 推理对照限制残差归因。
- 同步保留 final raw 作对照，11:19:41 CST 完成，四 rank PASS。
  Val loss 0.310331，Avg L2 0.58273 m、CR 0.60559%、CCR 4.26516%。
- 独立结果目录：`eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/geometry_fixed_20261204/`。
  raw与EMA的全量预测及汇总均已取回。EMA于11:27:22 CST完整6019/5119
  通过，Val loss0.306327、L2 avg0.567842m、CR0.618610%、CCR4.343296%。
  实际几何函数CPU/PPU、batch1/8及历史恒等映射回归全部通过。
  raw/EMA几何评分及各175组统计于11:31:59 CST全部完成，exit0，OOM计数仍1。
  nuScenes-PDMS3 proxy分别85.63964/85.93136，GT89.09781；它不是官方PDMS，
  GT comfort仅48.27%，该proxy插值/阈值敏感性需单独校准。
  修复后12个raw epoch全量验证及曲线已完成；全部帧Val loss最低为epoch 10（0.30728）。未重训。
- [基线实验](../reports/BEVPLANNER_BASELINE.md)、
  [推理几何修复实验](../reports/BEVPLANNER_DIAGNOSIS.md)。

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
本地既有项目适配已纳入提交`941be31`；B模式Head、新配置及几何布局
修复纳入后续项目提交。GitHub目标仓库为`jydev126/DirectE2E`，官方仓库保留
为`upstream`。服务器仍是官方根基线加未提交项目适配；正式run的provenance
按实际源码内容记录哈希，不以两端Git HEAD相同为前提。

`env/train.py` 显式选择配置、work-dir、初始化/恢复权重和可选匹配EMA；
EMA counter从实际checkpoint iteration推导。`val_curve.py` 显式选择配置、
checkpoint列表和输出，按数据推导样本范围；缓存绑定代码/配置/标注/权重哈希，
匹配后仍逐帧复核。旧HEAD依赖和逐epoch盲目缓存复用已移除；取回脚本不再
写报告/memory章节，避免重复插入。配置/脚本内的固定run、日期、checkpoint
已移除；nuScenes官方split数量和服务器环境路径仍作为协议/环境约束。
具体用法见[env](../env/README.md)，逐文件审核与patch见忽略的`temp/git-review/`。

按用户要求，运行验证在服务器独立目录
`/ada/yjy/DirectE2E/work_dirs/git_root_cli_20261204_195221/src` 完成：
12项缓存/完整性/EMA回归、PPU环境preflight、恢复与两步smoke的dry-run通过。
现有raw/EMA各两帧真实推理，与历史有效结果的轨迹/loss/原生指标最大差均0；
实际换权重拒绝旧缓存且不改provenance，匹配缓存再次使用时预测文件mtime不变。
取回入口执行两次通过，项目报告/记忆/图件索引未被修改。
本地证据在`work_dirs/git_root_cli_20261204_195221/verification.json`及同目录日志。
这些是代码迁移的有限回归，未训练、未跑全量验证；现有实验图件/原始结果保持原样。
2026-12-04 用户随后授权同步服务器正式项目。`/ada/yjy/DirectE2E` 已切换为
相同根目录布局和Git基线；532个源码/脚本/文档/图件逐文件SHA256及权限一致，
同步时工作区改动保持未提交。旧源码、独有文档和原始运维日志完整归档至
`work_dirs/server_sync_20261204_200928/before/`；原远端研究Git仍保留在
根仓库`.git/legacy/bevplanner.git`。数据、21个checkpoint、venv、缓存及已有
评测产物保留；final raw/EMA SHA256和迁移的BEVPoolv2扩展哈希核验通过。
旧隔离测试目录的扩展链接已指向新的根目录扩展。

同步后的服务器正式根目录已通过12项回归、PPU环境preflight和训练入口dry-run；
现有raw权重两帧推理与历史有效预测最大差为0。该同步验证阶段未启动训练
或全量评测；随后新启动的B-only训练见上文。
同步及运行证据同时保存在本地和服务器的`work_dirs/server_sync_20261204_200928/`。
