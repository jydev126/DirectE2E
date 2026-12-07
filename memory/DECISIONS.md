# 当前有效决策

- Claude Code 后台会话在本项目直接使用当前工作目录，不自动创建 worktree；
  项目设置见 `.claude/settings.json`。并行会话需避免同时修改同一文件。
- DirectE2E是独立于UniAD的个人研究项目。只读参考其环境与共享数据，
  不改UniAD代码、依赖、产物或运行状态。
- 复用厂商PPU SDK与原装Torch，优先uv独立`--system-site-packages`环境；
  不升级、卸载或重装Torch。OpenMMLab/MMCV手动准备明确版本和必要兼容补丁，
  不盲目套用旧lock或无约束安装。
- 新增远端依赖、应用缓存、临时文件和产物限于`/ada/yjy/DirectE2E`；
  SDK runtime cache沿用`/ada/yjy/ppu-sdk`。共享数据只读，不访问其他用户目录，
  不改系统环境、不用sudo。NAVSIM数据经授权写入个人`/dataset/yjy/navsim`。
- 用户决定研究问题；正式训练须获授权。先定义问题、控制变量、执行阶梯、
  停止条件，完成静态、真实设备和数据最小验证，再做昂贵训练/评测。
  smoke通过不等于指标复现。已完成的BEV-Planner恢复保持原并行度、batch和吞吐。
- 评测按相同数据、权重及协议比较，raw/EMA分开，披露恢复时EMA重置与场景
  样本范围。nuScenes-PDMS3是3s开环proxy，不等于官方NAVSIM或DriveArena PDMS。
- 已完成的逐epoch验证使用同nuScenes val split、12个raw checkpoint，final EMA单列。loss覆盖6,019帧，原生L2/CR/CCR覆盖5,119完整未来3s帧；
  完整性验证通过才报告全量结果。协议与实际结果更新[基线报告](../reports/BEVPLANNER_BASELINE.md)。
- 当前PPU栈的BDA/历史大点集batch1广播matmul已实证错误，使用显式bmm
  等价修复。数值preflight包括batch1、训练batch与CPU参考，不能只依赖有限
  loss或strict load。修复后输出独立版本化；局部改善不能称论文复现，不自行重训。
- NAVSIM 采用官方 v1.1 navtrain/navtest 与 rear-axle SE2。当前授权覆盖工程实现、
  数据核验、最小运行验证及正式配置 200-update 四卡压测、全量 navtest metric cache、
  1,000-update 短训及固定 136-token 官方 PDM 子集验收。明确禁止执行完整 8 epoch、修改模型
  或 nuScenes；短训保持原 8 epoch LR 日程，禁止 mid-epoch resume。NAVSIM 依赖使用项目独立 overlay，nuScenes 环境继续使用原依赖。
  Checkpoint 必须保存 resolved visual config 及 SHA256；Agent/resume 遇缺失或漂移拒绝加载。
- nuScenes 图像干预明确区分 `image_black`（原始 RGB 黑图经归一化）、`image_zero`
  （归一化后为零）和 `image_shuffle`（其他 val 场景图像）；各分支状态独立。
  Input×Grad 保持原公式，必须披露原始幅值、固定色标、相关性、删除对照及 Ego/BEV
  能量，不用逐图色阶制造纵横分化。用户确认坐标图保留 LiDAR/CAM_FRONT 真实时间戳
  位姿差：四类图验证 pred/GT 同起点与独立变换一致，仅静止例额外断言绝对距离 <0.05 m。
- 2026-12-04文档制度：所有文档持续原位更新，非必要不新建；删除过时信息、
  问答内容和重复快照。`reports/`仅是模型实验报告；环境操作放env，运行维护
  （包括解压性能）放现有memory。图件只放`figure/`，生成程序放env，数据证据
  放work_dirs/eval_results。给用户的临时说明仅放`temp/`，不跟踪。
- 用户明确允许删除错误推理代码产生的全部旧推理结果，并再次授权列明的远端
  `raw/ema/val_curve`及旧对照图；本地与远端均已清理。保留有效训练日志、
  修复对照实验及修复后结果；不保留旧指标作历史曲线。
- Git 统一在 DirectE2E 根目录管理，不按模型拆分跟踪。用户已决定将官方源码
  提到根目录，以 BEV-Planner 为起点持续演进；配置、模块、分支和 run 区分实验。
  首提交保留官方根 tree 原样，记录完整上游 commit/tree；项目适配留作独立差异。
  历史训练/恢复提交及评测 provenance 不改写；私密信息、数据、权重、运行产物
  和临时审核文件不入库。建库不等于服务器部署或对外发布。
- 实验入口必须显式选择配置、权重和输出目录，不写死实验日期、run或checkpoint。
  原始标注/协议的已知split约束与服务器环境路径可保留；它们不是实验选择。
  推理缓存绑定实际代码、解析配置、标注和权重内容，身份改变拒绝复用；完整性
  检查也适用于缓存。恢复EMA步数由checkpoint推导，raw/EMA匹配后才恢复EMA。
- 与用户讨论模型、实验和结果时使用实际config文件名，需要区分时给出完整路径；
  不再使用“模式A/B”等临时代称代替config名称。解释消融实验时结合实际实现说明
  研究问题、干预位置、保留的输入、配对与历史控制、指标、结果及证据边界，
  不以逐行讲代码代替实验逻辑。讲解不使用只有读过代码才理解的实验别名、变量名或
  内部模块指代；用具体操作描述，必要概念先解释，默认只沿用智驾常见术语。
- 配置按模型差异组织，环境适配和修复直接原位更新有效基配置；不为同一模型的
  迭代或恢复训练保留多层旧配置。历史版本由Git保存。`bev_planner_ego_query.py`
  直接继承`bev_planner.py`；恢复权重由CLI参数选择，不另建resume配置。
- 既有env/train.py入口的模型配置不固定卡型或卡数；global batch与设备选择分离。
  本轮用户明确指定MMP正式训练及门禁5固定4×8，env/train_mmp.py按此执行；门禁4为单卡两批。
- 用户要求需要运行验证时在服务器测试，使用项目内独立目录与既有环境；
  最小样本检查不等于正式评测。
- 当前仅新增 `bev_planner_fb_mmp.py`，不改两份旧基线；用户本轮明确授权Step 1–4，
  包括全train离线缓存、2-step与正式DDP 100-iter门禁。五门禁通过后用户已确认Step 5全训练及四合一验收。
  旧“仅Phase 0”“双模型共同升级”“每command 6–8锚点”等约束已被本轮32提案无Ego方案替代。
- 网络只接收视觉、静态相机标定和command；不接收Ego Status、帧龄/时间戳、跨曝光位姿差，
  历史直接拼接且align_prev_bev=False。真实位姿仅用于标签、离线筛选和评测。
- Phase 0已通过的像素几何及四圆/SDF原型直接复用，只做用户明确的五门禁。
  碰撞参考点到车心沿轨迹航向偏移1.485793m，与原生CR/CCR一致。
- 全量训练固定相同nuImages backbone 318项初始化；不加载旧BEV checkpoint，保持连续EMA。
  深度权重在100步门禁测得共享R=0.0403173，已由0.2单次调为0.5并锁定，不再校准。NaN立即停；中后期碰撞下降且预测行驶距离
  低于GT 60%立即停并报告。主干训练期间不加语义头；训练结束后的冻结线性探针单独优化。
- `figure/`全部忽略并取消Git跟踪，保留本地有效图件。原始证据仍放work_dirs/eval_results。

- 用户授权停止修复前MMP训练并从同一nuImages初始化重训完整12epoch。只做定点几何单测与2-step，
  不重跑五门禁、缓存构建或权重校准。在线responsible=~rear；离线保留低速免责。道路域为
  缓存双线性内部矩形与50m圆交集，未知覆盖不能获得正DAC监督。固定切片定义在mmp_score.py锁定。
- 对外表述为“无BEV语义监督头（仍使用nuImages 2D预训练及规划级未来框/道路约束）”；
  当前帧+4帧detached历史(400→80)。网络前向纯视觉+Command，离线评测加载点云/GT供深度评测与Command派生。
