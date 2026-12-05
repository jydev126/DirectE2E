# 当前有效决策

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
- 已授权同nuScenes val split逐epoch验证12个raw checkpoint，final EMA单列，
  不追加训练。loss覆盖6,019帧，原生L2/CR/CCR覆盖5,119完整未来3s帧；
  完整性验证通过才报告全量结果。协议与实际结果更新[基线报告](../reports/BEVPLANNER_BASELINE.md)。
- 当前PPU栈的BDA/历史大点集batch1广播matmul已实证错误，使用显式bmm
  等价修复。数值preflight包括batch1、训练batch与CPU参考，不能只依赖有限
  loss或strict load。修复后输出独立版本化；局部改善不能称论文复现，不自行重训。
- NAVSIM已授权公开源下载、校验、解包至个人数据PFS；稳定后不持续主动跟踪。
  迁移策略抽样符合暂停正式训练条件，候选20k更新等设置仍未执行，见ROADMAP。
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
  不再使用“模式A/B”等临时代称代替config名称。
- 配置按模型差异组织，环境适配和修复直接原位更新有效基配置；不为同一模型的
  迭代或恢复训练保留多层旧配置。历史版本由Git保存。`bev_planner_ego_query.py`
  直接继承`bev_planner.py`；恢复权重由CLI参数选择，不另建resume配置。
- 模型配置不固定卡型或卡数；global batch等实验协议与设备选择分离。
  `--gpus`显式选卡，入口分配每卡batch；换卡不自动改学习率或引入梯度累积。
- 用户要求需要运行验证时在服务器测试，使用项目内独立目录与既有环境；
  最小样本检查不等于正式评测。
- 2026-12-04用户已授权接入并直接训练`bev_planner_ego_query.py`，暂不做
  融合位置消融。保持既有训练协议，从相同nuImages视觉初始化开始新run；跟踪
  前100iter，健康后停止主动跟踪、训练继续，并按实测吞吐报告完成时间。
