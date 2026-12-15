# 当前有效决策

- 2026-12-15 V5-A 按用户最终指令只换感知，严格使用 NAVSIM 八摄原序，当前帧 8×16×28=3584 个位置。
  冻结 DINOv3 和 Depth Pro 2，校正后逐相机传实测焦距，光轴深度 q25，无距离排序或截断，
  八摄统一 [0.5,150] m、自车 z ≤4.5 m，线性 xyz/10、theta=1000。无对数扭曲、外挂残差、
  蒸馏、动态剪枝或视觉历史。旧感知和 2D 位置编码移除，无 BEV 编码或感知辅助头。
  V4 原规划损失保留，包括仅训练侧的 76 m 道路 SDF、未来框和伪轨迹。原深度辅助项随旧感知移除。
  100 帧抽样、四卡 100 步后放行，20–100 步每步裁剪前视觉/规划梯度范数比须在 [0.05,5]，
  第 100 步正常与全遮罩输出须有差异，所有卡数值有限且峰值 allocated <27 GiB。
  训练仅用 navtrain，逐轮完整 val 按 v1.1 EMA PDMS 选优。按本次硬规则，未舍入分数严格小于
  上轮就累计，持平或回升清零，连续三次下降立即停止，独立按历史最高分原子覆盖 best.ckpt。
  用户在第 9 轮追加单轮例外。若第 9 轮完整 val 严格低于第 8 轮 0.8700264010982446，
  第 9 轮即停，保留真实下降计数；若持平或回升，仍按原规则训练。
  仅最终 val 最佳 EMA 做 navtest 默认选轨，与 V4 第 8 轮逐帧配对，报告 PDMS 与 v2 单阶段 EPDMS。
  高速为平面速度 ≥12 m/s，远距为 x>0、|y|≤2 m 内最近车辆中心 x>70 m，排除无车帧。
  单独遮挡前车、邻道障碍物有效 patch，标注只定义诊断区域与切片，不向原模型提供真值。

- 2026-12-14 用户指定 V4 的最后一轮与验证最佳轮均在 navtest 的 12,146 帧上用默认选轨。
  仅依据完整 navtrain-val 默认 PDMS 选择最佳轮，不依据测试分数调整权重或选轨。
  v1.1 PDMS 对照第 8 和第 12 轮。用户指定仅对第 8 轮计算 EPDMS，复用默认轨迹，
  与此前六组同为 NAVSIM v2 单阶段 navtest，非反应式回放，开启人类驾驶惩罚过滤。
- 2026-12-13 V4 单独使用新配置、脚本、模型和产物。训练和选轮仅 navtrain。独立道路 SDF 按 v2a 行号分片，
  只取 ROADBLOCK、INTERSECTION、CARPARK_AREA。控制锚点只拟合 train。A 要求全量 SDF 完整、
  真轨负余量低于 −0.25 m 的比例 <1%、总体/高速 minADE 相对静态锚点增加 ≤0.15/0.25 m、
  500 帧闭环位置误差中位数 <0.30 m。B 要求单测通过及物理 4–7 上 100 步通过指定梯度和趋势门限。
  用户明确修订 V4 单测口径。速度 >1 m/s 时 RK2 中点航向与位移方向之差、步末弦切角绝对值与
  半步转角绝对值之差的最大绝对值均须 <1e−4 rad。命令隔离在 eval 无梯度和 train 确定性带梯度下
  分别配对，控制随机数与初始状态，要求三层轨迹及三项安全 logits 零差异。16 项全通过才进入四卡门禁。
  保持 depth/rec/road/veh/smooth/scorer 权重 0.5/1/15/25/0.5/1，第 50–100 步加权梯度范数均值
  相对 rec 的比值 road 和 veh 各在 [0.05,5]，smooth 在 [1e−4,2]。六项原始损失末 20 步均值
  各不超过首 20 步的 1.05 倍，五个连续不重叠窗口中不得连续三次环比增长超过 2%。
  硬门禁不通过即停，禁止自动调参。全通过才脱离会话从头启动 12 轮正式训练，只监督前 100 个 update。
  不自动串联训后官方评测、诊断或报告，等待用户明确指令。

- 2026-12-13 用户授权 V3-A 单次 navtest 终评，取代原先止于 val 的范围限制。只加载 epoch 8 EMA
  （SHA256 `8ae335622c53f97b34da3184aa414b34d095dc98666a7bbb5f2ed992ee2ff10d`），
  一次导出供两档选轨共用，(w_prog, w_im) 分别锁定 (0, 0.10) 和 (0.15, 0.05)，其余参数相同。
  逐候选评分与两档独立官方 top-1 七项最大误差须 <1e−6。禁止据测试结果调参或重新选轮。
  道路诊断只用 val、纯 CPU，禁止改缓存。完成两项即停，暂不实现或训练 V3-B。

- 2026-12-12 V3-A 取代已停的 Listwise Scorer v2。训练和选参仅用 navtrain 的 train/val。
  仅物理 4–7，seed 0、确定性 TF32、无 AMP。沿用 navsim_depth.json 视觉主干和时序，禁检测/分割、扩散与仿真器训练监督。
  训练仅读既有 v2a/cache 几何标签、伪轨及真实人类轨迹，官方 metric_cache_navtrain 只供训练后的 val 评分，不重建。
  用户补发公式优先，真轨负余量只在势能内平移，安全标签取绝对 0 m。按 depth/rec/road/veh/smooth/scorer
  gate_v3 按用户分支 B 锁定 0.5/1/15/25/0.15/1，yaw rate 阈值 0.8 rad/s，jerk 平方正则 0.05。
  保留 gate/ 和 gate_v2/ 证据。固定前向验证六项梯度线性缩放，真实缓存以步长 0.1 分别更新 xy 后，
  在原违规点上复核最小和平均净距增大、势能降低。
  单测及 4×8 的 100 步为唯一放行门禁。第 50–100 步加权 road、veh、smooth 各自相对 rec 的梯度范数均值比须在
  [0.05,5] 且六项损失的末 20 步均值逐项 ≤ 首 20 步 × 1.02，无持续发散、OOM、NaN、Inf 或设备越界。
  持续发散按五个 20 步不重叠窗口中连续三次环比均超过 2% 判断。未通过即停等用户调整，禁止自动校准。通过才自动从头训练 12 轮，
  2/4/6/8/10/11/12 轮全 val 几何验证，8/10/12 和几何最佳 EMA 去重后用既有 24-worker 官方评测。
  默认 PDMS 选最佳，val 上仅扫 w_prog × w_im 的 15 点按 log 五折 OOF。

- 2026-12-12 NAVSIM depth Listwise Scorer：Stage 1–3已完成交付；以下用户授权与约束已完整执行。
  单次navtest有限均值收益的95%区间跨零，原生生产默认保持不变；不据此次navtest追加调参或选择其它checkpoint。
  最新补充授权取代Stage 2停等：单测全过、物理4–7 global32(4×8)100步无OOM/非有限/护栏异常，
  第50–100步rank/sub梯度范数均值比在[0.1,10]且三loss正常下降/收敛，自动启动Stage 3全量8epoch。
  按完整val18179的EMA PDMS选最优；冻结后单次全量navtest12146与官方top-1交叉复算，最终统一报告。
  任一门控不满足立即暂停，不改loss权重1:1:1、不自动搜索。训练启动须汇报TB路径及耗时估计。
  Stage 2补完整val双基线：native原公式和DDC=0/IMI=.03（保留旧corridor .2）；前者取canonical缓存selected，后者补冻结logits后选canonical轨迹查表。
  新metric cache固定`work_dirs/navsim/metric_cache_navtrain/`，旧1069条只读索引引用；val18179帧统一重新导出/评分，旧NPZ仅交叉基准。
  Stage 2锁定tau_gt=tau_s=0.1、列顺序[NC,DAC,EP,TTC,Comfort]、ADE高斯sigma=0.5m（可据Stage 1全量ADE复核）。
  冻结完整`navsim_depth` EMA底座与64候选，新产物独立；train仅85109、选参仅完整val18179、navtest仅终评。
  用户补充修正统一替代原`<1mm`：同进程固定8-token、同batch/精度，optimizer.step前后底座参数及全部BN
  running_mean/running_var/num_batches_tracked bit-exact、grad None；候选bit-exact（确定性非TF32可用xy<1e-5m）。
  跨进程64-token重放max_xy<5mm、p99_xy<1mm；同候选官方子分差<1e-6。超限先相同8-token关闭matmul/cudnn TF32归因。
  用户在实测归因后明确修订自动放行：确认无预处理/配置/权重差异、冻结零漂移，固定旧selected索引top-1与64-Oracle
  PDMS均值差绝对值均<1e-4；原生top-1翻转仅限分数差<1e-4的近tie。yaw采用p99<0.002rad、max<0.01rad，且最大值为孤立尾点、无系统偏移。
  全部满足直接启动Stage 1全量，不再等待确认；任一不满足暂停。原生top-1均值差和旧yaw<0.005结果继续记录为归因，不冒充旧门槛已通过。
  本次近tie/尾点放行仅针对Stage 1历史重放，不据此自动放宽Stage 2与Stage 1 canonical缓存对齐门槛。
  旧val_manifest仅1069帧，须在新目录生成全量清单并验证旧清单严格子集，不覆盖旧文件。
  “秒级查表”只指给定选轨索引后的指标聚合，不包括全量视觉前向。base与depth只能同token/log配对，
  base来自不同候选生成器，不能宣称base对照为同候选集。

- 2026-12-11 NAVSIM 深度版 scorer 实验：保留生产默认 `expected_pdms`。独立验证集选参后的 IMI 联合选轨、安全校准组合及官方 DrivoR 零样本重排均未证明全量提升；不能因探索性权重消融的均值小幅提高而更新默认。校准数据和 navtest 按 token/log 隔离，最终结果写用户要求的新报告 `reports/NAVSIM_DEPTH_SCORER_EXPERIMENTS.md`，不改旧报告。用户明确子代理仅在实际模型推理评测已启动时跟踪并汇报；本轮三个 scorer 对应 `gpt-6.1-terra` / `high`，准备、分析、实现和报告均由主代理完成。

- 2026-12-10 TOAD 推理侧结论：修复 3 个已坐实实现 bug 后，`fixed_toad_ctrl_i5` 在 136-token 平衡子集仍低于原生选轨（PDMS `0.87116` vs `0.89958`，替换率 `52.9%`）；72 个替换帧代理分平均 `+3.019`、真实 PDMS 平均 `-0.05370`，代理增益与 ΔPDMS 相关 `-0.260`。同源打分器在 64 提案流形外被 CEM Reward Hacking，属结构性失配而非实现残差；不跑 12,146 全量，TOAD 推理侧不再投入，后续聚焦训练侧提上限。已确认错误的旧全量推理目录于 2026-12-11 在本地和服务器删除，保留修复后的有效基准及错误原因证据。

- 仅允许物理 PPU 4、5、6、7。用户已再次纠正本轮设备分配；禁止用环境遮罩或逻辑编号替代实际映射核验。V2-A 必须经 `env/navsim/launch_v2a.sh` 启动：项目级预加载保护拒绝打开前四卡节点，进程启动核验实际节点仅为 4–7；只处理本项目进程，不干预其他任务。

- 服务器 GPU/PPU 以物理编号计，默认仅可使用后四张 4、5、6、7；0、1、2、3 禁止做任何操作，无论其状态如何。除非用户明确另行说明，若已有线程或任务运行在前四张卡，也不得查看其任务或进行停止、迁移、重启等干预。每次启动前显式选择允许的物理卡；注意 `CUDA_VISIBLE_DEVICES` 遮罩后的逻辑编号与物理编号不同，且某些入口会自行覆盖遮罩，须先核查实际子进程设备选择。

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
- NAVSIM V2-A（2026-12-08 用户授权）：独立配置/模型，纯视觉、原生 PyTorch 新算子、
  4 帧 rear-axle 对齐、训练期并行检测/语义辅助头、64 提案三层规划。允许连续完成
  Step 1–4：全 navtrain 离线缓存、几何/剪枝门禁、2-step、4×2×4 的 100-update
  压测与单次梯度校准已完成。用户随后授权 w_seg=10.0、Git 快照、后台连续 8 epoch，
  w_det 保持 0.9418537298；这是明确人工覆盖原校准值 44.9385714452，不再次校准。
  当时只跟踪正式训练前 100 updates 并交接；用户随后要求完成 Final EMA 官方 navtest PDMS，
  已执行并核查，其他诊断（1,000-token 配对防捷径与冻结 BEV 探针）尚未执行。
  2026-12-09 用户要求检查 raw 后在无需重训前提下先 commit（`0b68201`）再微调选轨并记录改动逻辑，
  随后进一步明确两项约束：（1）**主汇报锚点与默认选轨固定为零拟合 `expected_pdms`**（`log(E[PDMS]) + 走廊`，
  `navtest` 0.8863，零测试集调参），`calibrated_pdms`（全量 0.8900 / 136-log 折外 OOF 0.8880）因参数参考过
  `navtest` 仅作为探索性上限对照保留，`legacy` 零误差复现 0.8737；（2）针对削弱 `w_im` 暴露的 DDC 监督缺口，
  在共享规划头及 nuScenes/NAVSIM 两套脚本中新增第 6 维 DDC 显式顺行监督（`lane_dir` 栅格化 + `lane_direction_compliance`
  + `num_quality=6` + `log(q_ddc)`），同时保持对 5 维历史 `epoch_8.pth` 的严格兼容。
  rank 0 TensorBoard 每 20 updates 记录训练、每 epoch 记录 val。任一 rank loss 非有限
  全体同步熔断；从 Epoch 2 末起 val 总路程比 <0.60 自动停止，故障写 stop_status.json。
  V2-A 从 nuImages 318 项 backbone 初始化，不载入旧 BEV 几何 buffer；不改 v1 入口行为。
  以下 nuScenes 的无 Ego/不对齐/无语义头限制仅约束既有 nuScenes 配置，不约束 V2-A。
  NAVSIM 独立 overlay 保留原厂 Torch。Checkpoint 保存 resolved visual config 与 SHA256；
  Agent 按 arch_version 路由，缺失/漂移拒载；旧 v1 哈希格式保持兼容。
- nuScenes 图像干预明确区分 `image_black`（原始 RGB 黑图经归一化）、`image_zero`
  （归一化后为零）和 `image_shuffle`（其他 val 场景图像）；各分支状态独立。
  Input×Grad 保持原公式，必须披露原始幅值、固定色标、相关性、删除对照及 Ego/BEV
  能量，不用逐图色阶制造纵横分化。用户确认坐标图保留 LiDAR/CAM_FRONT 真实时间戳
  位姿差：四类图验证 pred/GT 同起点与独立变换一致，仅静止例额外断言绝对距离 <0.05 m。
- 2026-12-04文档制度：所有文档持续原位更新，非必要不新建；删除过时信息、
  问答内容和重复快照。`reports/`仅是模型实验报告；环境操作放env，运行维护
  （包括解压性能）放现有memory。图件只放`figure/`，生成程序放env，数据证据
  放work_dirs/eval_results。给用户的临时说明仅放`temp/`，不跟踪。
- 阶段汇报按用户给定大纲写成类似 Word 的图文 Markdown，使用连贯正文、数据表、内嵌图片及图注，保留用户指定的叙述顺序。报告内容须自包含，所需方法、数据和代码逻辑直接写入，可配 Mermaid 示意，不放引用链接让读者跳转查阅。
- 用户明确允许删除错误推理代码产生的全部旧推理结果，并再次授权列明的远端
  `raw/ema/val_curve`及旧对照图；本地与远端均已清理。保留有效训练日志、
  修复对照实验及修复后结果；不保留旧指标作历史曲线。
- Git 统一在 DirectE2E 根目录管理，不按模型拆分跟踪；未经用户允许不得在仓库根目录新建顶层目录，
  新配置放入 `configs/e2e/`（独立 base，不继承 `configs/bev_planner.py`，不放入 `configs/bev_next/`），
  模型/损失放入 `mmdet3d/models/` 并直接复用既有已验证模块以减少变量，脚本放入 `env/e2e/`。
  **核心原则（2026-12-09 用户明确纠正）**：DirectE2E 的研究意义是不使用任何目标检测、语义分割辅助任务；
  `configs/e2e/nuscenes_base.json`、`configs/e2e/navsim_base.json`、`mmdet3d/models/nuscenes_e2e_planner.py` 及后续 DirectE2E 新实现
  严禁挂载检测/分割头与对应监督损失（已完成的 NAVSIM V2-A 历史权重与评测仅作历史对照保留，不改写 provenance）。
  用户已决定将官方源码提到根目录，以 BEV-Planner 为起点持续演进；配置、模块、分支和 run 区分实验。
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
