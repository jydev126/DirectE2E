# DirectE2E 研究路线

用户于 2026-12-03 确认的方向：

1. 先复现 BEV-Planner（[NVlabs 官方代码](https://github.com/NVlabs/BEV-Planner)，
   [CVPR 2024 论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Is_Ego_Status_All_You_Need_for_Open-Loop_End-to-End_Autonomous_CVPR_2024_paper.pdf)），
   建立可运行、可追溯的 open-loop planning 基线。
2. `bev_planner_ego_query.py`：用户于2026-12-04授权接入并训练，暂不开展
   融合位置消融。已执行结果统一见[STATUS](STATUS.md)和[基线报告](../reports/BEVPLANNER_BASELINE.md)。
3. 当前实施 `configs/bev_next/bev_planner_fb_mmp.py`：严格无 Ego Status、无跨曝光位姿输入、
   无语义监督头；256×704、非对称128×128 BEV（x[-16,48)、y[-32,32)、0.5m），
   纯几何深度监督、FB-BEV、四帧历史直接拼接、2D坐标编码与32提案两层多模态规划头。
   静态安装外参、Pillow像素中心和16×16块中心射线仅接入新管线；旧基线保持兼容。
   离线全train缓存32/2048轨迹词表、真实未来OBB、真实地图SDF、多模态伪GT及高e_kin权重。
   新模块只用原生PyTorch；复用Phase 0结论，不重复大规模审计。
   **Step 1–5已完成；连续10548步训练、完整配对评测、归因及两组冻结探针均已核查。**
   Step 5固定4×8、12epoch/10548 updates、seed0、FP32/TF32、连续EMA；Final EMA验收包括
   深度、主指标/进度/固定危险切片/多模态质量、配对Blind/24帧归因及冻结BEV线性探针。
   实现与门禁见[改造报告](../reports/BEVPLANNER_SIMPLE_UPGRADE.md)，最终结果见[验收报告](../reports/BEVPLANNER_FB_MMP_RESULTS.md)。
   当前证据支持视觉输入依赖，但固定线性探针未显示明显语义收益；后续实验由用户另行确定。
4. ParaDrive式并行的感知/预测/规划架构或更强的backbone留作后续候选，
   具体方向由用户选择，不预先承诺模型收益。

## 既有 `bev_planner_ego_query.py` 基线（历史基线）

已训练基线框架（不代表本轮新模型目标）：保留Driving Command的 `MLN(3)`，新增单层 `nn.Linear(9,256)`，
在Command条件化之后、场景Attention之前相加：
`Q = MLN(Q_learned, command) + Linear(ego_state)`。
关闭BEV状态注入与回归前状态拼接，回归层接收256维Planning Feature。
状态输入沿用9维 `gt_ego_lcf_feat`，输出仍为 `[B,3,6,2]`。

配置直接继承 `bev_planner.py`，只覆盖顶层和head的状态选项。
`naive_planner.py` 的 `ego_status_fusion='late'` 保留已有回归前拼接；
`query` 使用线性映射相加。Linear默认初始化，不添加归一化、激活、门控
或checkpoint迁移。Attention、memory、loss和评测沿用已有实现。

授权实验固定R50 nuImages初始化、数据/split、global batch32、12epoch、
优化器/LR、seed0、FP32/TF32和EMA，planner/optimizer/EMA新建。
执行阶梯为静态与head数值/梯度检查、真实单/四卡两步smoke、正式训练首100步
健康检查；异常数值、数据/设备错误或OOM时停止推进。训练末尾验证失败后，
按用户请求独立评测final EMA，不另开消融或逐epoch评测任务。


## NAVSIM 工程与训练路线

**V4.1 / V5.1 四卡重训（双组已启动）**　[独立读取入口](../env/e2e/v4_1/data.py)与[损失](../env/e2e/v4_1/losses.py)只修未来目标完整性、逐帧道路扩域和无效 R 掩码。所有主线训练入口统一使用 V4.1 的几何与行序。保留四圆、C/H 定义、伪 GT 数组、重建损失与融合公式，风险排序优化另立对照。

用户指定 RTX 5090 四卡并行，排除 V4-B、V5-A、V5-B。新任务优先 V4.1、V4.1-A（BN 修复冻结版）、V4.1-L、V4.1L-Navcart、V5.1-C、单帧 V5.1-D，V4.1 P1 和 V5.1-D Temporal 独立比较。两系列共用已发布的 V4.1 GT，产物沿用原模型存放层级。每任务四卡，整机八卡可分两组。从 Ep5 起每轮完整 val，连续两次严格下降早停，持平或回升清零，最佳 EMA 完整推理和回放。[队列](../env/e2e/v4_1/queue.py)按组领取未开始的任务，每个任务重新验证 100 步并从头正式训练。首批 L 与 C 已通过。

2026-12-04核查：以下5组成对资料均改变至少一项重要超参或训练阶段；这是
抽样证据。具体执行状态见 [STATUS](STATUS.md)。

**V4-L 与物流小车部署**　按用户指定顺序先评价 V4-L 最佳 EMA，再从相同 nuImages 初始化训练 V4L-Navcart，完整验证每轮执行，最多 10 轮。两版均按相邻两次严格下降停止，测试集仅作最终评价。优先保持视野、几何与规划结构，计算量是优化目标。两版均保留全候选分析、反应式双阶段评测及回放数据。Navcart 导出标准静态 ONNX，实板编译和性能单独验证。

| 模型与证据 | nuScenes | NAVSIM | 变化 |
|---|---|---|---|
| UniAD（[官方训练文档](https://github.com/OpenDriveLab/UniAD/blob/v2.0/docs/TRAIN_EVAL.md)、[NAVSIM 官方补充材料](https://proceedings.neurips.cc/paper_files/paper/2024/file/32768f7faf1995026ef9821c696f3404-Supplemental-Datasets_and_Benchmarks_Track.pdf#page=7)） | R101；感知 6 ep，E2E 20 ep；通常 8 GPU | R50；先在 navtrain 预训练 BEVFormer（从 nuScenes BEVFormer 初始化），再合并两个阶段训练 14 ep，96 GPU × 1，LR 2e-4，停止图像 backbone 梯度 | 阶段、batch/算力、backbone、horizon 变化 |
| DiffusionDrive（[CVPR 2025 正文 §4.2](https://openaccess.thecvf.com/content/CVPR2025/papers/Liao_DiffusionDrive_Truncated_Diffusion_Model_for_End-to-End_Autonomous_Driving_CVPR_2025_paper.pdf#page=7)、[补充材料 A](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Liao_DiffusionDrive_Truncated_Diffusion_CVPR_2025_supplemental.pdf#page=1)） | R50（[官方代码](https://github.com/hustvl/DiffusionDrive/blob/main/README.md)），从 SparseDrive 官方 perception stage-1 初始化，stage-2 训练 10 ep | 60M 参数主版本；TransFuser/R34、三前向 camera + BEV LiDAR；100 ep，global batch 512，AdamW，LR 6e-4 | 从两阶段到直接训练，模态/backbone、epoch 改变；NAVSIM 单独设置大 batch 与 LR |
| World4Drive（[ICCV 2025 §4.2](https://openaccess.thecvf.com/content/ICCV2025/papers/Zheng_World4Drive_End-to-End_Autonomous_Driving_via_Intention-aware_Physical_Latent_World_Model_ICCV_2025_paper.pdf#page=5)） | R50，六相机，12 ep，global batch 8，LR 5e-5 | R34，三前向拼接，60 ep，global batch 64 | backbone、epoch、batch |
| PWM（[Policy World Model §4.1](https://openreview.net/pdf/dbe78cc8fdf28b0340af74010ec4ad766aca831b.pdf#page=6)；[arXiv](https://arxiv.org/abs/2510.19654)） | 前视相机、1s history，16 ep、报告 batch 8、LR 3e-5 | 前视相机、2s history，20 ep、报告 batch 14 | 同一世界模型下的 epoch、batch、history 与 horizon |
| AutoDrive-P³（[ICLR 2026 §5.2](https://iclr.cc/media/iclr-2026/Slides/10010867_yq44XIA.pdf#page=8)） | 10 ep，报告 batch 8，Qwen2.5-VL 3B | 10 ep，报告 batch 32，同一 base，AdamW；输入不同 | epoch 不变但 batch 变；同规模也须考虑输入与数据量 |

当前工程使用官方 v1.1 navtrain 过滤器与官方按 log 划分的 train/val。
用户指定迁移 nuScenes final EMA 的兼容视觉模块，接入 NAVSIM 的速度、加速度和四维 command。
每个样本携带四帧八相机，按后轴位姿对齐到当前帧，输出 4s/8 点局部 SE2 轨迹。
配置采用全量 8 epoch、有效 batch 32、AdamW、warmup/cosine 和 EMA。
训练权重选择与 resume 由命令行显式指定。navtest 通过官方 PDM 入口评分。

验证顺序为核对 split 与标定、对照官方 AgentInput 和未来轨迹、真实设备反传、
train/val/EMA/resume 以及单 token 官方缓存与评分。用户于2026-12-07授权轻量闭环验收：
复用已完成的 200-update 压测，构建全量官方缓存；因 1 epoch 外推超过 1.5 h，固定短训
1,000 updates，再以该 EMA 在每 log 取一个 token 的 136-token 子集执行官方评分。
任一输入错位、split 不全、非有限数值或设备错误时先检查工程。轻量闭环已完成并核验：
全量 cache 12,146/12,146、短训 1,000 updates、136-token 官方抽测 136/136 有效，
PDMS 0.509529（非正式全量成绩），具体证据见 STATUS。用户于 2026-12-08 授权独立 `configs/navsim/bev_planner_v2a.json` 的 Step 1–4：
纯视觉 R50/256×704/128×128、对齐四帧与 temporal dropout、训练辅助检测/语义头、
64 提案三层形变局部/全局解码与五维质量评分。三门禁已通过；用户随后授权 w_seg=10.0、
TensorBoard 与自动熔断、提交快照后连续训练 8 epoch。训练已完成，用户随后要求对 Final EMA
推理并计算官方 navtest PDMS 及分项：原 `legacy` 选轨 12146/12146 有效，PDMS 0.8736957934；
先提交 `0b68201` 后完成无重训纯推理选轨分析：零测试集拟合默认锚点 `expected_pdms` 达 0.8863，探索性 `calibrated_pdms`
官方 `pdm_score` 全量复算达 0.8899923267（严格 5 折按 log 折外 OOF 0.888018，64 提案 Oracle 0.985953）；细项及证据边界见 STATUS。
后续纯 DirectE2E 路线（零检测、零分割辅助头 + 6 维含 DDC 质量监督 + 默认 `expected_pdms` 选轨）已落地
`configs/e2e/nuscenes_base.json` 与 `configs/e2e/navsim_base.json`：两者正式训练、全量评测及全部零重训诊断（统一零拟合选轨、nuScenes 尾帧前缀打分、双数据集配对 Blind Test、深度分布/LiDAR 深度审计、双数据集冻结 BEV 探针及 `val_replay` 交互调试页适配）均已完成，详见 [direct_e2e_baseline.md](../reports/v2_direct_e2e/direct_e2e_baseline.md)。
已完成纯几何 LiDAR 深度监督重训：NAVSIM 为 `configs/e2e/navsim_depth.json`，nuScenes 深度与截断尾帧过滤对应当前 `nuscenes_base.json`。2026-12-11 按用户要求完成 NAVSIM 深度/base 配对深挖、IMI 联合选轨、安全门控与权重校准、DrivoR 预训练 scorer 重排，结果写入独立[新报告](../reports/NAVSIM_DEPTH_SCORER_EXPERIMENTS.md)。深度 MAE 大幅改善但候选 Oracle 几乎不变，三项主 scorer 实验未显示可替换默认选轨的全量收益；本轮不重训生成器或 scorer。
2026-12-11 用户选定后续方向为完全冻结`navsim_depth` epoch8 EMA视觉/时序/64候选，单训官方闭环监督的
Listwise Scorer：5项计分子头、DDC权重0、ADE软模仿、全局BEV cross-attn及2层候选self-attn。
Stage 0已通过；Stage 1按用户批准的两层数值门控完成smoke和全量官方缓存/候选/评分，完整val已统一重生成18179帧，旧1069帧仅作只读基准。
设计位于`temp/NAVSIM_DEPTH_LISTWISE_SCORER_STAGE0.md`，有效数值门槛见DECISIONS。用户追加的Stage 2→3自动放行已执行：单测/100步稳定性/梯度比与loss趋势全过，8epoch及一次navtest终评已完成。
Stage 1全量缓存与审计已完成（train85109、val18179，100%覆盖），完整val的Oracle–原生选轨差距为10.8371个百分点；Stage 2全部门控通过（rank/sub=1.683521）。Stage 3已完成；仅val选出的epoch5 EMA在navtest官方PDMS=0.887720771，比原生高0.6038个百分点，仅回收5.8642%的Oracle断层，95% log-bootstrap区间跨零。EP改善伴随NC/TTC及高速段退化，尚不足以证明稳定提升；本轮不继续调参或更换生产默认。
旧 Listwise Scorer 实验保持冻结底座、无 BN 重校准。

2026-12-12 用户已停止 Listwise Scorer v2，转向 Exp V3-A。以 `configs/e2e/navsim_v3_potential.json`
检验全候选道路、动态避撞和运动学势能能否改善 64 候选健康度，以及通用物理 Scorer 的零蒸馏选轨表现。
Scorer 只断开坐标，保留 BEV 梯度，命令仅进入拟人头。12 轮训练、全量 val 评分和 CPU 诊断均已完成。
2026-12-13 已完成 epoch 8 EMA 默认档 (0, 0.10) 和 val 五折一致的 (0.15, 0.05) 单次 navtest，参数顺序为 (w_prog, w_im)。并行完成 val 道路诊断，静态四角、插值与闭环跟踪的差异见 [V3-A 报告](../reports/NAVSIM_V3_POTENTIAL.md)。
用户明确暂停 V3-B 的实现和训练。现有 `use_truncated_diffusion=True` 会抛出 NotImplementedError。
2026-12-13 转入 `configs/e2e/navsim_v4_kinematic.json`，从真实初速积分 64 条控制原语，
检查 10 Hz RK2 运动学闭环跟踪、76 m 三图层道路 SDF 与道路帧内排序。保持纯视觉、无检测分割头、无仿真器训练监督。
SDF、锚点覆盖与跟踪、16 项单测和四卡 100 步门禁均已通过。已完成 12 轮训练与官方 val，
按默认 PDMS 选第 8 轮 EMA。已按用户要求完成 navtest 第 8、12 轮默认选轨对照与第 8 轮单阶段
EPDMS。第 8 轮 PDMS 0.900395，EPDMS 0.893201。相对 V3-A 默认，零分减少，跨帧舒适度下降。

1. 运动学控制底座已达到 val 候选零分、选轨零分、候选 DAC 归零率 <13.6%、<4.2%、<11.0% 的目标。
   第 8 轮默认分别为 5.35%、2.78%、3.62%，EP 从 V3-A 的 0.8035 升至 0.8134，ADE 增加 0.0803 m。
   按日志五折调权提高折外 PDMS，但各折参数不同，独立测试仍用默认参数。
2. 2–4 周内计划开展跨架构配对干预，比较重感知、开源模块化基线和运动学控制底座。优先查
   高速切入、弯道路沿、存在 >0.9 备选却选成零分的场景，兼顾 5–10 m/s 的总失分。
   ≥10 m/s 目标为选轨零分率 <11.5%、折外 PDMS >0.843。区分特征融合和排序问题，覆盖不足再考虑控制空间精修。
3. 1–2 个月内计划固定 64 候选研究同帧排序，探索 val PDMS ≥0.91。另在 NAVSIM v2 双阶段难例单列
   强交互增量，试验以点云或几何占用场替换动态障碍物真值框。自监督视觉和视频几何监督替代仍为后续方向。

2026-12-15 优先执行 `configs/e2e/navsim_v5a_ego3d.json`。检验单帧八摄的冻结语义和米制度量深度，
通过线性自车系 3D-RoPE 替换 V4 视觉交互，能否支撑相同运动学控制与独立打分。
比较基准为 V4 第 8 轮 EMA，统一用 navtrain 完整 val 和默认选轨，不用 navtest 早停。
用户指定仅对验证最佳 V5-A 做完整 navtest 双指标、≥12 m/s 与 >70 m 前车切片和局部前景遮挡。
注意当前方案也改变了历史输入和局部采样，不能把总差异单独归因于 RoPE。

2026-12-15 后续路线为 `configs/e2e/navsim_v5b_shell.json`。研究双教师末层对齐贴图与
视角壳查询能否减小跨深度边界的局部读取误差，保留 V4 的控制积分、候选精修和独立评分。
CPU 数值验证与四卡 100 步门禁已通过。全量缓存和 9 轮验证已完成，
按用户后续要求在第 10 轮终止并转入 V5-C，保留缓存、权重和各轮验证候选，不继续 V5-B 终评。
双教师冻结输出仅模拟未来蒸馏接口，不能据此推断学生效果或端侧延迟。

2026-12-15 用户指定 `configs/e2e/navsim_v5c_latent.json`。保持 V5-B 两路教师输入、
V4 控制锚、积分器、五项损失和默认选轨，全规划头从零初始化，单组学习率 1e−4。
检验显式 456 槽场景编码与地面高度门控在此训练方式下的 EP、DAC 和 DDC。
以完整 val、最佳轮 navtest 和 64 候选 Oracle 区分候选生成与选轨表现。
与 V5-B 的对照同时改变了结构、权重初始化和学习率，无法单独归因或据此断定特征域锁定。

[V4 与 V5-C 冻结候选诊断](../reports/v5c_latent/v5c_latent.md#研究决策)已分别验证因果惯性重排、
训练标签与道路违例的差异、候选池分布。后续验证应分开考察近分候选安全竞争、跟踪引起的漏标、
高模仿分危险轨迹及历史选择的作用。惯性强度仍需独立验证，保留原默认配置。

2026-12-16 V4-A 检验 DINOv3 ConvNeXt-Small 与仅前摄双倍分辨率在原时序 BEV、
运动学控制和独立评分上的效果。保留未冻结和全冻结的 100 步对照。用户已人工复核视觉
接入，选定 A 完全冻结主干并跳过 B。BN 修复后重训于第 12 轮按用户要求停止。
已按指定的第 9 轮 EMA 对比 V4 第 8 轮的 navtest PDMS、EPDMS、分速度零分帧和 navhard 双阶段结果，见 [V4-A 报告](../reports/v4a_frozen_convnext/v4a_frozen_convnext.md)。主干、预处理、
前摄分辨率和可训练范围同时变化，不能把总差异归因于单项。

2026-12-17 用户指定以 V4 Ep8 为主线基线。对 `configs/e2e/navsim_v4b_road_margin.json`
第 7 轮 EMA 只做冻结候选的 CPU 道路映射与新增碰撞诊断，结果见
[V4-B 报告第 6 节](../reports/v4b_road_margin/v4b_road_margin.md#6-冻结-ep7-的道路映射诊断)。
后续优先研究偏移与反应式场景的动态避碰（NC、TTC）和跨帧一致性（EC）。
区分候选池缺少合规避碰轨迹、安全头排序以及后继权重变化，不预先将差距归因于反事实训练。

2026-12-17 用户指定按 [V5-D 规格](../reports/v5d_surf_field/design.md)训练
`configs/e2e/navsim_v5d_surf_field.json`。检验双分辨率冻结教师、1,280 个表面锚点、
七点双高度查询与共享三轮精修能否支撑规划及安全排序。固定 V4 控制锚、RK2、
五项损失与默认 Energy，沿用 V5-C 的从零初始化、seed 0、4×8、单组 AdamW、
12 轮及每轮 18,179 帧验证 EMA 选优。先过九项 CPU 单测，再做 3,200 帧新缓存、
逐位回放、按俯仰角检查空间覆盖和四卡 100 步门禁。硬件映射、数据、数值、显存、
梯度、盲驾或总损失趋势检查失败即停止推进。通过后补齐缓存并从相同初始化正式训练。
按用户最新要求停止跟踪，保留后台流水线，不再在正式第 100 步汇报逐轮预计完成时间。

## 闭环评测与多源共训框架（2026-12-18 拍板）

研究初期避免被既有半成品基建绑架，确立「离线多源共训 + 单一干净闭环考场 + 暂缓在线 RL」的三层解耦框架：

1. **训练侧（NAVSIM + SimScale 离线共训）**：
   - 保持纯视觉、无检测/分割辅助头原则。NAVSIM 真实数据提供正常驾驶分布、LiDAR 深度监督与模仿监督；SimScale 扰动/恢复切片提供偏移视角与反应式安全负样本，严格屏蔽深度损失（`depth_valid=False`）并执行 `syn_imi=False`（仅监督 Road / NC / TTC 等安全头）。
   - 核心算法突破聚焦：① 打破“模仿项压死安全项”的选轨失衡（安全门控/分级排序与指令注入解耦）；② 提升偏移视角下的动态避碰（NC/TTC）校准；③ 待 V4-L / V4L-Navcart 与 V5-D 收尾后收敛主干架构，停止多线并行分散算力。
2. **评测侧（AlpaSim NuPlan/MTGS Track）**：
   - 放弃 WorldEngine 双线维护（既有 `work_dirs/worldengine_runtime/` 搁置），闭环考场统一采用 **AlpaSim（`OpenDriveLab/AlpasimChallenge2026_nuplan_track`）**，利用 SQP 控制器、独立物理约束与 TrafficSim/CAT-K 剥离 NAVSIM LQR 跟踪偏差，通过通用 gRPC Driver Wrapper 实现模型与考场解耦。
   - 评测分层推进：先固定 30–50 个代表性高危/弯道/交互场景做快速闭环回归集（记录规划轨与 SQP 执行轨差值，并核验偏移视角 MTGS 渲染画质），里程碑节点再跑全量闭环评测。
3. **算力分工与在线 RL 边界**：
   - 8× RTX 5090 承担主线离线共训与 AlpaSim 闭环评测；4× PPU 4–7 承担大显存离线探索，权重经共享 PolarFS 统一进入 5090 AlpaSim 考场打分。
   - 在线闭环 RL（如 AlpaGym）明确后置，仅在离线共训与安全/模仿解耦打稳闭环基本盘且遇到离线瓶颈后再评估。

### 已识别的核心瓶颈与改动碎片库（跨版本沉淀）

结合 V4 / V4-A / V4-B / V4-L / V5-C / V5-D 全系列实测，按“独立可插拔改动碎片”沉淀后续高价值演进方向（每次实验单变量接入、独立验证，不堆叠混改）：

| 编号 | 暴露的核心困难（跨版本共性证据） | 改动碎片（可独立接入 V4-L / V5-D / SimScale 共训） | 可借鉴的跨领域论文思路 |
|---|---|---|---|
| **F1** | **安全头 logit 爆炸与 `I/S` 权重静默塌缩**（V5-D `mean z_col 3.07→8.99`、NC=0 帧 85.7% `C≥0.99`；V4 亦有 81.0% `C≥0.99`） | 训练期对安全头施加 **LogitNorm** 或 **Focal/Asymmetric Calibration**；推理期按验证集做安全头温度校准或 **Conformal Risk Control** 风险门控 | **LogitNorm** (Wei et al., ICML 2022)；**Focal Calibration** (Mukhoti et al., NeurIPS 2020)；**ASL** (Ridnik et al., ICCV 2021)；**Conformal Risk Control** (Angelopoulos et al., ICLR 2024) |
| **F2** | **“刹车保安全”长度偏置与安全-进度锁死**（真安全候选内 `z_road` 与 4s 行程负相关：V5-D `r=−0.385`、V4 `r=−0.395`，>86% 帧为负；无独立进度头） | 增设独立 **Progress / Speed-Keeping 头**，或仿 **ODIN** 对安全表征做双头解耦（显式分离轨迹长度/进度因子与纯几何违规风险），打破线性加权对 EP 的拖累 | **ODIN** (Chen et al., ICML 2024，RLHF 长度偏置双头解耦)；**SimPO** (Meng et al., NeurIPS 2024，长度归一化隐式奖励) |
| **F3** | **在策略候选自清洁导致评分器缺硬负例**（生成器把训练池洗到 97.5%+ 合规，评分器在偏移/近边界缺乏难负例） | 仿 **DN-DETR** 在评分器训练侧以掩码隔离注入**多维控制扰动硬负例**（同时覆盖路沿越界 + 动态贴近碰撞），并与 **SimScale** 离线偏移切片共训（`syn_imi=False`） | **DN-DETR** (Li et al., CVPR 2022，去噪查询 + 注意力掩码隔离)；**ChauffeurNet / DAgger**（偏移恢复反事实负样本） |
| **F4** | **单帧动态盲区与 `t=0` 静态深度壳时空错配**（V5-D 56.8% NC=0 为运动目标、59.7% 在 `t≥3.5s`；`FineProbe` 查静态 `t=0` 壳） | ① 激活 V5-D 预留的 **Temporal Cross-Attn**，按 **StreamPETR** 刚体传播历史表面锚点 + MLN 运动编码；② 仿 **LAW / V-JEPA / WA-JEPA** 引入未来隐世界状态预测，使 `t>0` 碰撞查询读演化后的未来场而非 `t=0` 静态壳 | **StreamPETR** (Wang et al., ICCV 2023)；**LAW** (ICLR 2025)；**V-JEPA / Drive-JEPA / WA-JEPA** (2024–2026) |
| **F5** | **开环标签与闭环跟踪失配 + 跨帧一致性（EC）抖动**（V4 val 112/118 漏标赢家仅在 LQR 跟踪后出界；无前帧状态导致 EC 掉分） | 训练标签接入**可微/离线跟踪前演**（或转入 AlpaSim SQP 考场剥离 LQR 失真）；推理端在验证集约束零分代价下引入受限**因果惯性重排**（λ∈[0.005, 0.05]） | **Differentiable MPC** (Amos et al., NeurIPS 2018)；**World4Scorer**（因果惯性重排） |
| **F6** | **冻结离线特征过拟合与多头梯度量级悬殊**（V5-D 训练损失低于 V4-A 但 val 低 1.52 pp；`planner_grad=99` vs `probe=1.36` 经统一裁剪被压缩） | 冻结特征侧加入 **PatchDropout / 锚点遮蔽 / 相机丢弃 / DropPath** 正则化；规划-评分-探针改用**分组梯度裁剪**或 **PCGrad / Nash-MTL** 平衡共享编码器梯度；V5-D 规划器保留逐航点残差（取消 `step.mean(2)` 塌缩） | **PatchDropout** (Liu et al., WACV/CVPR 2023)；**PCGrad** (Yu et al., NeurIPS 2020)；**Nash-MTL** (Navon et al., ICML 2022) |

### V4 单边进度评分

[P1 联合配置](../configs/e2e/navsim_v4p1.json)只在 V4 Scorer 增加指令条件进度头。固定 V4 的视觉、64 候选生成损失和 NAVSIM 训练集，不混入 SimScale。先用两道门禁检查梯度边界、真实停车与行驶分切、100 步联合训练，再由原初始化启动 B1。按连续验证点比较完整 EMA val PDMS，连续两次严格下降早停，持平或回升清零。用完整 val 上同一权重、同一候选比较进度权重和 P0 温度、限幅组合，分别检查安全代价、行驶进度与静止误起步。间隔排序与只平滑安全正样本留给后续独立消融，B1 均关闭。

旧 v1 与 nuScenes 作为兼容基线保留。
运行证据见 [STATUS](STATUS.md)，命令见 [env](../env/README.md)。

## V5-D-Temporal 四帧视觉

按[四帧规格与执行阶梯](../reports/v5d_surf_field/design.md#10-v5-d-temporal-四帧视觉实验)验证历史表面对相对运动和道路判别的影响。以单帧 V5-D Ep9 为对照，仅训练 `configs/e2e/navsim_v5d_temporal.json` 三项全开的版本。用户确认 5090 使用 8 卡 × 4，PPU 的 4 卡 × 8 仅为原参照。保留 64 控制锚、原五项损失、默认 Energy 和每轮完整验证。按用户最新安排，保留准备结果，等待手动启动八卡 3,200 样本 DDP 门禁。通过后补齐缓存并从零开始正式训练。按完整 EMA val PDMS 连续两次严格下降早停。正式第 100 步生成逐轮时间预测，不持续跟踪。测试集只作后续独立验收。
