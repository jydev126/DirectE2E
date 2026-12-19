# DirectE2E 当前状态

最后更新：2026-12-19。NAVSIM 主线保留 V4 Ep8。V4-B 已完成 8× RTX 5090 训练、标定、双档评测和 Ep7 纯 CPU 道路映射诊断，不追加同配方训练。V4-A 已停训并完成第 9 轮 EMA 三项评测。见[分数排名](../reports/benchmark.md)、[报告索引](../reports/README.md) 和 [V4 跨平台验证](../reports/v4_kinematic/v4_kinematic_and_epdms.md#24-rtx-5090-八卡环境验证)。

V0–V5 的[完整训练模型设计拆解](../reports/README.md#完整训练模型的设计拆解)按算法放在各版本目录，共 15 份独立 HTML。每页含可切换前向与反向传播的 SVG 总图和模块图、Mermaid 源码、按调用顺序组织的函数精读、训练参数依据与数值推演。复用模块跨页链接到首次详解。

## NAVSIM V4.1 独立几何监督

- 5090 CPU 完成 85,109 训练帧、18,179 验证帧的 [GT 发布](../env/README.md#navsim-v41-独立-gt)。404 分片回读通过，未来 8 步逐帧独立取框，共 69,442,517 个有效目标时刻，单时刻最多 604 框，102,429 帧比旧缓存新增目标。SDF 前 200 m、后 20 m、左右各 60 m、0.25 m，全部真人轨迹有覆盖。新读路径独立于 V2-A，保留旧伪 GT、权重和既有筛选影响。V4/V5 原训练入口及新模型共用 V4.1 GT，迁移对照读旧缓存。
- 4 项 CPU 单测通过，实数据两帧批次固定控制量损失有限，训练和验证首中末 6 帧与回放制标逐项一致。V4 Ep8 全部 1,163,456 条验证候选，C 新增危险 4,033 条（选中 33），H 新增危险 9,834 条（选中 79），均无反向翻转。新旧图都覆盖该批精修轨迹，相同 CPU 轨迹上 R 改变 121 条，120 条由栅格内容差异解释，1 条由采样归一化解释。旧图 CPU 复算与原 R 存档相差 1 条。该项只度量标签变化。详见 `work_dirs/navsim/v4.1/check_full.json`。

- 5090 双组四卡[队列](../env/e2e/v4_1/queue.py)已启动。V4.1-L 与 V5.1-C 分别在物理 0–3 和 4–7，独立 100 步首尾 20 步均损失 41.234 → 39.649、39.070 → 37.153，最大分配显存 13.74、7.08 GiB。两组均已重新初始化并进入正式 Ep1。12:20 复核时分别到第 320、1,784 步，端口分别为 37003、38727，八张卡的 UUID 无重叠，所有已记录损失与梯度范数有限，尚无正式验证成绩。八个模型完成 CPU 构建，Temporal 的 3,200 帧抽样集能按新 GT 组批，待补 45,951 个历史教师特征。5090 CPU 通过 4 项几何与 5 项流程测试，覆盖早停、恢复、四分片合并和领取互斥。32 帧冻结候选复核、训练/验证各三帧制标一致性、navtest 与 navhard 输入抽检已通过。Temporal 教师、标定和窗口来源核验通过。用 V4 Ep8 验证首帧的 64 条候选复算 7 项官方指标，最大绝对差为 0。完整评分和回放仍待正式训练。

## NAVSIM V4 P1 单边进度评分（PPU 4–7）

[独立配置](../configs/e2e/navsim_v4p1.json)与[验证报告](../reports/v4_kinematic/v4_kinematic_and_epdms.md#3-v4-p1-单边进度评分)。原 V4 发布的 35 个文件哈希一致，关闭开关后训练与推理逐位一致。Ep8 EMA 冻结微调一步通过。B1 联合门禁 100 步，进度 BCE 首末 20 步 0.7312 → 0.5875，进度头梯度范数中位 0.542，峰值 27.53 GiB，中位 1.431 s/步。2026-12-19 12:09 北京时间按用户要求在 Ep12 第 31,236 步停训，未验证 Ep12。Ep2/4/6/8/10/11 完整 EMA val PDMS 分别为 0.870410 / 0.887733 / 0.892846 / 0.895134 / 0.895188 / 0.894189。实测最高 Ep10，用户指定 Ep8 EMA（21,280 步）为后续对照。P1 与原 V4 均沿用 V2-A 旧 GT 和 76 m SDF，新 GT 限后续训练。[Ep8 的 24 档重排](../reports/v4_kinematic/v4_kinematic_and_epdms.md#34-ep8-ema-进度权重与-p0-选轨对照)五折折外 PDMS 0.898528，相对原 V4 P0 折外 +0.228 pp，95% 区间跨零。406 个低进度帧中，终点超过 2 m 的帧数从 P1 默认 42 增至折外 102。见[服务器记录](SERVER.md#4-当前活跃任务与常驻服务)。

## SimScale 离线共训接口与 AlpaSim 闭环验收（5090）

- **禁训**。只授权带渲染风险标记落地 Recovery-0 首三包。混合读取现统一使用 V4.1 几何，独立写入 `work_dirs/simscale/v4.1/cache/`。新试片 recovery0-32 的 4 城 32 帧共有 18,159 个有效目标时刻。以下旧包统计不可当作新 GT。SimScale 参考提交 `4cae62c746beb978c87cb6ec64193245360eda6d`。试片 `recovery0-32` 最初在 4 城复用原 76 m 三图层 SDF 与最近 32 目标未来 8 步，32/32 有道路覆盖，6,529 个有效目标时刻。原 ZIP、清单及 NAVSIM 道路缓存未改。独立产物见 `data/simscale/cache/recovery0-32/identity.json`，SDF SHA-256 为 `c8492c555f86cc345d15ca4e72347c81bac5f363eb126716c6e08ec4c2dc477c`。
- `work_dirs/simscale_check/projections/` 有 8 例 × 8 路原图、含畸变投影及针孔对照。按同 token 对原车道日志的当前横向位移取绝对值最大的 8 例，约 0.69–1.63 m。未见全组同向错位或大片路面涂抹。01 L2 和 30 L1 近车明显破碎重影，08 F0、13 L1 局部模糊。01 R1 的 4 根路桩投影减深色轮廓中心中位数 −28 px，13 R1 的 8 根为 +5.5 px（800 px 子图）。`offsets.json`、`review.json` 记录取样和估计方法。局部平面、遮挡、标签及渲染误差未分离，不作全局标定修正。
- 训练来源按原始日志求官方 train 交集并排除 val、navtest。0/1/2 包均完成 ZIP64、SDF、未来框及逐包哈希校验。分别为 846 / 848 / 821 行，排除 485，合计 2,515 条、509,626 个有效目标时刻。624 个来源日志同官方 navtrain-val（214）及 navtest（136）的交集均为 0。13 个混读批次检查四种掩码、形状及有限性通过，含 4 个已标异常，默认不过滤。另 2,507 条未人工检查。见 `work_dirs/simscale_check/{audit-0-1-2.json,audit4.log,step4.log}`。B=2 真合成混读通过 V4 / V4-L CPU 测试，V4 随机初始化单步前后向无优化器。合成行只监督三个安全分数，第三项默认 V4 前向余量代理，可选自定义 0.5/1 s 离散 TTC，两者均非官方 TTC 评分。风险标记和损失掩码见 [入口](../env/README.md#simscale-与-alpasim5090)。未改在途训练入口。
- AlpaSim 采用官方挑战分支 NuPlan/MTGS 与独立主线 SQP、CAT-K 服务，见 [服务器记忆](SERVER.md#2-路径与存储)。已校验配置、trajdata、CAT-K 权重与词表、MTGS part001，按挑战清单前 6 个场景提取资产。`work_dirs/alpasim_runtime/` 下 `preflight2.log`、`compile.log`、`bridge6.log` 记录两个协议栈导入、gsplat sm_120 离线编译和 6 场真实地图与交通张量导出。SQP 直线 5 m/s × 0.5 s 返回 2.5 m，5 次求解、0 失败（`wire3.log`、`cpu-wire3/sqp.jsonl`）。
- Driver 四项测试与 6 个真实场景动态向量检查见 `vectors.log` 和 `dynamics.json`。NuPlan 缓存初始速度与加速度按车体系保存，挑战运行时按世界系输入再旋转到车体系，已在数据源入口将两个向量转换到与地图平行的局部坐标系，gRPC 后不再旋转。独立位姿差分确认预热首图速度误差由 12.33 降至 0.178 m/s（`cpu-episode4` 和 `cpu-episode5` 下的 `observations.json`）。`ema2.log` 中 V4 Ep8 EMA 严格加载，CPU 彩色测试图通过原 NAVSIM 特征逐元素对照和骨干前置钩子检查。`commands.log` 在 navtrain 85,109 条中验证 0 左、1 直、2 右。
- **CAT-K 逐车单向接管**。全局预热 1.517 s 后按原始 10 Hz 第 5 点交接，曝光插值不计为新观测。预测前截断该车后续日志，未修改官方权重、16 步窗口或 5 点保护。种子 0，`work_dirs/alpasim_runtime/cpu-trace{1,2}/backend/{handover,tracks}.jsonl` 记录 31/21 个目标，25/20 辆接管，其中 18/17 辆在全局预热结束时接管。全段不足 5 点有 3/0 辆，含首场预热前段已结束的 2 辆。接管后每场 7/7 次主请求走 CAT-K，初始化与模型回包分别为 6+151、3+131 个目标时刻。每场 56 路次完整送达 157/157、134/134。缺失、非有限、重新锚定和已接管车辆静止保护均为 0。CPU 仅用测试图，见 `trace-handover.jsonl`、`trace-delivery.json`。
- **速度风险保留**。逐点核对 1,110/964 个位置、742/650 个预测区间，提交轨迹相对原始观测及合并前 CAT-K 输出的相邻速度差误差最大约 0.000277/0.000357 m/s，无运动突降到零。两场交接最大速度向量差 3.773/3.448 m/s，速率 17.700→13.947、11.239→14.676 m/s。原日志预热峰值 18.030/6.842 m/s，模型预测段峰值 3.176/3.528 m/s。经确认保留原始输出，仅放行第二场单次 V4。
- 6 场共 48 路真实相机在 CPU 加载通过，Driver 外参与渲染器光栅化前的相机矩阵最大绝对差 7.54×10⁻⁸。首场 CAM_F0 平移 [1.74294, −0.02604, 1.52365] m，光轴 [0.999683, 0.002679, −0.025049]，指向 +x，见 `work_dirs/alpasim_runtime/{alignment.log,mtgs_alignment.json}`。六场按 ID 可动模型匹配为 27/31、21/21、16/23、34/49、13/15、16/28。首场 4 个未匹配 ID 均无独立资产节点，距自车最近 53.19–64.10 m，其中一个移动 11.25 m。未伪造、替换或删除目标。仅第二场动态资产全部匹配。
- `dummy01` 与 `dummy02` 失败证据保留，未重跑真实 Dummy。前者回写日志且缺 3/134 个动态目标时刻，后者修复送达但 3 辆新车触发稀疏静止保护。见 `delivery-before.json` 和 `dummy02-{handover.jsonl,delivery.json,exposure.json}`。第二场 Dummy 在 1.017 s 航向 61.95483° 时 gRPC 速度 [4.93931, 0.01867] m/s，世界系差分 [2.31294, 4.37047]，转车体系 [4.94475, 0.01351]。加速度上报 [−0.20912, 0.00181] m/s²，差分转车体系 [−0.21939, −0.00037]。
- **V4 Ep8 EMA 真实闭环已完成并停止**。仅 `24567f5ad57455c4`（动态资产 21/21），`v4ema01`，真实 MTGS 八路 + SQP + CAT-K。1.517–5.017 s 共 3.5 s、7 次决策，左/直/右/未知 0/7/0/0。官方 evaluator 246 行，碰撞、越界、wrong_lane、侧向出走廊均 0，最近障碍 1.567910 m。progress 0.722630，progress_rel 0.766253，progress_rel_to_total 0.766230，全段行驶 16.549139 m，原日志 22.901141 m，末时刻距同期日志 5.049396 m。7 条回包均有原点及 8 个规划点，debug_info.sampled_trajectories 均为空，官方 min_ade 四档均 NaN，无有效成绩。
- SQP 全程 50 次，计分段 35 次，均 0 失败。相对控制器真实状态，0.5 s 平面跟踪误差均值/最大 0.025061/0.054502 m（7），2.0 s 为 1.201244/1.672973 m（4），3.5 s 为 5.722945 m（1）。长时距含后续重规划，首次规划与末时刻执行的纵向差为 −5.722418 m。纵/横加速度 RMS 1.998538/0.000666 m/s²，jerk RMS 2.188195/0.001852 m/s³。
- 真实场 7/7 次主请求均走 CAT-K，17 辆全局接管，2.8 s 新增 2 辆、4.2 s 新增 1 辆，另 1 辆预热中已离场。日志回写、静止保护、缺失均 0，初始化 3、预测 131 个目标时刻，八路 56 次请求送达 134/134。交接速度最大变化来自 `f463f8420d89555d`，4.2 s 前后速率 11.239→15.096 m/s，向量差 3.878 m/s。相邻速度差相对源观测及官方输出的误差上限 0.000377 m/s。17 ms 曝光内自车位移 0.008192–0.087937 m，80 个输入相机帧、224 个变换核对，最大平面误差 1.592×10⁻⁶ m。按记录的局部规划重建 7 条回包均与 ASL 一致，未二次推理。
- 1.517、2.517、3.017、4.017、4.517、5.017 s 共六组八路拼图和 48 张原始 JPEG，逐张与 ASL 字节核对。4.517 s 为决策时刻中与日志偏离最大的一帧（3.592 m），5.017 s 为终帧。末段 L0/L1 近车明显模糊拖影，F0 右前方车辆边缘有重影，右侧近护栏纹理失真。抽帧未见大片路面空洞。
- **AlpaSim 通用模型接入、30 场固定回归集与 V4 vs V4-L 首份闭环基线**（2026-12-19）：
  - 新增配置+权重驱动的通用推理 worker [env/alpasim/policy.py](../env/alpasim/policy.py)（支持 V4 / V4-L / 任意 DirectE2E 权重，自动路由预处理与 BF16 视觉推理），并在 [env/alpasim/driver.py](../env/alpasim/driver.py) 中补齐 `v4l_features` 与 `debug_info.sampled_trajectories`（修复 `min_ade` NaN）。单场 `24567f5ad57455c4` 冒烟 `v4lema01` 一次通过（collision/offroad=0，progress 0.8468 vs V4 0.7226，`min_ade@2.5s=0.4279`，SQP 35/35 零失败）。
  - 通过 [env/alpasim/build_regset.py](../env/alpasim/build_regset.py) 从本地已校验的 `part001.tar.gz` 抽取并校验 30 场多样化固定回归集 `data/alpasim/manifests/reg30.json`（`sha=6b4093789a62`，覆盖 8 左转 / 8 右转 / 7 高速直行 / 7 直行，跨 11 个日志），全部 30 场 CAT-K `.pt` 缓存已就绪。
  - 通过 [env/alpasim/batch_eval.py](../env/alpasim/batch_eval.py) 在 8×5090 上并行跑完 30 场真实 MTGS + SQP + CAT-K 闭环对照（均 30/30 成功、0 报错、0 SQP 失败）：
    - **V4 Ep8 EMA**（`eval_results/alpasim/v4_ep8_reg30/`）：collision **3.33%**（1/30）、offroad **0.00%**、wrong_lane **3.33%**（1/30）、progress **0.8118**（rel 0.8805）、0.5 s 跟踪均值 **0.0257 m**、纵/横加速度 RMS 1.712/0.004 m/s²，覆盖指令左/直/右 43/131/36。
    - **V4-L Ep9 EMA**（`eval_results/alpasim/v4l_ep9_reg30/`）：collision **10.00%**（3/30）、offroad **0.00%**、wrong_lane **6.67%**（2/30）、progress **0.8320**（rel 0.8922）、0.5 s 跟踪均值 **0.0283 m**、纵/横加速度 RMS 1.980/0.005 m/s²，覆盖指令左/直/右 45/129/36。
- **SimScale 通用离线共训插件与 8×5090 100 步 DDP 门禁通过**（2026-12-19）：
  - 新增模型无关插件 [env/simscale/plugin.py](../env/simscale/plugin.py)（任意模型配置开启 `simscale.enabled=True` 即可接入），内置 `MixedDDPBatchSampler` 保证每卡每步固定真/合成配比，并在 [env/simscale/mixed.py](../env/simscale/mixed.py) 增加 `verify_sha` 开关消除 8 卡启动重复校验 28 GB ZIP 的 I/O 瓶颈。
  - 以 V4 在 8×5090 运行 [env/simscale/ddp_gate.py](../env/simscale/ddp_gate.py)（`recovery0-hist-000..002` 共 2,515 条混读 85,109 条，每卡 3 真实 + 1 合成，`syn_imi=False`、`depth_valid=False`、`static_graph=True`），100 步全通（`work_dirs/simscale_check/v4_ddp_gate100/summary.json`）：零 NaN/Inf/OOM，总损失首末 20 步 `38.3524 → 31.6329`，深度 `5.6588 → 4.5965`，中位 `0.4727 s/步`，峰值显存 `14.268 GiB`。随时可按用户指令开启正式共训。

## NAVSIM V5-D-Temporal 四帧视觉（RTX 5090）

- **待用户手动启动**。[八卡配置](../configs/e2e/navsim_v5d_temporal.json)每卡 4 个窗口，合计 32。已撤掉启动链和等卡任务。按[执行说明](../env/README.md#navsim-v5-d-temporal-四帧视觉)从 `gate` 开始。尚无八卡 DDP 门禁、正式训练、逐轮 ETA 或评测结果。
- [诊断和证据边界](../reports/v5d_surf_field/design.md#10-v5-d-temporal-四帧视觉实验)覆盖 85,109 个训练、18,179 个验证窗口，CPU 16 项通过。八分片合并、早停和续训另做了模拟回归。已补 3,256 帧，门禁通过后由 `train` 入口补余下 45,951 帧。此前 4×8 两步实测通过，独立门禁于第 36 步中断，已隔离，不能用于放行。
- 全量 EMA val PDMS 连续两次严格下降早停，持平或回升清零。正式第 100 步一次性估算 12 轮训练和验证完成时间，之后无跟踪任务。

## NAVSIM V5-D 表面锚定双层三维场（PPU）

- [设计及实测](../reports/v5d_surf_field/design.md)对应[训练配置](../configs/e2e/navsim_v5d_surf_field.json)、[双教师特征提取](../env/e2e/build_v5d_cache.py)、[三维场](../mmdet3d/models/fbbev/planner_head/surface_field_v5d.py)、[规划与评分](../mmdet3d/models/fbbev/planner_head/surf_field_v5d_head.py)。独立缓存目录 `work_dirs/e2e/navsim_v5d_surf_field/cache/`，保留旧缓存。V4 控制锚与五项损失，V5-C 从零初始化策略，FP32 训练，禁用 TF32，确定性 Math SDPA。
- **Stage 0** 在 PPU 主机 CPU 上[九项单测](../env/e2e/test_v5d.py)全部通过。260 组参数重复反传梯度逐位一致。额外单帧真实缓存与标签的 CPU 反传第 3 步，137 个有参数的子模块均有非零梯度。
- **Stage 1** [门禁](../work_dirs/e2e/navsim_v5d_surf_field/gate/summary.json)通过。3,200 帧中 64 帧在线回放逐位相同。730 个日志，远距地面和高层覆盖帧占 95.44% 和 99.78%。物理卡 4–7 的 100 步均有限，总损失首末 20 步均值 37.7011 → 36.8115，137 个有参数的模块均出现非零梯度。全黑 / 零深度有 10 / 9 帧改选。单卡峰值分配 12.036 GiB，第 11–100 步中位 0.791 s。无正式评测结论。

- **Stage 2 已明确早停**。2026-12-18 16:07 北京时间按用户指令在第 29,151 步（Ep11 第 2,551 步）结束，Ep11 未验证。完整 10 轮 val 的最佳 EMA 为 Ep9，PDMS 0.881959。核验训练、验证分片、最佳及末轮权重后写入 `train/early_stop.json` 和 `train/completed.json`，原始退出码保留。只用完整 val 选轮。
- **Ep9 回放与验证诊断**。PPU 4–7 已完成[并行回放](../env/e2e/v5d/replay.sh)。[val 的 18,179 帧](http://127.0.0.1:18761/research?run=v5d-ep9&split=val)已入库并通过深度校验（PDMS 0.881959，702 帧为零），全 64 候选官方 v1.1 评分已完成（`oracle_pdms 0.974858`，断层 `9.290 pp`，全池均分 `0.81880`，Road 全局/帧内 AUROC `0.8485 / 0.8857` 均高于 V4 的 `0.8260 / 0.8639`）。定量诊断见 [results.md](../reports/v5d_surf_field/results.md)，暴露四大问题：离线零增强过拟合、单帧动静态时空错配、安全头 logit 漂移（`mean z_col 3.07→8.99`，NC=0 帧 85.7% `C≥0.99`）及全系列共有的安全-行程负相关偏置（`z_road` 与 4s 行程 `r=−0.3847`）。navtest PDMS 0.890759、单阶段 EPDMS 0.884132，navhard 双阶段 EPDMS 0.374027。三路验收与 replay 退出码均为 0。

## NAVSIM V4-L 量产高分大 BEV 版本（8×5090 已完训并完成三项评测）

- 规格：前视 `1280×736` + 七周视 `640×368`（等比缩放+最小裁切写入内参 `K`）；BEV `x ∈ [-52, 100)` m、`y ∈ [-52, 52)` m、0.5 m → `304×208`；LID 128 bins（1–108 m）；ResNet-50 `frozen_stages=1` + `norm_eval=True` + `with_cp=True` + `CustomFPN(C3-C5→s16)`；`CM_DepthNet` 沿用 8 摄联合 `BN1d` + `SplitBatchNorm2d`；Temporal Fusion 增加 `DWConv 5×5` 残差；BEV Encoder 瘦身为 `[128, 256, 512]`；`global_downsample` 16× 下采样至 `13×19 = 247` tokens。
- 源码与配置：[navsim_planner_v4l.py](../mmdet3d/models/navsim_planner_v4l.py)、[navsim_v4l.json](../configs/e2e/navsim_v4l.json)、[v4l_data.py](../env/e2e/v4l_data.py)、[v4l_runtime.py](../env/e2e/v4l_runtime.py)、[test_v4l.py](../env/e2e/test_v4l.py)、[v4l_train.py](../env/e2e/v4l_train.py)。已与 5090 核对以上六个文件及 [CustomFPN](../mmdet3d/models/necks/fpn.py) 的 SHA256。单测复用 5090 V4 依赖，控制锚点读取 `anchors`，CustomFPN 修正稀疏输出层索引。
- **Stage 0**：5090 上 `source env/cuda5090-env.sh` 后运行 `python -m env.e2e.test_v4l`，退出码 0，日志 `work_dirs/e2e/navsim_v4l/stage0.log`。合成输入 batch=2（前摄 ASPP 池化后训练态 BN 需要多个样本），未加载预训练权重。LID 最大反解误差 1.42e−14，主干冻结、CUDA 前反向与优化器分组检查通过，BEV 为 2×256×208×304，全局 247 tokens。单卡 4 帧真实样本完成前反向和 AdamW 更新，可训练参数都有梯度，峰值分配 12.36 GiB。V4 参考评分在 CPU 复算 4 帧通过。
- **[Stage 1 实测](../reports/v4l_large_bev/v4l_large_bev.md#2-真实数据-100-步门禁)**：8×4，seed 0，100 步无 NaN、Inf、OOM，首末 20 步总损失 39.5987 → 38.0781，深度 6.0028 → 5.6348。前摄 / 全摄置黑最大偏移 5.984 / 6.666 m。单卡最大分配 13.373 GiB，第 11–100 步中位 1.197 s。首次多卡重入反传报错后，门禁与训练均采用静态图 DDP。实际代码以 `work_dirs/e2e/navsim_v4l/source.sha256` 为准。
- **正式训练**　[原入口](../env/e2e/v4l_run.sh)在 8×5090 上完成 12 轮 31,920 步，退出码 0。Ep2/4/6/7/8/9 完整 18,179 帧 EMA PDMS 分别为 0.880794 / 0.890589 / 0.896493 / 0.896802 / 0.896336 / 0.897559。Ep10–12 为 0.895705、0.895758、0.895585，Ep11 微升，未触发早停，最佳 Ep9。已核验逐轮分数和权重摘要。[外部监控](../env/e2e/navcart/watch.py)只在相邻两次严格下降且落盘核验后触发早停。Ep9 EMA 的 navtest 12,146 帧 PDMS 0.901981、单阶段 EPDMS 0.894255、全候选 Oracle PDMS 0.982975、navhard 双阶段 EPDMS 0.407553，回放注册通过。
- **端侧导出**：[五个随机权重 ONNX 图](../onnx/README.md) 为 FP32 opset 17，固定一套相机标定，静态形状、零自定义算子。单窗口 CPU 对拍选轨均为 56，最大单坐标差 4.77e−7 m。未上板，未测 QNN 或时延。
- [道路监督覆盖](../reports/v4l_large_bev/v4l_large_bev.md#1-大-bev-下的道路监督覆盖)：76 m 缓存覆盖全部 103,288 条真值；6,610,432 条初始候选有 87 条末段越界，均在 vx ≥15 m/s 的训练帧。V4-L 和 Navcart 的 BEV 前界 100 m、横向 ±52 m，旧 SDF 圆心有效前界 75.875 m、横向 ±35.875 m。越界点不计道路损失或违规，以上统计未覆盖精修候选。V4 Ep8 精修轨迹核对及独立扩域见本页 V4.1。

## V4L-Navcart 统一八摄部署实验

- [独立配置](../configs/e2e/navsim_v4l_navcart.json)与[成本核算](../reports/v4l_navcart/v4l_navcart.md#2-统一八摄与部署验证)。四帧八摄统一 960×560，其中有效 960×552，按原几何上下各补 4 行。联合 R50、C4/C5 FPN、256 通道 DepthNet，保留 128 桶、原 BEV、64 候选及三轮精修。整窗稠密计算 2.090 TMAC，参数 60,890,595。
- [无人值守流程](../env/README.md#v4-l-与-v4l-navcart-无人值守流程)在 8×5090 运行。Navcart 八卡 100 步门禁通过，单卡峰值分配 15.67 GiB，中位 1.332 s/步。已完成 10 轮，最佳 Ep9 EMA。navtrain-val PDMS 0.895202，navtest PDMS 0.901929、单阶段 EPDMS 0.895209，navhard 双阶段 EPDMS 0.385833。
- **8797 部署开发**　[本机 Ep6 EMA](../onnx/models/V4L-Navcart/ep6_ema/manifest.json) 固定使用 `epoch_6.pth` 的 EMA，与未训练 `preview/` 和最终 `best/` 分开。FP32 opset 17 单图，随附四套标定、7 个真实窗口及参考输出，服务器 ORT 1.23.2 和本机 8797 环境 ORT 1.17.1 均与 PyTorch 7/7 同选，本机清单与全部文件 SHA256 一致。见[复核方法](../onnx/README.md)和[部署提示词](../temp/deliverables/V4L-Navcart_8797_prompt.md)。未做 Navcart 的 QNN 编译或实板验证。

## NAVSIM V4-B 逐时刻道路余量回归 + 控制空间反事实偏移（Stage 2 完成）

- [配置](../configs/e2e/navsim_v4b_road_margin.json)只将 `val_epochs` 和 `official_epochs` 扩为 1–12 轮。训练超参不变。服务器基线 `61d4298b`，V4-B 工作区实际源码以 `work_dirs/e2e/navsim_v4b_road_margin/{train,acceptance}/source.sha256` 为准。
- [损失与推理](../mmdet3d/models/fbbev/planner_head/navsim_v4b_road_margin.py)将逐步真值截断到 [−2, 2] m，取有效步最小值作为整轨真值，两项 MAE 均使用截断真值。道路 logit 为 `gamma * (road_M_hat - m_offset)`。[离线脚本](../env/e2e/v4b_eval.py)在副本上显式重写第 0 通道，离线通道置为 NaN 后 16 组×2 帧与模型选轨 32/32 一致。超界和无效步合成测试中，预测命中截断真值时两项损失、两项 MAE 均为 0。
- **Stage 0 单元测试（RTX 5090，`work_dirs/e2e/navsim_v4b_road_margin/stage0_units.json`）**：4/4 PASS。非对称 Mask 隔离最大误差 FP32 `2.98e-6`、BF16 `3.34e-6`；`L_road_scorer` 对 Planner 梯度严格 `0.0`，对 BEV/Scorer 非零，Planner `loss_road` 经 RK2 正常反传；8 帧真实训练 batch 反事实违规率 `56.91%`（主候选 `36.13%`），RK2 中点航向误差 `4.05e-6 rad`；推理态 `StepMarginPhysicalScorer`（`N=64`）成功导出 ONNX opset 17（556 节点、零自定义算子、无 96 维与注意力掩码）。
- **Stage 1 100 步门禁（8× RTX 5090，NCCL，8×4=32，视觉 BF16 + 物理/Scorer/损失 FP32，`work_dirs/e2e/navsim_v4b_road_margin/gate_100/summary.json`）**：零 NaN/Inf；总损失 `41.93 → 40.11`，`L_step` `0.9655 → 0.7839`，`L_min` `1.3653 → 1.0731`，`L_rank` `1.6118 → 0.6836`，`road_step_mae_boundary` `0.4414 → 0.4157 m`（step 100 `0.3523 m`），末 20 步 `road_geom_auroc = 0.8732`；共享 BEV 梯度范数 `road_scorer 0.0151` vs `ch_imit_scorer 0.0164`（比 `0.918`）vs `planner_total 0.0294`（比 `0.514`），`scorer_total 0.0226`（对齐 V4 基线 `0.0241`）；32 帧盲驾测试全黑图像最大位移 `35.72 m`（30/32 改选）、零 BEV 最大位移 `30.97 m`（31/32 改选）；峰值显存 `9,760 MiB`（分配）/ `10,444 MiB`（预留）。
- **Stage 2** 已在 8× RTX 5090 完成 12 轮、31,920 步，EMA 更新次数一致，退出码 0。seed 0，8×4，训练 85,109 帧，各步损失与裁剪前梯度范数均有限。[逐轮验证](../reports/v4b_road_margin/v4b_road_margin.md#1-默认参数逐轮验证)每轮 18,179 帧，默认 (6.0, 0.20 m) 选出 Ep7 EMA，PDMS 0.894285。服务器 `work_dirs/e2e/navsim_v4b_road_margin/train/` 的 `best.pth` 指向 Ep7，另保留 `epoch_8.pth`（0.893799），已核验两份 SHA256。
- **验证集标定** 只在 Ep7 上比较 [16 组参数](../eval_results/e2e/navsim_v4b_road_margin/calibration.json)，最优 (6.0, 0.00 m) 验证 PDMS 0.896199，4,612 帧改选。DAC=0 从 273 帧增至 285 帧，新增 42、挽回 30。12 轮及网格均从逐帧分数复算通过。
- **navtest** [导出脚本](../env/e2e/v4b_stage2.py)重载时显式冻结 EMA，8 卡共 32 帧验证回放的选轨、位姿、整轨余量、安全分和总分均完全一致。验证结果及标定哈希保持不变。两端评测均退出 0。
- **[双档结果](../reports/v4b_road_margin/v4b_road_margin.md#3-navtest-双档评测)** 在 136 个日志、12,146 个同帧样本中，Ep7 默认参数的 v1.1 PDMS / v2 单阶段 EPDMS 为 0.900801 / 0.888698，验证集标定为 0.901799 / 0.893499。2,611 帧改选。[DAC 零分审计](../eval_results/e2e/navsim_v4b_road_margin/navtest/dac_audit.csv)两版逐帧一致，167 → 187，新增 30、挽回 10、净增 20。逐帧复算通过。未用 navtest 选轮或调参。
- **[V4-B 与 V4 配对对照](../reports/v4b_road_margin/v4b_road_margin.md#4-v4-b-与-v4-的-navtest-分项对照)**　V4-B Ep7 标定档相对 V4 Ep8 的 navtest PDMS / 单阶段 EPDMS 差为 +0.140 / +0.030 个百分点，按日志配对的 95% 区间均跨零。默认档 DAC 少 31 帧零分，但 EP、LK、EC 下降，单阶段 EPDMS 差 −0.450 个百分点。
- **[navhard 双阶段](../reports/v4b_road_margin/v4b_road_margin.md#5-navhard-双阶段反应式评测)**　复用 V4 的反应式 IDM、场景映射和缓存，32 帧官方交叉核验及 5,912 帧全量均通过，6 个步骤退出码均为 0。V4-B 默认 / 标定为 0.398206 / 0.399518，均 13/225 个零分场景。V4 为 0.420220，11/225。标定档双阶段差 −2.070 [−4.599, +0.644] 个百分点，第二阶段加权 NC / TTC 差 −2.301 / −2.955。见[配对统计](../eval_results/e2e/navsim_v4b_road_margin/paired_v4.csv)和[分项图](../figure/e2e/navsim_epdms_navtest/v4b_vs_v4.svg)。未做测试集选优。
- **[Ep7 离线诊断](../reports/v4b_road_margin/v4b_road_margin.md#6-冻结-ep7-的道路映射诊断)**　在完整 val 上[锁定 42 组平顶与 9 组负偏置各自最优参数](../eval_results/e2e/navsim_v4b_plateau/lock.json)，两档 val PDMS 0.895328 / 0.896129，navtest EPDMS 0.892380 / 0.893751，navhard 双阶段 0.369150 / 0.374075。平顶相对 V4 的加权第二阶段 NC、TTC、DAC 差 −1.621、−2.510、−3.958 个百分点。以平均后继权重比较同画面，NC、TTC 均仍下降。
- **[偏移碰撞审计](../eval_results/e2e/navsim_v4b_plateau/paired.json)**　原标定相对 V4 的 ≥0.5 m 偏移 NC 零分新增 39、挽回 22。全量重放 39×64 条候选，33 帧有 NC=1、DAC=1、预测余量为正的备选，4 帧出现道路项逆转排名，平顶仅挽回 1 帧。其余 29 帧最强备选的最大非道路扣分有 26 帧来自模仿项。验证集真值 0 至 <0.25 m 时平均高估 9.15 cm。优先排查偏移动态避碰排序和 EC，尚不能由重排确定训练侧成因。

## NAVSIM V4-A 冻结 ConvNeXt-Small 主干对照（BN 修复版 Ep9 EMA 已完成三项评测）

- [327 条双方按距离加权的链](../reports/v4a_frozen_convnext/v4a_frozen_convnext.md#331-第一阶段终点如何改变后继权重)中，第二阶段 DAC 权重项下降 1.826 个百分点。固定后继交换终点坐标，纵向与横向分别贡献 −1.119、−0.707 个百分点。DAC 权重项最差 10 条有 8 条前移，未发现一致贴边趋势。

- NAVSIM V4、V4-A（含 frozen、stage4）、V4-B、V4-L、V4L-Navcart、V4 P1 和 V5-A/B/C/D、V5-D Temporal 的原始训练曾通过旧读取器读取碰撞和前向安全距离监督所用的 [V2-A 未来框缓存](../env/navsim/build_v2a_cache.py#L125)。按当前帧平面距离跨类别取最近 32 个有效目标，未来 4 秒按固定 ID 匹配 8 步，不补入新目标。仅有效步进入[几何损失与评分标签](../mmdet3d/models/fbbev/planner_head/navsim_v4_planner_head.py#L145)。抽查 12 个训练日志共 1,423 帧，有效掩码和框长宽与原始标注一致，包含行人、自行车及静态障碍物。另见 [nuScenes 缓存](../env/e2e/build_nuscenes_cache.py#L99)，仅取 `vehicle.*`。
- 用 V4 第 8 轮 EMA 已存候选按原四圆几何复算，按 val 清单日志首次出现顺序等距抽 12 个日志（955 帧）。383 帧当前有效目标超过 32 个。仅补回第 33 名及以后目标，9 帧共 60 条候选由无碰撞变为碰撞，均未被选中。再纳入未来各步全部有效标注，合计 29 帧 171 条候选改变（含 1 条已选轨迹）。仅核对几何标签，未测重训收益或官方指标变化。
- **修复前的训练在 Ep6 停止**（保留 `work_dirs/e2e/navsim_v4a_frozen/train/epoch_{1..5}.ckpt`、`best.ckpt` 及 `eval_results/e2e/navsim_v4a_frozen/epoch_{1..5}/`）。独立审计确认两处混分辨率 BN 统计失配根因：
  1. `DepthNet.bn`（`BatchNorm1d(27)`）因前摄（2× 焦距）与七摄（1× 焦距）拆分两次进入同一 BN，`running_var` 缺失组间方差，验证态 `fx/fy/cx` 偏移达 `+273σ / -246σ`，导致 Depth SE 饱和率 `97.27%`、Context SE 饱和率 `82.56%`。
  2. `DepthNet` 内部 13 个共享 `BatchNorm2d` 每 sweep 被调用两次（每步 8 次，`num_batches_tracked=106,400`），其中 ASPP `aspp4.bn`（dilation=18）前后摄方差比达 `5.77×`、`global_avg_pool.2` 方差比 `0.208×`（均值最大偏移 `4.53σ`）、`aspp3.bn` `2.16×`、`bn1` `2.01×`；`CustomFPN` 无 BN，`backward_projection.refine.1` 仅在融合 BEV 单次调用。
- **Ep5 EMA 离线分组 BN 复测**（256 训练 batch 校准，权重零改动，完整 18,179 帧 navtrain-val 官方 PDMS，`temp/v4a_ep5_grouped_bn_eval/`）：PDMS **`0.8775 → 0.8909`**（`+0.0134`），DAC `0.9645 → 0.9778`，零分帧 `803 → 562`（`-241`），高速段 `10–<12 m/s` 达 `0.8932`（超 V4 Ep8 `0.8810`）、`≥12 m/s` 达 **`0.8718`**（超 V4 Ep8 `0.8047` 达 `+0.0671`）；Depth SE 饱和率降至 `7.05%`、Context SE 降至 `0.85%`，32 帧全黑盲驾最大位移 `9.53 m → 13.11 m`。
- **代码修复与单测通过**：已在 [navsim_planner_v4a.py](../mmdet3d/models/navsim_planner_v4a.py) 实现 8 摄联合过单次 `BatchNorm1d(27)` + 相机 MLP/SE 生成，并用 `SplitBatchNorm2d` 隔离 `DepthNet` 13 个 `BatchNorm2d`（不改 `depth_net.py`）。[test_v4a_bn_fix.py](../env/e2e/test_v4a_bn_fix.py) 与 [test_v4a.py](../env/e2e/test_v4a.py) 核心不变量均在 PPU 实测通过。
- **BN 修复后重训已停止**。2026-12-17 13:32 按用户要求停止 `env/e2e/v4a_bnfix_train.py`，主进程和四个 rank 均已退出。最后一步为 Ep12 的全局第 31,515 步。完整验证 Ep1–11，最佳 Ep9 EMA（23,940 步）在 18,179 帧上 PDMS 0.897207，零分 496 帧。测试固定使用 `work_dirs/e2e/navsim_v4a_bnfix_frozen/train/epoch_9.ckpt` 的 EMA，对照 V4 Ep8。
- **[第 9 轮独立评测](../reports/v4a_frozen_convnext/v4a_frozen_convnext.md#3-第-9-轮-ema-与-v4-第-8-轮的独立对照)**。32 帧 val 回放与 32 帧 hard 官方交叉核验通过，七个步骤退出码均为 0。navtest 12,146 帧 PDMS / 单阶段 EPDMS 为 0.903635 / 0.895802，相对 V4 Ep8 +0.324 / +0.260 个百分点。零分 333 / 385 帧，V4 为 333 / 392 帧。≥10 m/s 验证集 PDMS 增益 +3.678 个百分点，测试集 +0.417，后者区间跨零。
- **[navhard 双阶段](../eval_results/e2e/navsim_v4a_bnfix_frozen/paired_v4.csv)**。5,912 帧、225 个场景，EPDMS 0.411883，零分 9 个场景。对 V4 差 −0.834 [−4.449, +3.037] 个百分点，第一阶段、共用平均权重的后继表现、权重变化分别贡献 +0.889、+0.173、−1.896。加权第二阶段 DAC 差 −2.785 个百分点。三项总分差的 95% 区间均跨零，保留 V4 Ep8 主线。
- 未冻结 Small 100 步门禁（`configs/e2e/navsim_v4a.json`）保留为对照，证据在 `work_dirs/e2e/navsim_v4a/gate/`。详见 [v4a_frozen_convnext.md](../reports/v4a_frozen_convnext/v4a_frozen_convnext.md)。

<!-- V4A-AUTO:BEGIN -->
原版冻结门禁已结束。放行记录见 `work_dirs/e2e/navsim_v4a/auto/decision.json`。
<!-- V4A-AUTO:END -->

## 已完结主线实验汇总

| 版本 | 配置 | 状态 | val PDMS | navtest PDMS | v2 单阶段 EPDMS | navhard 双阶段 | 关键产物目录 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **V5-C** | `configs/e2e/navsim_v5c_latent.json` | 12 轮完成并验收 | 0.8776 (Ep7) | 0.8879 | 0.8752 | — | `work_dirs/e2e/navsim_v5c_scratch/` |
| **V5-B** | `configs/e2e/navsim_v5b_shell.json` | Ep10 按指令停止（保留缓存与 Ep7/9） | 0.8671 (Ep7) | — | — | — | `work_dirs/e2e/navsim_v5b_shell/` |
| **V5-A** | `configs/e2e/navsim_v5a_ego3d.json` | 12 轮完成并验收 | 0.8720 (Ep7) | 0.8795 | 0.8691 | — | `work_dirs/e2e/navsim_v5a_ego3d/eight_cam/` |
| **V4-A** | `configs/e2e/navsim_v4a_frozen.json` | BN 修复，Ep12 按指令停止，Ep9 EMA | 0.8972 | 0.9036 | 0.8958 | 0.4119 | `work_dirs/e2e/navsim_v4a_bnfix_frozen/` |
| **V4-B** | `configs/e2e/navsim_v4b_road_margin.json` | Ep7 EMA 默认 / 验证集标定 | 0.8943 / 0.8962 | 0.9008 / 0.9018 | 0.8887 / 0.8935 | 0.3982 / 0.3995 | `work_dirs/e2e/navsim_v4b_road_margin/` |
| **V4** | `configs/e2e/navsim_v4_kinematic.json` | Ep8 EMA | 0.8946 | 0.9004 | 0.8932 | **0.4202** | `work_dirs/e2e/navsim_v4_kinematic/` |
| **V3-A** | `configs/e2e/navsim_v3_potential.json` | 12 轮完成并验收（Ep8 EMA） | 0.8823 | 0.8816 | 0.8788 | 0.3804 | `work_dirs/e2e/navsim_v3_potential/` |
| **V2 Listwise v1** | `configs/e2e/navsim_depth_listwise_scorer.json` | 8 轮完成并验收（Ep5 EMA） | 0.8818 | 0.8877 | 0.8328 | — | `work_dirs/e2e/navsim_depth_listwise_scorer/` |
| **V2 Depth** | `configs/e2e/navsim_depth.json` | 完整训练与评测 | 0.8694 | 0.8817 | 0.8789 | — | `work_dirs/e2e/navsim_depth_train/` |
| **V2 Base** | `configs/e2e/navsim_base.json` | 完整训练与评测 | — | 0.8841 | 0.8812 | 0.3335 | `work_dirs/e2e/navsim_base_train/` |
| **V2-A（历史对照）** | `configs/navsim/bev_planner_v2a.json` | 含辅助头历史对照 | — | 0.8863 | 0.8836 | 0.3760 | `work_dirs/navsim/v2a/full_train/` |

- **[V4 Ep8 冻结选轨 P0](../reports/v4_kinematic/v4_p0_scoring_audit.md)**　navtrain-val 18,179 帧原生同选，506 帧归零。NC=0 的 176 帧中 123 帧训练已标危险，21 帧训练与开环均通过，32 帧训练漏标但开环接触，其中 24 帧仅补全目标即能检出。474 帧有安全备选，373 帧安全分排错。温度 (1,1,2) 与模仿 Tanh B=0.40 联合最优 PDMS 0.894606 → 0.896567，零分 506 → 459，EP 下降 0.274 个百分点。日志五折折外 +0.164 个百分点。固定该算子加特权 GT 进度为 0.901212，联合网格上限 0.903777，均不可直接部署。仅 CPU 离线，保留默认配置。见 [复核入口](../env/e2e/p0_v4_audit/run.sh) 和 [全量切片](../eval_results/e2e/p0_v4_audit/grid.csv)。
- **[V4 Ep8 转弯跟踪诊断](../reports/v4_kinematic/v4_kinematic_and_epdms.md#25-规划转弯与仿真跟踪的动力学差异)**　navtest 单阶段 12,146 窗复核通过。各窗从当前日志状态独立起步，执行轨迹影响本窗 DAC/NC，相邻窗事后计算 EC，不传递位姿或轮角。规划行程 ≥8 m 且净转角 ≥30° 的 2,226 窗先外偏再补转，最小半径配对中位差 −2.15 m、峰值横向 jerk +0.471 m/s³。相对仅替换为规划位姿，正式跟踪全量 DAC 或 NC 扣分新增 120、挽回 64，明显转弯新增 33、挽回 35。用首段规划曲率假设初始轮角，转弯最大横差中位 0.635 → 0.200 m，扣分并集 74 → 69。另用过去约半秒真实位姿估轮角，全量 10,529 窗可估、1,617 窗回退，转弯最大横差中位 0.635 → 0.271 m。全量 DAC 扣分 198 → 179、NC 扣分 167 → 174，NC 差的日志配对区间跨零。仅仿真敏感性，未改正式评测。
- **V4 Ep8 与 V5-C Ep7 冻结候选诊断**已完成。[报告与研究决策](../reports/v5c_latent/v5c_latent.md#冻结-64-候选的三项诊断)和 [CPU 入口](../env/e2e/frozen64_pipeline.sh)。两版 20 组 navtest 重排逐对复核 EC 通过。λ=0.2 时 EPDMS 0.893201→0.902424、0.875156→0.885534，零分净增 12 / 24，只作敏感性分析。V4 val 越界赢家 118/334 训练判合规，112/118 开环过、跟踪失败。V5-C val 补跑规划头仅近似，navtest 无原始训练标签。V5-C 全池 v1.1 均分 0.81842 低于 V4 的 0.83660，综合 Top-5 上限反而更高。数据在 PPU 项目 `eval_results/e2e/frozen64/`，回放分片单独暂存于其 `replay/`，未发布。未训练或更改默认选轨。
- **V5-C 对 V4 的 navtest 核查**：单阶段 EPDMS 零分净增 163 帧（新增 364，挽回 201），按 NC = 1 且 DAC < 1 归类的净增为 118 帧。全候选 road AUROC 为 0.8594 对 0.8261，同帧排序差异区间跨零。2,516 个共同混合帧的道路加权类间距为 0.4727 对 0.2875，十箱 ECE 为 0.0961 对 0.0980。213 帧中相对最高 R 合规轨、最高 PDMS 的更高 R 合规轨，模仿项分别在 201、193 帧贡献最大正差。两版 22 组离线选轨与 v1.1 分数已复算，复用相同选轨的官方 v2 结果。V5-C 单变量扫描未显示稳定的 EPDMS 改善，保留默认选轨。见 [V5-C 零分与候选诊断及只读复核命令](../reports/v5c_latent/v5c_latent.md)。
- **V4 迁移 nuScenes**：`configs/e2e/nuscenes_v4_{kinematic,finetune}.json`。直推 Avg L2 `0.6037 m`；微调 3 轮 EMA 降至 **`0.3795 m`**（CR `0.1563%` / CCR `0.3321%`），续训至 6 轮早停，最佳仍为第 3 轮 EMA（`work_dirs/e2e/nuscenes_v4_kinematic/train/epoch_3.pth`）。见 [v4_nuscenes_transfer.md](../reports/v4_kinematic/v4_nuscenes_transfer.md)。
- **V1 FB-MMP & V0 BEV-Planner**：nuScenes 基线均已完成 12 轮训练与独立评测，见 [v1_fb_mmp/results.md](../reports/v1_fb_mmp/results.md) 与 [v0_bevplanner/baseline.md](../reports/v0_bevplanner/baseline.md)。
- **V4 导出与 SA8797P 部署**　[ONNX](../onnx/README.md) 的 NAVSIM Ep8、nuScenes Ep3 与 PyTorch 选轨分别一致 19/19、8/8。本地和服务器 `onnx/models/` 保留模型及同名 JSON（不入 Git）。仅 nuScenes Ep3 已在相邻工程 `8797_DirectE2E` 完成[实板合成回放](../../8797_DirectE2E/doc/板测推理时间报告.md)。固定输入各 5×20 次，单核、四核整图、四核分块平均 198.89、82.56、77.05 ms。附加对照发生 4 次复位，真实数据板端精度和长稳待验。见 [12 月 17 日周报](../reports/weekly/2026-12-17_onnx_8797_weekly.md)。

## 在线服务与工具

- **正式评测与交互回放**　本机 `bash env/evaluation/start_evaluation.sh` 连接 [18761/research](http://127.0.0.1:18761/research)。[查询与导入](../env/README.md#正式评测结果与场景分析)复用离线结果。已验 V4、V4-A、V4-B 默认和 V5-C 的 navtest，V4、V4-A 和 V4-B 默认/标定的 navhard，以及 V4 Ep8 val 的 18,179 帧和 8 帧旧归因。V4/V5-C 各 12,146 帧 EPDMS 为 0.893201/0.875156，零分 392/555，共同 191，新增 364、挽回 201，已存集合 `v5c-only`（主实验 v4）。navhard 450 原始和 5,462 合成输入，V4 双阶段 0.420220。原验证入口的 NAVSIM 与 nuScenes 样例回归通过。V4 连续评分归因仅验证了 CPU 梯度计算，V4-L/V5-D 导出增量尚未随完整评测验收。规划回放已按 10 Hz 重建评测交通，核对 NC、首次责任碰撞时刻及 v2 跟踪状态或 v1 PDMS，val、navtest、navhard 均已抽验。浏览器验证 navtest 上下文帧 `67abcf0964415891` 自动对照保留进度，V4/V4-L 分别在 3.7/3.6 s 撞到车辆 `64772b46be855998`。已验 4 s 八摄按实拍 2 Hz 最近时间戳播放、上下帧预取与地图按位姿重投影。对照叠加各自选轨、跟踪、Oracle 与上帧规划，缺评分不推算。NAVSIM 在线入口已统一，7 条旧验证任务通过接入检查。navhard 76 条日志的 5,462 个 S2 均与 S1 后第 8 个原帧同时间，均有 9 个参考时间点。按 76 条日志核对文件名，450 个 S1 及 450 个 S2 原日志参考窗口在 0–4 s 的 9 个时刻均有八路 JPEG，未全量解码。S2 样本 `0eea2180fbf7c0949` 起点与后续 8 组预览均已成功解码。S2 起点用合成图，后续相机标明为原日志参考，交通仍按本分支 IDM。浏览器验证 S2 示例 `2fb3e2d50e23c577b` 在 3.6 s 跳转和 4 s 终点，V4/V4-L 对同车的首次责任碰撞分别为 3.6/3.7 s。
- **navtest 坐标漂移**　`00fcad6d092c5e8e` 的 5 辆初始零速车在起点系 4 s 平均平移 (+0.68, −0.87) m，9 个原始时刻与评测回放中心误差 <0.04 mm。排除车旁区域后，高低两层激光背景分别配准均约 (+0.5, −0.9) m，疑似日志位姿或配准漂移。V4/V4-L 官方 3.1/2.9 s 撞到 `64772b46be855998`，固定自车跟踪轨迹、仅扣除背景平移后对该车最小间距分别 0.55–0.71/0.28–0.47 m。仅为单帧几何敏感性诊断，不改官方 NC。6 组完整 navtest 评测的 NC<1 去重 396 帧，按[双层背景配准](../env/README.md#navtest-碰撞帧的背景漂移筛查) ≥0.5 m 筛出 87 帧，3 帧证据不足。NC=0 为 54/339，NC=0.5 为 33/57。87 帧来自 13 条日志，56 帧在至少两个时刻均有至少两辆低速车印证。仅表示共现，未测全量 NC 翻转。
- **TensorBoard**：服务器常驻 `127.0.0.1:6006`（入口 `bash env/e2e/tensorboard.sh`，软链汇总在 `work_dirs/tensorboard/runs/`）。
