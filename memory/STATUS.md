# DirectE2E 当前状态

最后更新：2026-12-18。NAVSIM 主线保留 V4 Ep8。V4-B 已完成 8× RTX 5090 训练、标定、双档评测和 Ep7 纯 CPU 道路映射诊断，不追加同配方训练。V4-A 已停训并完成第 9 轮 EMA 三项评测。见 [报告索引](../reports/README.md) 和 [V4 跨平台验证](../reports/v4_kinematic/v4_kinematic_and_epdms.md#24-rtx-5090-八卡环境验证)。

V0–V5 的[完整训练模型设计拆解](../reports/README.md#完整训练模型的设计拆解)按算法放在各版本目录，共 15 份独立 HTML。每页含可切换前向与反向传播的 SVG 总图和模块图、Mermaid 源码、按调用顺序组织的函数精读、训练参数依据与数值推演。复用模块跨页链接到首次详解。

## NAVSIM V5-D 表面锚定双层三维场（PPU）

- [设计及实测](../reports/v5d_surf_field/design.md)对应[训练配置](../configs/e2e/navsim_v5d_surf_field.json)、[双教师特征提取](../env/e2e/build_v5d_cache.py)、[三维场](../mmdet3d/models/fbbev/planner_head/surface_field_v5d.py)、[规划与评分](../mmdet3d/models/fbbev/planner_head/surf_field_v5d_head.py)。独立缓存目录 `work_dirs/e2e/navsim_v5d_surf_field/cache/`，保留旧缓存。V4 控制锚与五项损失，V5-C 从零初始化策略，FP32 训练，禁用 TF32，确定性 Math SDPA。
- **Stage 0** 在 PPU 主机 CPU 上[九项单测](../env/e2e/test_v5d.py)全部通过。260 组参数重复反传梯度逐位一致。额外单帧真实缓存与标签的 CPU 反传第 3 步，137 个有参数的子模块均有非零梯度。
- **Stage 1** [门禁](../work_dirs/e2e/navsim_v5d_surf_field/gate/summary.json)通过。3,200 帧中 64 帧在线回放逐位相同。730 个日志，远距地面和高层覆盖帧占 95.44% 和 99.78%。物理卡 4–7 的 100 步均有限，总损失首末 20 步均值 37.7011 → 36.8115，137 个有参数的模块均出现非零梯度。全黑 / 零深度有 10 / 9 帧改选。单卡峰值分配 12.036 GiB，第 11–100 步中位 0.791 s。无正式评测结论。

- **Stage 2** 于 2026-12-17 16:04:31 北京时间通过 [stage2.sh](../env/e2e/v5d/stage2.sh) 启动。最后一次核查处于全量缓存构建阶段。用户要求停止跟踪，保留后台流水线。尚未核实正式训练首步或之后的结果。

## NAVSIM V4-L 量产高分大 BEV 版本（8×5090 100 步门禁通过，正式训练已启动）

- 规格：前视 `1280×736` + 七周视 `640×368`（等比缩放+最小裁切写入内参 `K`）；BEV `x ∈ [-52, 100)` m、`y ∈ [-52, 52)` m、0.5 m → `304×208`；LID 128 bins（1–108 m）；ResNet-50 `frozen_stages=1` + `norm_eval=True` + `with_cp=True` + `CustomFPN(C3-C5→s16)`；`CM_DepthNet` 沿用 8 摄联合 `BN1d` + `SplitBatchNorm2d`；Temporal Fusion 增加 `DWConv 5×5` 残差；BEV Encoder 瘦身为 `[128, 256, 512]`；`global_downsample` 16× 下采样至 `13×19 = 247` tokens。
- 源码与配置：[navsim_planner_v4l.py](../mmdet3d/models/navsim_planner_v4l.py)、[navsim_v4l.json](../configs/e2e/navsim_v4l.json)、[v4l_data.py](../env/e2e/v4l_data.py)、[v4l_runtime.py](../env/e2e/v4l_runtime.py)、[test_v4l.py](../env/e2e/test_v4l.py)、[v4l_train.py](../env/e2e/v4l_train.py)。已与 5090 核对以上六个文件及 [CustomFPN](../mmdet3d/models/necks/fpn.py) 的 SHA256。单测复用 5090 V4 依赖，控制锚点读取 `anchors`，CustomFPN 修正稀疏输出层索引。
- **Stage 0**：5090 上 `source env/cuda5090-env.sh` 后运行 `python -m env.e2e.test_v4l`，退出码 0，日志 `work_dirs/e2e/navsim_v4l/stage0.log`。合成输入 batch=2（前摄 ASPP 池化后训练态 BN 需要多个样本），未加载预训练权重。LID 最大反解误差 1.42e−14，主干冻结、CUDA 前反向与优化器分组检查通过，BEV 为 2×256×208×304，全局 247 tokens。单卡 4 帧真实样本完成前反向和 AdamW 更新，可训练参数都有梯度，峰值分配 12.36 GiB。V4 参考评分在 CPU 复算 4 帧通过。
- **[Stage 1 实测](../reports/v4l_large_bev/v4l_large_bev.md#2-真实数据-100-步门禁)**：8×4，seed 0，100 步无 NaN、Inf、OOM，首末 20 步总损失 39.5987 → 38.0781，深度 6.0028 → 5.6348。前摄 / 全摄置黑最大偏移 5.984 / 6.666 m。单卡最大分配 13.373 GiB，第 11–100 步中位 1.197 s。首次多卡重入反传报错后，门禁与训练均采用静态图 DDP。实际代码以 `work_dirs/e2e/navsim_v4l/source.sha256` 为准。
- **正式训练**　[原入口](../env/e2e/v4l_run.sh)在 8×5090 上运行至第 10 轮，最多 12 轮。Ep2/4/6/7/8/9 完整 18,179 帧 EMA PDMS 分别为 0.880794 / 0.890589 / 0.896493 / 0.896802 / 0.896336 / 0.897559。当前最佳 Ep9，下降计数归零。已核验逐轮分数和权重摘要。[外部监控](../env/e2e/navcart/watch.py)只在相邻两次严格下降且落盘核验后触发早停。后续评测由下述调度器接管。
- **端侧导出**：[五个随机权重 ONNX 图](../onnx/README.md) 为 FP32 opset 17，固定一套相机标定，静态形状、零自定义算子。单窗口 CPU 对拍选轨均为 56，最大单坐标差 4.77e−7 m。未上板，未测 QNN 或时延。
- [道路监督覆盖](../reports/v4l_large_bev/v4l_large_bev.md#1-大-bev-下的道路监督覆盖)：76 m 缓存覆盖全部 103,288 条真值；6,610,432 条初始候选有 87 条末段越界，均在 vx ≥15 m/s 的训练帧，当前保留原缓存。

## V4L-Navcart 统一八摄部署实验

- [独立配置](../configs/e2e/navsim_v4l_navcart.json)与[成本核算](../reports/v4l_large_bev/v4l_large_bev.md#3-v4l-navcart-统一八摄与部署验证)。四帧八摄统一 960×560，其中有效 960×552，按原几何上下各补 4 行。联合 R50、C4/C5 FPN、256 通道 DepthNet，保留 128 桶、原 BEV、64 候选及三轮精修。整窗稠密计算 2.090 TMAC，参数 60,890,595。
- 实际输入几何、CPU 前反向、合成后继场景读取、两侧缓存及调度单测通过。个人电脑 `onnx/models/V4L-Navcart/preview/` 已核验未训练图，SHA256 为 `e3aaa4d4866a0aff29f0e02d990dda9f5793ec79ad16f3990e91f22e742a2758`，ORT 与 PyTorch 7/7 同选。尚未做 QNN 编译或实板测试。
- [无人值守流程](../env/README.md#v4-l-与-v4l-navcart-无人值守流程)已运行，当前等待 V4-L 结束。两版正式评测、Navcart 八卡门禁和训练、最佳 EMA 导出及最终同步均待执行。原始状态在服务器 `work_dirs/e2e/navsim_v4l_navcart/auto/state.json`，先查状态再操作。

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

## NAVSIM V4-A 混分辨率视觉对照（BN 修复版 Ep9 EMA 已完成三项评测）

- [327 条双方按距离加权的链](../reports/v4a_mixed_res/v4a_mixed_res.md#331-第一阶段终点如何改变后继权重)中，第二阶段 DAC 权重项下降 1.826 个百分点。固定后继交换终点坐标，纵向与横向分别贡献 −1.119、−0.707 个百分点。DAC 权重项最差 10 条有 8 条前移，未发现一致贴边趋势。

- V4 / V4-A 的碰撞和前向安全距离监督沿用 [V2-A 未来框缓存](../env/navsim/build_v2a_cache.py#L125)。按当前帧平面距离跨类别取最近 32 个有效目标，未来 4 秒按固定 ID 匹配 8 步，不补入新目标。仅有效步进入[几何损失与评分标签](../mmdet3d/models/fbbev/planner_head/navsim_v4_planner_head.py#L145)。抽查 12 个训练日志共 1,423 帧，有效掩码和框长宽与原始标注一致，包含行人、自行车及静态障碍物。另见 [nuScenes 缓存](../env/e2e/build_nuscenes_cache.py#L99)，仅取 `vehicle.*`。
- 用 V4 第 8 轮 EMA 已存候选按原四圆几何复算，按 val 清单日志首次出现顺序等距抽 12 个日志（955 帧）。383 帧当前有效目标超过 32 个。仅补回第 33 名及以后目标，9 帧共 60 条候选由无碰撞变为碰撞，均未被选中。再纳入未来各步全部有效标注，合计 29 帧 171 条候选改变（含 1 条已选轨迹）。仅核对几何标签，未测重训收益或官方指标变化。
- **修复前的训练在 Ep6 停止**（保留 `work_dirs/e2e/navsim_v4a_frozen/train/epoch_{1..5}.ckpt`、`best.ckpt` 及 `eval_results/e2e/navsim_v4a_frozen/epoch_{1..5}/`）。独立审计确认两处混分辨率 BN 统计失配根因：
  1. `DepthNet.bn`（`BatchNorm1d(27)`）因前摄（2× 焦距）与七摄（1× 焦距）拆分两次进入同一 BN，`running_var` 缺失组间方差，验证态 `fx/fy/cx` 偏移达 `+273σ / -246σ`，导致 Depth SE 饱和率 `97.27%`、Context SE 饱和率 `82.56%`。
  2. `DepthNet` 内部 13 个共享 `BatchNorm2d` 每 sweep 被调用两次（每步 8 次，`num_batches_tracked=106,400`），其中 ASPP `aspp4.bn`（dilation=18）前后摄方差比达 `5.77×`、`global_avg_pool.2` 方差比 `0.208×`（均值最大偏移 `4.53σ`）、`aspp3.bn` `2.16×`、`bn1` `2.01×`；`CustomFPN` 无 BN，`backward_projection.refine.1` 仅在融合 BEV 单次调用。
- **Ep5 EMA 离线分组 BN 复测**（256 训练 batch 校准，权重零改动，完整 18,179 帧 navtrain-val 官方 PDMS，`temp/v4a_ep5_grouped_bn_eval/`）：PDMS **`0.8775 → 0.8909`**（`+0.0134`），DAC `0.9645 → 0.9778`，零分帧 `803 → 562`（`-241`），高速段 `10–<12 m/s` 达 `0.8932`（超 V4 Ep8 `0.8810`）、`≥12 m/s` 达 **`0.8718`**（超 V4 Ep8 `0.8047` 达 `+0.0671`）；Depth SE 饱和率降至 `7.05%`、Context SE 降至 `0.85%`，32 帧全黑盲驾最大位移 `9.53 m → 13.11 m`。
- **代码修复与单测通过**：已在 [navsim_planner_v4a.py](../mmdet3d/models/navsim_planner_v4a.py) 实现 8 摄联合过单次 `BatchNorm1d(27)` + 相机 MLP/SE 生成，并用 `SplitBatchNorm2d` 隔离 `DepthNet` 13 个 `BatchNorm2d`（不改 `depth_net.py`）。[test_v4a_bn_fix.py](../env/e2e/test_v4a_bn_fix.py) 与 [test_v4a.py](../env/e2e/test_v4a.py) 核心不变量均在 PPU 实测通过。
- **BN 修复后重训已停止**。2026-12-17 13:32 按用户要求停止 `env/e2e/v4a_bnfix_train.py`，主进程和四个 rank 均已退出。最后一步为 Ep12 的全局第 31,515 步。完整验证 Ep1–11，最佳 Ep9 EMA（23,940 步）在 18,179 帧上 PDMS 0.897207，零分 496 帧。测试固定使用 `work_dirs/e2e/navsim_v4a_bnfix_frozen/train/epoch_9.ckpt` 的 EMA，对照 V4 Ep8。
- **[第 9 轮独立评测](../reports/v4a_mixed_res/v4a_mixed_res.md#3-第-9-轮-ema-与-v4-第-8-轮的独立对照)**。32 帧 val 回放与 32 帧 hard 官方交叉核验通过，七个步骤退出码均为 0。navtest 12,146 帧 PDMS / 单阶段 EPDMS 为 0.903635 / 0.895802，相对 V4 Ep8 +0.324 / +0.260 个百分点。零分 333 / 385 帧，V4 为 333 / 392 帧。≥10 m/s 验证集 PDMS 增益 +3.678 个百分点，测试集 +0.417，后者区间跨零。
- **[navhard 双阶段](../eval_results/e2e/navsim_v4a_bnfix_frozen/paired_v4.csv)**。5,912 帧、225 个场景，EPDMS 0.411883，零分 9 个场景。对 V4 差 −0.834 [−4.449, +3.037] 个百分点，第一阶段、共用平均权重的后继表现、权重变化分别贡献 +0.889、+0.173、−1.896。加权第二阶段 DAC 差 −2.785 个百分点。三项总分差的 95% 区间均跨零，保留 V4 Ep8 主线。
- 未冻结 Small 100 步门禁（`configs/e2e/navsim_v4a.json`）保留为对照，证据在 `work_dirs/e2e/navsim_v4a/gate/`。详见 [v4a_mixed_res.md](../reports/v4a_mixed_res/v4a_mixed_res.md)。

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

- **V4 Ep8 与 V5-C Ep7 冻结候选诊断**已完成。[报告与研究决策](../reports/v5c_latent/v5c_latent.md#冻结-64-候选的三项诊断)和 [CPU 入口](../env/e2e/frozen64_pipeline.sh)。两版 20 组 navtest 重排逐对复核 EC 通过。λ=0.2 时 EPDMS 0.893201→0.902424、0.875156→0.885534，零分净增 12 / 24，只作敏感性分析。V4 val 越界赢家 118/334 训练判合规，112/118 开环过、跟踪失败。V5-C val 补跑规划头仅近似，navtest 无原始训练标签。V5-C 全池 v1.1 均分 0.81842 低于 V4 的 0.83660，综合 Top-5 上限反而更高。数据在 PPU 项目 `eval_results/e2e/frozen64/`，回放分片单独暂存于其 `replay/`，未发布。未训练或更改默认选轨。
- **V5-C 对 V4 的 navtest 核查**：单阶段 EPDMS 零分净增 163 帧（新增 364，挽回 201），按 NC = 1 且 DAC < 1 归类的净增为 118 帧。全候选 road AUROC 为 0.8594 对 0.8261，同帧排序差异区间跨零。2,516 个共同混合帧的道路加权类间距为 0.4727 对 0.2875，十箱 ECE 为 0.0961 对 0.0980。213 帧中相对最高 R 合规轨、最高 PDMS 的更高 R 合规轨，模仿项分别在 201、193 帧贡献最大正差。两版 22 组离线选轨与 v1.1 分数已复算，复用相同选轨的官方 v2 结果。V5-C 单变量扫描未显示稳定的 EPDMS 改善，保留默认选轨。见 [V5-C 零分与候选诊断及只读复核命令](../reports/v5c_latent/v5c_latent.md)。
- **V4 迁移 nuScenes**：`configs/e2e/nuscenes_v4_{kinematic,finetune}.json`。直推 Avg L2 `0.6037 m`；微调 3 轮 EMA 降至 **`0.3795 m`**（CR `0.1563%` / CCR `0.3321%`），续训至 6 轮早停，最佳仍为第 3 轮 EMA（`work_dirs/e2e/nuscenes_v4_kinematic/train/epoch_3.pth`）。见 [v4_nuscenes_transfer.md](../reports/v4_kinematic/v4_nuscenes_transfer.md)。
- **V1 FB-MMP & V0 BEV-Planner**：nuScenes 基线均已完成 12 轮训练与独立评测，见 [v1_fb_mmp/results.md](../reports/v1_fb_mmp/results.md) 与 [v0_bevplanner/baseline.md](../reports/v0_bevplanner/baseline.md)。
- **V4 导出与 SA8797P 部署**　[ONNX](../onnx/README.md) 的 NAVSIM Ep8、nuScenes Ep3 与 PyTorch 选轨分别一致 19/19、8/8。本地和服务器 `onnx/models/` 保留模型及同名 JSON（不入 Git）。仅 nuScenes Ep3 已在相邻工程 `8797_DirectE2E` 完成[实板合成回放](../../8797_DirectE2E/doc/板测推理时间报告.md)。固定输入各 5×20 次，单核、四核整图、四核分块平均 198.89、82.56、77.05 ms。附加对照发生 4 次复位，真实数据板端精度和长稳待验。见 [12 月 17 日周报](../reports/weekly/2026-12-17_onnx_8797_weekly.md)。

## 在线服务与工具

- **正式评测与交互回放**　本机 `bash env/evaluation/start_evaluation.sh` 连接 [18761/research](http://127.0.0.1:18761/research)。[查询与导入](../env/README.md#正式评测结果与场景分析)复用离线结果。已验 V4、V4-A、V4-B 默认和 V5-C 的 navtest，V4、V4-A 和 V4-B 默认/标定的 navhard，以及 V4 Ep8 val 的 18,179 帧和 8 帧旧归因。V4/V5-C 各 12,146 帧 EPDMS 为 0.893201/0.875156，零分 392/555，共同 191，新增 364、挽回 201，已存集合 `v5c-only`（主实验 v4）。navhard 450 原始和 5,462 合成输入，V4 双阶段 0.420220。原验证入口的 NAVSIM 与 nuScenes 样例回归通过。V4 连续评分归因仅验证了 CPU 梯度计算，V4-L/V5-D 导出增量尚未随完整评测验收。
- **TensorBoard**：服务器常驻 `127.0.0.1:6006`（入口 `bash env/e2e/tensorboard.sh`，软链汇总在 `work_dirs/tensorboard/runs/`）。
