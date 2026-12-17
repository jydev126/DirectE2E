# DirectE2E 当前状态

最后更新：2026-12-17。NAVSIM 主线保留 V4 Ep8。V4-B 已完成 8× RTX 5090 训练、标定、双档评测和 Ep7 纯 CPU 道路映射诊断，不追加同配方训练。V4-A 使用原厂 PPU 物理 4–7。见 [报告索引](../reports/README.md) 和 [V4 跨平台验证](../reports/v4_kinematic/v4_kinematic_and_epdms.md#104-rtx-5090-八卡环境验证)。

V0–V5 的[完整训练模型设计拆解](../reports/README.md#完整训练模型的设计拆解)按算法放在各版本目录，共 15 份独立 HTML。每页含可切换前向与反向传播的 SVG 总图和模块图、Mermaid 源码、按调用顺序组织的函数精读、训练参数依据与数值推演。复用模块跨页链接到首次详解。

## NAVSIM V4-B 逐时刻道路余量回归 + 控制空间反事实偏移（Stage 2 完成）

- [配置](../configs/e2e/navsim_v4b_road_margin.json)只将 `val_epochs` 和 `official_epochs` 扩为 1–12 轮。训练超参不变。服务器基线 `61d4298b`，V4-B 工作区实际源码以 `work_dirs/e2e/navsim_v4b_road_margin/{train,acceptance}/source.sha256` 为准。
- [损失与推理](../mmdet3d/models/fbbev/planner_head/navsim_v4b_road_margin.py)将逐步真值截断到 [−2, 2] m，取有效步最小值作为整轨真值，两项 MAE 均使用截断真值。道路 logit 为 `gamma * (road_M_hat - m_offset)`。[离线脚本](../env/e2e/v4b_eval.py)在副本上显式重写第 0 通道，离线通道置为 NaN 后 16 组×2 帧与模型选轨 32/32 一致。超界和无效步合成测试中，预测命中截断真值时两项损失、两项 MAE 均为 0。
- **Stage 0 单元测试（RTX 5090，`work_dirs/e2e/navsim_v4b_road_margin/stage0_units.json`）**：4/4 PASS。非对称 Mask 隔离最大误差 FP32 `2.98e-6`、BF16 `3.34e-6`；`L_road_scorer` 对 Planner 梯度严格 `0.0`，对 BEV/Scorer 非零，Planner `loss_road` 经 RK2 正常反传；8 帧真实训练 batch 反事实违规率 `56.91%`（主候选 `36.13%`），RK2 中点航向误差 `4.05e-6 rad`；推理态 `StepMarginPhysicalScorer`（`N=64`）成功导出 ONNX opset 17（556 节点、零自定义算子、无 96 维与注意力掩码）。
- **Stage 1 100 步门禁（8× RTX 5090，NCCL，8×4=32，视觉 BF16 + 物理/Scorer/损失 FP32，`work_dirs/e2e/navsim_v4b_road_margin/gate_100/summary.json`）**：零 NaN/Inf；总损失 `41.93 → 40.11`，`L_step` `0.9655 → 0.7839`，`L_min` `1.3653 → 1.0731`，`L_rank` `1.6118 → 0.6836`，`road_step_mae_boundary` `0.4414 → 0.4157 m`（step 100 `0.3523 m`），末 20 步 `road_geom_auroc = 0.8732`；共享 BEV 梯度范数 `road_scorer 0.0151` vs `ch_imit_scorer 0.0164`（比 `0.918`）vs `planner_total 0.0294`（比 `0.514`），`scorer_total 0.0226`（对齐 V4 基线 `0.0241`）；32 帧盲驾测试全黑图像最大位移 `35.72 m`（30/32 改选）、零 BEV 最大位移 `30.97 m`（31/32 改选）；峰值显存 `9,760 MiB`（分配）/ `10,444 MiB`（预留）。
- **Stage 2** 已在 8× RTX 5090 完成 12 轮、31,920 步，EMA 更新次数一致，退出码 0。seed 0，8×4，训练 85,109 帧，各步损失与裁剪前梯度范数均有限。[逐轮验证](../reports/v4_kinematic/v4_kinematic_and_epdms.md#11-v4-b-逐时刻道路余量回归)每轮 18,179 帧，默认 (6.0, 0.20 m) 选出 Ep7 EMA，PDMS 0.894285。服务器 `work_dirs/e2e/navsim_v4b_road_margin/train/` 的 `best.pth` 指向 Ep7，另保留 `epoch_8.pth`（0.893799），已核验两份 SHA256。
- **验证集标定** 只在 Ep7 上比较 [16 组参数](../eval_results/e2e/navsim_v4b_road_margin/calibration.json)，最优 (6.0, 0.00 m) 验证 PDMS 0.896199，4,612 帧改选。DAC=0 从 273 帧增至 285 帧，新增 42、挽回 30。12 轮及网格均从逐帧分数复算通过。
- **navtest** [导出脚本](../env/e2e/v4b_stage2.py)重载时显式冻结 EMA，8 卡共 32 帧验证回放的选轨、位姿、整轨余量、安全分和总分均完全一致。验证结果及标定哈希保持不变。两端评测均退出 0。
- **[双档结果](../reports/v4_kinematic/v4_kinematic_and_epdms.md#113-navtest-双档评测)** 在 136 个日志、12,146 个同帧样本中，Ep7 默认参数的 v1.1 PDMS / v2 单阶段 EPDMS 为 0.900801 / 0.888698，验证集标定为 0.901799 / 0.893499。2,611 帧改选。[DAC 零分审计](../eval_results/e2e/navsim_v4b_road_margin/navtest/dac_audit.csv)两版逐帧一致，167 → 187，新增 30、挽回 10、净增 20。逐帧复算通过。未用 navtest 选轮或调参。
- **[V4-B 与 V4 配对对照](../reports/v4_kinematic/v4_kinematic_and_epdms.md#114-v4-b-与-v4-的-navtest-分项对照)**　V4-B Ep7 标定档相对 V4 Ep8 的 navtest PDMS / 单阶段 EPDMS 差为 +0.140 / +0.030 个百分点，按日志配对的 95% 区间均跨零。默认档 DAC 少 31 帧零分，但 EP、LK、EC 下降，单阶段 EPDMS 差 −0.450 个百分点。
- **[navhard 双阶段](../reports/v4_kinematic/v4_kinematic_and_epdms.md#115-navhard-双阶段反应式评测)**　复用 V4 的反应式 IDM、场景映射和缓存，32 帧官方交叉核验及 5,912 帧全量均通过，6 个步骤退出码均为 0。V4-B 默认 / 标定为 0.398206 / 0.399518，均 13/225 个零分场景。V4 为 0.420220，11/225。标定档双阶段差 −2.070 [−4.599, +0.644] 个百分点，第二阶段加权 NC / TTC 差 −2.301 / −2.955。见[配对统计](../eval_results/e2e/navsim_v4b_road_margin/paired_v4.csv)和[分项图](../figure/e2e/navsim_epdms_navtest/v4b_vs_v4.svg)。未做测试集选优。
- **[Ep7 离线诊断](../reports/v4_kinematic/v4_kinematic_and_epdms.md#116-冻结-ep7-的道路映射诊断)**　在完整 val 上[锁定 42 组平顶与 9 组负偏置各自最优参数](../eval_results/e2e/navsim_v4b_plateau/lock.json)，两档 val PDMS 0.895328 / 0.896129，navtest EPDMS 0.892380 / 0.893751，navhard 双阶段 0.369150 / 0.374075。平顶相对 V4 的加权第二阶段 NC、TTC、DAC 差 −1.621、−2.510、−3.958 个百分点。以平均后继权重比较同画面，NC、TTC 均仍下降。
- **[偏移碰撞审计](../eval_results/e2e/navsim_v4b_plateau/paired.json)**　原标定相对 V4 的 ≥0.5 m 偏移 NC 零分新增 39、挽回 22。全量重放 39×64 条候选，33 帧有 NC=1、DAC=1、预测余量为正的备选，4 帧出现道路项逆转排名，平顶仅挽回 1 帧。其余 29 帧最强备选的最大非道路扣分有 26 帧来自模仿项。验证集真值 0 至 <0.25 m 时平均高估 9.15 cm。优先排查偏移动态避碰排序和 EC，尚不能由重排确定训练侧成因。

## NAVSIM V4-A 混分辨率视觉对照（BN 修复后重训进行中）

- V4 / V4-A 的碰撞和前向安全距离监督沿用 [V2-A 未来框缓存](../env/navsim/build_v2a_cache.py#L125)。按当前帧平面距离跨类别取最近 32 个有效目标，未来 4 秒按固定 ID 匹配 8 步，不补入新目标。仅有效步进入[几何损失与评分标签](../mmdet3d/models/fbbev/planner_head/navsim_v4_planner_head.py#L145)。抽查 12 个训练日志共 1,423 帧，有效掩码和框长宽与原始标注一致，包含行人、自行车及静态障碍物。另见 [nuScenes 缓存](../env/e2e/build_nuscenes_cache.py#L99)，仅取 `vehicle.*`。
- 用 V4 第 8 轮 EMA 已存候选按原四圆几何复算，按 val 清单日志首次出现顺序等距抽 12 个日志（955 帧）。383 帧当前有效目标超过 32 个。仅补回第 33 名及以后目标，9 帧共 60 条候选由无碰撞变为碰撞，均未被选中。再纳入未来各步全部有效标注，合计 29 帧 171 条候选改变（含 1 条已选轨迹）。仅核对几何标签，未测重训收益或官方指标变化。
- **Ep6 训练已安全终止**（保留 `work_dirs/e2e/navsim_v4a_frozen/train/epoch_{1..5}.ckpt`、`best.ckpt` 及 `eval_results/e2e/navsim_v4a_frozen/epoch_{1..5}/`）。独立审计确认两处混分辨率 BN 统计失配根因：
  1. `DepthNet.bn`（`BatchNorm1d(27)`）因前摄（2× 焦距）与七摄（1× 焦距）拆分两次进入同一 BN，`running_var` 缺失组间方差，验证态 `fx/fy/cx` 偏移达 `+273σ / -246σ`，导致 Depth SE 饱和率 `97.27%`、Context SE 饱和率 `82.56%`。
  2. `DepthNet` 内部 13 个共享 `BatchNorm2d` 每 sweep 被调用两次（每步 8 次，`num_batches_tracked=106,400`），其中 ASPP `aspp4.bn`（dilation=18）前后摄方差比达 `5.77×`、`global_avg_pool.2` 方差比 `0.208×`（均值最大偏移 `4.53σ`）、`aspp3.bn` `2.16×`、`bn1` `2.01×`；`CustomFPN` 无 BN，`backward_projection.refine.1` 仅在融合 BEV 单次调用。
- **Ep5 EMA 离线分组 BN 复测**（256 训练 batch 校准，权重零改动，完整 18,179 帧 navtrain-val 官方 PDMS，`temp/v4a_ep5_grouped_bn_eval/`）：PDMS **`0.8775 → 0.8909`**（`+0.0134`），DAC `0.9645 → 0.9778`，零分帧 `803 → 562`（`-241`），高速段 `10–<12 m/s` 达 `0.8932`（超 V4 Ep8 `0.8810`）、`≥12 m/s` 达 **`0.8718`**（超 V4 Ep8 `0.8047` 达 `+0.0671`）；Depth SE 饱和率降至 `7.05%`、Context SE 降至 `0.85%`，32 帧全黑盲驾最大位移 `9.53 m → 13.11 m`。
- **代码修复与单测通过**：已在 [navsim_planner_v4a.py](../mmdet3d/models/navsim_planner_v4a.py) 实现 8 摄联合过单次 `BatchNorm1d(27)` + 相机 MLP/SE 生成，并用 `SplitBatchNorm2d` 隔离 `DepthNet` 13 个 `BatchNorm2d`（不改 `depth_net.py`）。[test_v4a_bn_fix.py](../env/e2e/test_v4a_bn_fix.py) 与 [test_v4a.py](../env/e2e/test_v4a.py) 核心不变量均在 PPU 实测通过。
- **12 轮正式训练进行中（2026-12-16 18:07 启动）**：`env/e2e/v4a_bnfix_train.py`，PPU 4–7 独占 NCCL，4×8=32，seed 0，从头初始化，含 EMA 与 `drop_count >= 2` 早停。`torchrun` PID `628324`（rank 0–3 PID `628381..628384`），目录 `work_dirs/e2e/navsim_v4a_bnfix_frozen/train/`，日志 `work_dirs/e2e/navsim_v4a_bnfix_frozen/train.log`，评测目录 `eval_results/e2e/navsim_v4a_bnfix_frozen/`。2026-12-17 09:53 核查训练进程及四个 rank 仍在运行，日志记录至 Ep10、25,500 步，最近记录数值有限；完整 val 已完成 Ep1–9，当前最佳 Ep9 EMA PDMS 0.897207（18,179 帧，零分 496），Ep8 为 0.897199（零分 473）。V4 Ep8 val PDMS 为 0.894606；尚无本次重训的 navtest 结果。
- 未冻结 Small 100 步门禁（`configs/e2e/navsim_v4a.json`）保留为对照，证据在 `work_dirs/e2e/navsim_v4a/gate/`。详见 [v4a_mixed_res.md](../reports/v4a_mixed_res/v4a_mixed_res.md)。

<!-- V4A-AUTO:BEGIN -->
真实样本单测通过。A 冻结参数更新为 0，Scorer 到前摄和七摄 FPN 梯度为 0.017642、0.015861。B 的 Stage 4 规划梯度为 75.4035，深度梯度为 0。
未冻结门禁没有权重快照。seed 0 初始态、原 rank 0 首批 8 帧的主干加权梯度范数为深度 3.8143、非深度 106.2961，余弦 -0.1192。
A 全冻结门禁未通过条件 4，末窗总损失 38.8090、深度 5.6838。
2026-12-16 用户人工放行方案 A 的条件 4。全摄置黑使 10/32 帧改选轨，最大偏移 4.7044 m，足以确认视觉支路参与选轨。末窗总损失 38.8090 对 38.7668，深度损失 5.6838 对 5.6829，均与未冻结组持平。峰值分配显存降至 10.70 GiB，减少 82.94%。保留 5.0 m 原阈值及自动判定，仅本次直接放行 A，不运行 B。
正式训练采用物理 4–7 独占 NCCL，4×8、seed 0、FP32 双 TF32。沿用 12 轮共 31,920 步，每轮保存 checkpoint 和完整验证结果。
选中 A 全冻结。正式训练目录为 `work_dirs/e2e/navsim_v4a_frozen/train/`，按完整 val 的 EMA PDMS 选优。
第 11–100 步实测 1.882 秒/步，按 2,660 步估计每轮训练 83.4 分钟，不含验证与保存。
最近核验阶段为 `train`，流水线 PID 324631。
训练启动器 PID 324688。前 20 步数值有限，前后各 10 步平均损失 40.6155 → 40.5672，与门禁逐步总损失最大差为 0.00069809。
门控决策和运行记录见 `work_dirs/e2e/navsim_v4a/auto/`。
<!-- V4A-AUTO:END -->

## 已完结主线实验汇总

| 版本 | 配置 | 状态 | val PDMS | navtest PDMS | v2 单阶段 EPDMS | navhard 双阶段 | 关键产物目录 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **V5-C** | `configs/e2e/navsim_v5c_latent.json` | 12 轮完成并验收 | 0.8776 (Ep7) | 0.8879 | 0.8752 | — | `work_dirs/e2e/navsim_v5c_scratch/` |
| **V5-B** | `configs/e2e/navsim_v5b_shell.json` | Ep10 按指令停止（保留缓存与 Ep7/9） | 0.8671 (Ep7) | — | — | — | `work_dirs/e2e/navsim_v5b_shell/` |
| **V5-A** | `configs/e2e/navsim_v5a_ego3d.json` | 12 轮完成并验收 | 0.8720 (Ep7) | 0.8795 | 0.8691 | — | `work_dirs/e2e/navsim_v5a_ego3d/eight_cam/` |
| **V4-B** | `configs/e2e/navsim_v4b_road_margin.json` | Ep7 EMA 默认 / 验证集标定 | 0.8943 / 0.8962 | 0.9008 / 0.9018 | 0.8887 / 0.8935 | 0.3982 / 0.3995 | `work_dirs/e2e/navsim_v4b_road_margin/` |
| **V4** | `configs/e2e/navsim_v4_kinematic.json` | Ep8 EMA | 0.8946 | 0.9004 | 0.8932 | **0.4202** | `work_dirs/e2e/navsim_v4_kinematic/` |
| **V3-A** | `configs/e2e/navsim_v3_potential.json` | 12 轮完成并验收（Ep8 EMA） | 0.8823 | 0.8816 | 0.8788 | 0.3804 | `work_dirs/e2e/navsim_v3_potential/` |
| **V2 Listwise v1** | `configs/e2e/navsim_depth_listwise_scorer.json` | 8 轮完成并验收（Ep5 EMA） | 0.8818 | 0.8877 | 0.8328 | — | `work_dirs/e2e/navsim_depth_listwise_scorer/` |
| **V2 Depth** | `configs/e2e/navsim_depth.json` | 完整训练与评测 | 0.8694 | 0.8817 | 0.8789 | — | `work_dirs/e2e/navsim_depth_train/` |
| **V2 Base** | `configs/e2e/navsim_base.json` | 完整训练与评测 | — | 0.8841 | 0.8812 | 0.3335 | `work_dirs/e2e/navsim_base_train/` |
| **V2-A（历史对照）** | `configs/navsim/bev_planner_v2a.json` | 含辅助头历史对照 | — | 0.8863 | 0.8836 | 0.3760 | `work_dirs/navsim/v2a/full_train/` |

- **V5-C 对 V4 的 navtest 核查**：单阶段 EPDMS 零分净增 163 帧（新增 364，挽回 201），按 NC = 1 且 DAC < 1 归类的净增为 118 帧。全候选 road AUROC 为 0.8594 对 0.8261，同帧排序差异区间跨零。2,516 个共同混合帧的道路加权类间距为 0.4727 对 0.2875，十箱 ECE 为 0.0961 对 0.0980。213 帧中相对最高 R 合规轨、最高 PDMS 的更高 R 合规轨，模仿项分别在 201、193 帧贡献最大正差。两版 22 组离线选轨与 v1.1 分数已复算，复用相同选轨的官方 v2 结果。V5-C 单变量扫描未显示稳定的 EPDMS 改善，保留默认选轨。见 [V5-C 零分与候选诊断及只读复核命令](../reports/v5_perception/v5c_latent.md)。
- **V4 迁移 nuScenes**：`configs/e2e/nuscenes_v4_{kinematic,finetune}.json`。直推 Avg L2 `0.6037 m`；微调 3 轮 EMA 降至 **`0.3795 m`**（CR `0.1563%` / CCR `0.3321%`），续训至 6 轮早停，最佳仍为第 3 轮 EMA（`work_dirs/e2e/nuscenes_v4_kinematic/train/epoch_3.pth`）。见 [v4_nuscenes_transfer.md](../reports/v4_kinematic/v4_nuscenes_transfer.md)。
- **V1 FB-MMP & V0 BEV-Planner**：nuScenes 基线均已完成 12 轮训练与独立评测，见 [v1_fb_mmp/results.md](../reports/v1_fb_mmp/results.md) 与 [v0_bevplanner/baseline.md](../reports/v0_bevplanner/baseline.md)。
- **V4 导出与 SA8797P 部署**　[ONNX](../onnx/README.md) 的 NAVSIM Ep8、nuScenes Ep3 与 PyTorch 选轨分别一致 19/19、8/8。本地和服务器 `onnx/models/` 保留模型及同名 JSON（不入 Git）。仅 nuScenes Ep3 已在相邻工程 `8797_DirectE2E` 完成[实板合成回放](../../8797_DirectE2E/doc/板测推理时间报告.md)。固定输入各 5×20 次，单核、四核整图、四核分块平均 198.89、82.56、77.05 ms。附加对照发生 4 次复位，真实数据板端精度和长稳待验。见 [12 月 17 日周报](../reports/weekly/2026-12-17_onnx_8797_weekly.md)。

## 在线服务与工具

- **交互回放**：本机执行 `bash env/evaluation/start_evaluation.sh` 启动或重连，端口 `127.0.0.1:18761`（支持 nuScenes 与 NAVSIM V2-A/Base/Depth/Listwise v1/V3-A/V4 共 11 套配置与 11 条历史记录）。
- **TensorBoard**：服务器常驻 `127.0.0.1:6006`（入口 `bash env/e2e/tensorboard.sh`，软链汇总在 `work_dirs/tensorboard/runs/`）。
- **V4-A 本地同步**：后台运行 `python3 -B -m env.e2e.sync_v4a_report --host yjy@8.130.170.205 --port 201 --pid 324631 --follow`，自动镜像 `V4A-AUTO` 区块。
