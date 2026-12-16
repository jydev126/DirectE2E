# DirectE2E 当前状态

最后更新：2026-12-16。训练和视觉推理使用项目服务器及原厂 PPU（仅物理 4–7）。单阶段 EPDMS 用 CPU 评测。
各代已完结实验的详细门禁、逐项消融与证据路径见 [reports/README.md](../reports/README.md)。

## NAVSIM V4-A 混分辨率视觉对照（进行中）

- 正式训练目录：`work_dirs/e2e/navsim_v4a_frozen/train/`，日志 `work_dirs/e2e/navsim_v4a/auto/train.log`，评测输出 `eval_results/e2e/navsim_v4a_frozen/`。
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
| **V5-C** | `configs/e2e/navsim_v5c_latent.json` | 12 轮完成并验收 | 0.8776 (Ep7) | 见验收目录 | — | — | `work_dirs/e2e/navsim_v5c_scratch/` |
| **V5-B** | `configs/e2e/navsim_v5b_shell.json` | Ep10 按指令停止（保留缓存与 Ep7/9） | 0.8671 (Ep7) | — | — | — | `work_dirs/e2e/navsim_v5b_shell/` |
| **V5-A** | `configs/e2e/navsim_v5a_ego3d.json` | 12 轮完成并验收 | 0.8720 (Ep7) | 0.8795 | 0.8691 | — | `work_dirs/e2e/navsim_v5a_ego3d/eight_cam/` |
| **V4** | `configs/e2e/navsim_v4_kinematic.json` | **当前最优**（Ep8 EMA） | **0.8946** | **0.9004** | **0.8932** | **0.4202** | `work_dirs/e2e/navsim_v4_kinematic/` |
| **V3-A** | `configs/e2e/navsim_v3_potential.json` | 12 轮完成并验收（Ep8 EMA） | 0.8823 | 0.8816 | 0.8788 | 0.3804 | `work_dirs/e2e/navsim_v3_potential/` |
| **V2 Listwise v1** | `configs/e2e/navsim_depth_listwise_scorer.json` | 8 轮完成并验收（Ep5 EMA） | 0.8818 | 0.8877 | 0.8328 | — | `work_dirs/e2e/navsim_depth_listwise_scorer/` |
| **V2 Depth** | `configs/e2e/navsim_depth.json` | 完整训练与评测 | 0.8694 | 0.8817 | 0.8789 | — | `work_dirs/e2e/navsim_depth_train/` |
| **V2 Base** | `configs/e2e/navsim_base.json` | 完整训练与评测 | — | 0.8841 | 0.8812 | 0.3335 | `work_dirs/e2e/navsim_base_train/` |
| **V2-A（历史对照）** | `configs/navsim/bev_planner_v2a.json` | 含辅助头历史对照 | — | 0.8863 | 0.8836 | 0.3760 | `work_dirs/navsim/v2a/full_train/` |

- **V4 迁移 nuScenes**：`configs/e2e/nuscenes_v4_{kinematic,finetune}.json`。直推 Avg L2 `0.6037 m`；微调 3 轮 EMA 降至 **`0.3795 m`**（CR `0.1563%` / CCR `0.3321%`），续训至 6 轮早停，最佳仍为第 3 轮 EMA（`work_dirs/e2e/nuscenes_v4_kinematic/train/epoch_3.pth`）。见 [v4_nuscenes_transfer.md](../reports/v4_kinematic/v4_nuscenes_transfer.md)。
- **V1 FB-MMP & V0 BEV-Planner**：nuScenes 基线均已完成 12 轮训练与独立评测，见 [v1_fb_mmp/results.md](../reports/v1_fb_mmp/results.md) 与 [v0_bevplanner/baseline.md](../reports/v0_bevplanner/baseline.md)。
- **ONNX 导出**：本地与服务器 `onnx/models/` 保留 V4 NAVSIM Ep8 与 nuScenes Ep3 导出包（未纳入 Git）。

## 在线服务与工具

- **交互回放**：本机执行 `bash env/evaluation/start_evaluation.sh` 启动或重连，端口 `127.0.0.1:18761`（支持 nuScenes 与 NAVSIM V2-A/Base/Depth/Listwise v1/V3-A/V4 共 11 套配置与 11 条历史记录）。
- **TensorBoard**：服务器常驻 `127.0.0.1:6006`（入口 `bash env/e2e/tensorboard.sh`，软链汇总在 `work_dirs/tensorboard/runs/`）。
- **V4-A 本地同步**：后台运行 `python3 -B -m env.e2e.sync_v4a_report --host yjy@8.130.170.205 --port 201 --pid 324631 --follow`，自动镜像 `V4A-AUTO` 区块。
