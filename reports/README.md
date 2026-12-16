# DirectE2E 实验报告总索引

本目录按**模型版本**组织（编号在前，不按数据集拆目录），外发周报与阶段汇报统一放在 `weekly/`。

## 主线指标总表（NAVSIM）

| 版本 | 核心配置 | navtrain-val PDMS | navtest v1.1 PDMS | navtest v2 单阶段 EPDMS | navhard 双阶段 EPDMS | 详细报告 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **V2-A**（历史对照，含辅助头） | `configs/navsim/bev_planner_v2a.json` | — | 0.8863 | 0.8836 | 0.3760 | [v2a_raw_analysis.md](v2_direct_e2e/v2a_raw_analysis.md) |
| **V2 Base**（纯规划） | `configs/e2e/navsim_base.json` | — | 0.8841 | 0.8812 | 0.3335 | [direct_e2e_baseline.md](v2_direct_e2e/direct_e2e_baseline.md) |
| **V2 Depth** | `configs/e2e/navsim_depth.json` | 0.8694 | 0.8817 | 0.8789 | — | [depth_scorer_experiments.md](v2_direct_e2e/depth_scorer_experiments.md) |
| **V2 Depth + Listwise v1** | `configs/e2e/navsim_depth_listwise_scorer.json` | 0.8818 | 0.8877 | 0.8328 | — | [depth_listwise_scorer.md](v2_direct_e2e/depth_listwise_scorer.md) |
| **V3-A**（物理势场 + 能量 Scorer） | `configs/e2e/navsim_v3_potential.json` | 0.8823 | 0.8816 | 0.8788 | 0.3804 | [v3a_potential.md](v3_potential/v3a_potential.md) |
| **V4**（运动学控制 + 76 m SDF） | `configs/e2e/navsim_v4_kinematic.json` | **0.8946** | **0.9004** | **0.8932** | **0.4202** | [v4_kinematic_and_epdms.md](v4_kinematic/v4_kinematic_and_epdms.md) |
| **V4-A**（DINOv3 混分辨率） | `configs/e2e/navsim_v4a_frozen.json` | 训练中 | — | — | — | [v4a_mixed_res.md](v4a_mixed_res/v4a_mixed_res.md) |
| **V5-A**（八摄 3D RoPE） | `configs/e2e/navsim_v5a_ego3d.json` | 0.8720 | 0.8795 | 0.8691 | — | [v5a_ego3d.md](v5_perception/v5a_ego3d.md) |
| **V5-B**（视角壳查询） | `configs/e2e/navsim_v5b_shell.json` | 0.8671（Ep7，Ep10 停） | — | — | — | 见 `memory/STATUS.md` |
| **V5-C**（全规划头从零训练） | `configs/e2e/navsim_v5c_latent.json` | 0.8776（Ep7） | 见验收产物 | — | — | 见 `memory/STATUS.md` |

> **V4 迁移 nuScenes**：直推 Avg L2 `0.6037 m` → 微调 3 轮 EMA Avg L2 **`0.3795 m`**（CR `0.1563%` / CCR `0.3321%`），见 [v4_nuscenes_transfer.md](v4_kinematic/v4_nuscenes_transfer.md)。

## 目录导航

- **`v0_bevplanner/`**：早期 BEV-Planner 基线、几何修复与消融（[baseline.md](v0_bevplanner/baseline.md)、[diagnosis.md](v0_bevplanner/diagnosis.md)、[ablation.md](v0_bevplanner/ablation.md)、[simple_upgrade.md](v0_bevplanner/simple_upgrade.md)）
- **`v1_fb_mmp/`**：FB-BEV 无 Ego 多模态规划（[design.md](v1_fb_mmp/design.md)、[results.md](v1_fb_mmp/results.md)）
- **`v2_direct_e2e/`**：DirectE2E 纯规划基线、V2-A 与 Scorer 系列（[direct_e2e_baseline.md](v2_direct_e2e/direct_e2e_baseline.md)、[v2a_raw_analysis.md](v2_direct_e2e/v2a_raw_analysis.md)、[depth_scorer_experiments.md](v2_direct_e2e/depth_scorer_experiments.md)、[depth_listwise_scorer.md](v2_direct_e2e/depth_listwise_scorer.md)）
- **`v3_potential/`**：V3-A 物理势场规划器（[v3a_potential.md](v3_potential/v3a_potential.md)）
- **`v4_kinematic/`**：V4 运动学控制、EPDMS 七组对照与 nuScenes 迁移（[v4_kinematic_and_epdms.md](v4_kinematic/v4_kinematic_and_epdms.md)、[v4_nuscenes_transfer.md](v4_kinematic/v4_nuscenes_transfer.md)）
- **`v4a_mixed_res/`**：V4-A 混分辨率视觉对照（[v4a_mixed_res.md](v4a_mixed_res/v4a_mixed_res.md)）
- **`v5_perception/`**：V5 双教师感知替代系列（[v5a_ego3d.md](v5_perception/v5a_ego3d.md)）
- **`weekly/`**：外发周报与阶段汇报（[v4_weekly.md](weekly/v4_weekly.md)、[visual_planning_brief.md](weekly/visual_planning_brief.md)）
