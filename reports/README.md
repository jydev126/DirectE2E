# DirectE2E 实验报告总索引

本目录按**模型版本**组织（编号在前，不按数据集拆目录），外发周报与阶段汇报统一放在 `weekly/`。

## 完整训练模型的设计拆解

每个算法一份独立 HTML。建议从 [V0 的训练总图](v0_bevplanner/bev_planner.html#maingraph) 开始，点击节点进入函数，再沿「跟进调用」或源码中的链接查看下一层。图中可切换前向与反向传播，数值推演使用合成输入。复用模块链接到首次详解的位置。

| 版本 | 独立 HTML | 数据集 | 训练问题 |
| --- | --- | --- | --- |
| V0 | [BEV-Planner](v0_bevplanner/bev_planner.html) | nuScenes | 从六路图像回归六步位移 |
| V0 · Ego | [Ego Query](v0_bevplanner/ego_query.html) | nuScenes | 九维状态怎样改变场景查询 |
| V1 | [FB-BEV · MMP](v1_fb_mmp/fb_mmp.html) | nuScenes | 让 32 条候选沿路读取视觉证据 |
| V2-A | [V2-A · 联合监督](v2_direct_e2e/v2a.html) | NAVSIM | 对齐四帧八摄，联合训练规划与辅助头 |
| V2 · Base | [NAVSIM Base](v2_direct_e2e/navsim_base.html) | NAVSIM | 用轨迹几何训练六维质量分 |
| V2 · Depth | [NAVSIM Depth](v2_direct_e2e/navsim_depth.html) | NAVSIM | 用当前帧点云监督相机深度 |
| V2 · Listwise | [Listwise v1](v2_direct_e2e/listwise.html) | NAVSIM | 冻结生成器，学习同帧相对排序 |
| V2 · nuScenes | [nuScenes Base](v2_direct_e2e/nuscenes_history.html) | nuScenes | 把 64 条候选接到六步有效前缀上 |
| V2 · nuScenes | [nuScenes Depth](v2_direct_e2e/nuscenes_depth.html) | nuScenes | 只训练完整未来，并恢复块级深度 |
| V2 · GTRS | [GTRS 评分器](v2_direct_e2e/gtrs.html) | nuScenes | 生成 64 条轨迹，用 128 条训练评分器 |
| V3-A | [物理势场与独立评分](v3_potential/potential.html) | NAVSIM | 用可微净空训练所有候选 |
| V4 | [运动学控制规划](v4_kinematic/kinematic.html) | NAVSIM | 从控制锚积分出可跟踪的轨迹 |
| V4 · nuScenes | [nuScenes 全网微调](v4_kinematic/nuscenes_finetune.html) | nuScenes | 用三秒标注微调四秒控制器 |
| V5-A | [Ego3D RoPE](v5_perception/v5a_ego3d.html) | NAVSIM | 让八个注意力头分别读取八个未来位置 |
| V5-C | [场景编码与双高度采样](v5_perception/v5c_latent.html) | NAVSIM | 把八摄信息写入场景槽，再沿轨迹查询 |

## 主线指标总表（NAVSIM）

| 版本 | 核心配置 | navtrain-val PDMS | navtest v1.1 PDMS | navtest v2 单阶段 EPDMS | navhard 双阶段 EPDMS | 详细报告 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **V2-A**（历史对照，含辅助头） | `configs/navsim/bev_planner_v2a.json` | — | 0.8863 | 0.8836 | 0.3760 | [v2a_raw_analysis.md](v2_direct_e2e/v2a_raw_analysis.md) |
| **V2 Base**（纯规划） | `configs/e2e/navsim_base.json` | — | 0.8841 | 0.8812 | 0.3335 | [direct_e2e_baseline.md](v2_direct_e2e/direct_e2e_baseline.md) |
| **V2 Depth** | `configs/e2e/navsim_depth.json` | 0.8694 | 0.8817 | 0.8789 | — | [depth_scorer_experiments.md](v2_direct_e2e/depth_scorer_experiments.md) |
| **V2 Depth + Listwise v1** | `configs/e2e/navsim_depth_listwise_scorer.json` | 0.8818 | 0.8877 | 0.8328 | — | [depth_listwise_scorer.md](v2_direct_e2e/depth_listwise_scorer.md) |
| **V3-A**（物理势场 + 能量 Scorer） | `configs/e2e/navsim_v3_potential.json` | 0.8823 | 0.8816 | 0.8788 | 0.3804 | [v3a_potential.md](v3_potential/v3a_potential.md) |
| **V4**（运动学控制 + 76 m SDF） | `configs/e2e/navsim_v4_kinematic.json` | 0.8946 | 0.9004 | 0.8932 | **0.4202** | [v4_kinematic_and_epdms.md](v4_kinematic/v4_kinematic_and_epdms.md) |
| **V4-B**（Ep7 默认 / 验证集标定） | `configs/e2e/navsim_v4b_road_margin.json` | 0.8943 / 0.8962 | 0.9008 / 0.9018 | 0.8887 / 0.8935 | 0.3982 / 0.3995 | [逐轮验证、标定及双阶段分项对照](v4_kinematic/v4_kinematic_and_epdms.md#11-v4-b-逐时刻道路余量回归) |
| **V4-B**（Ep7 离线平顶 / 负偏置） | `configs/e2e/navsim_v4b_road_margin.json` | 0.8953 / 0.8961 | 0.8992 / 0.9004 | 0.8924 / 0.8938 | 0.3692 / 0.3741 | [冻结重排、10 步余量与新增碰撞审计](v4_kinematic/v4_kinematic_and_epdms.md#116-冻结-ep7-的道路映射诊断) |
| **V5-A**（八摄 3D RoPE） | `configs/e2e/navsim_v5a_ego3d.json` | 0.8720 | 0.8795 | 0.8691 | — | [v5a_ego3d.md](v5_perception/v5a_ego3d.md) |
| **V5-C**（全规划头从零训练） | `configs/e2e/navsim_v5c_latent.json` | 0.8776（Ep7） | 0.8879 | 0.8752 | — | [v5c_latent.md](v5_perception/v5c_latent.md) |

> **V4 迁移 nuScenes**：直推 Avg L2 `0.6037 m` → 微调 3 轮 EMA Avg L2 **`0.3795 m`**（CR `0.1563%` / CCR `0.3321%`），见 [v4_nuscenes_transfer.md](v4_kinematic/v4_nuscenes_transfer.md)。

## 目录导航

- **`v0_bevplanner/`**：早期 BEV-Planner 基线、几何修复与消融（[baseline.md](v0_bevplanner/baseline.md)、[diagnosis.md](v0_bevplanner/diagnosis.md)、[ablation.md](v0_bevplanner/ablation.md)、[simple_upgrade.md](v0_bevplanner/simple_upgrade.md)）
- **`v1_fb_mmp/`**：FB-BEV 无 Ego 多模态规划（[design.md](v1_fb_mmp/design.md)、[results.md](v1_fb_mmp/results.md)）
- **`v2_direct_e2e/`**：DirectE2E 纯规划基线、V2-A 与 Scorer 系列（[direct_e2e_baseline.md](v2_direct_e2e/direct_e2e_baseline.md)、[v2a_raw_analysis.md](v2_direct_e2e/v2a_raw_analysis.md)、[depth_scorer_experiments.md](v2_direct_e2e/depth_scorer_experiments.md)、[depth_listwise_scorer.md](v2_direct_e2e/depth_listwise_scorer.md)）
- **`v3_potential/`**：V3-A 物理势场规划器（[v3a_potential.md](v3_potential/v3a_potential.md)）
- **`v4_kinematic/`**：V4 运动学控制、EPDMS 七组对照与 nuScenes 迁移（[v4_kinematic_and_epdms.md](v4_kinematic/v4_kinematic_and_epdms.md)、[v4_nuscenes_transfer.md](v4_kinematic/v4_nuscenes_transfer.md)）
- **`v4a_mixed_res/`**：V4-A 混分辨率视觉对照（[v4a_mixed_res.md](v4a_mixed_res/v4a_mixed_res.md)）
- **`v5_perception/`**：V5 双教师感知替代系列（[v5a_ego3d.md](v5_perception/v5a_ego3d.md)、[v5c_latent.md](v5_perception/v5c_latent.md)）
- **`weekly/`** 外发周报与阶段汇报
  - [2026-12-17 · V4 从 ONNX 导出到 SA8797P 实板部署](weekly/2026-12-17_onnx_8797_weekly.md)
  - [2026-12-14 · 纯视觉端到端规划阶段进展](weekly/2026-12-14_v4_weekly.md)
  - [2026-12-07 · DirectE2E 阶段研究报告](weekly/2026-12-07_visual_planning_brief.md)
