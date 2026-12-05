# DirectE2E 研究路线

用户于 2026-12-03 确认的方向：

1. 先复现 BEV-Planner（[NVlabs 官方代码](https://github.com/NVlabs/BEV-Planner)，
   [CVPR 2024 论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Is_Ego_Status_All_You_Need_for_Open-Loop_End-to-End_Autonomous_CVPR_2024_paper.pdf)），
   建立可运行、可追溯的 open-loop planning 基线。
2. `bev_planner_ego_query.py`：用户于2026-12-04授权接入并训练，暂不开展
   融合位置消融。已执行结果统一见[STATUS](STATUS.md)和[基线报告](../reports/BEVPLANNER_BASELINE.md)。
3. ParaDrive式并行的感知/预测/规划架构或更强的backbone留作后续候选，
   具体方向由用户选择，不预先承诺模型收益。

## `bev_planner_ego_query.py`

用户指定框架：保留Driving Command的 `MLN(3)`，新增单层 `nn.Linear(9,256)`，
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


## NAVSIM 待定路线

2026-12-04核查：以下5组成对资料均改变至少一项重要超参或训练阶段；这是
抽样证据，不是全领域普查。按用户条件暂缓正式训练，数据准备可继续。

| 模型与证据 | nuScenes | NAVSIM | 变化 |
|---|---|---|---|
| UniAD（[官方训练文档](https://github.com/OpenDriveLab/UniAD/blob/v2.0/docs/TRAIN_EVAL.md)、[NAVSIM 官方补充材料](https://proceedings.neurips.cc/paper_files/paper/2024/file/32768f7faf1995026ef9821c696f3404-Supplemental-Datasets_and_Benchmarks_Track.pdf#page=7)） | R101；感知 6 ep，E2E 20 ep；通常 8 GPU | R50；先在 navtrain 预训练 BEVFormer（从 nuScenes BEVFormer 初始化），再合并两个阶段训练 14 ep，96 GPU × 1，LR 2e-4，停止图像 backbone 梯度 | 阶段、batch/算力、backbone、horizon 变化 |
| DiffusionDrive（[CVPR 2025 正文 §4.2](https://openaccess.thecvf.com/content/CVPR2025/papers/Liao_DiffusionDrive_Truncated_Diffusion_Model_for_End-to-End_Autonomous_Driving_CVPR_2025_paper.pdf#page=7)、[补充材料 A](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Liao_DiffusionDrive_Truncated_Diffusion_CVPR_2025_supplemental.pdf#page=1)） | R50（[官方代码](https://github.com/hustvl/DiffusionDrive/blob/main/README.md)），从 SparseDrive 官方 perception stage-1 初始化，stage-2 训练 10 ep | 60M 参数主版本；TransFuser/R34、三前向 camera + BEV LiDAR；100 ep，global batch 512，AdamW，LR 6e-4 | 从两阶段到直接训练，模态/backbone、epoch 改变；NAVSIM 单独设置大 batch 与 LR |
| World4Drive（[ICCV 2025 §4.2](https://openaccess.thecvf.com/content/ICCV2025/papers/Zheng_World4Drive_End-to-End_Autonomous_Driving_via_Intention-aware_Physical_Latent_World_Model_ICCV_2025_paper.pdf#page=5)） | R50，六相机，12 ep，global batch 8，LR 5e-5 | R34，三前向拼接，60 ep，global batch 64 | backbone、epoch、batch |
| PWM（[Policy World Model §4.1](https://openreview.net/pdf/dbe78cc8fdf28b0340af74010ec4ad766aca831b.pdf#page=6)；[arXiv](https://arxiv.org/abs/2510.19654)） | 前视相机、1s history，16 ep、报告 batch 8、LR 3e-5 | 前视相机、2s history，20 ep、报告 batch 14 | 同一世界模型下的 epoch、batch、history 与 horizon |
| AutoDrive-P³（[ICLR 2026 §5.2](https://iclr.cc/media/iclr-2026/Slides/10010867_yq44XIA.pdf#page=8)） | 10 ep，报告 batch 8，Qwen2.5-VL 3B | 10 ep，报告 batch 32，同一 base，AdamW；输入不同 | epoch 不变但 batch 变；同规模也须考虑输入与数据量 |

当前待定方案：保持约71M的R50、BEV/head主体、no-ego-status、plan-only L1，
使用同样的视觉初始化，训练独立NAVSIM权重。适配8相机、4s/8点SE2输出、
真实标定、官方command与连续历史/重置协议；不沿用nuScenes从未来GT生成
command的规则，不额外加入速度/加速度输入。

候选配置为有效batch32、AdamW/head1e-4/backbone1e-5/WD.01/clip35、
约20k optimizer updates、1k warmup、cosine min ratio .001、seed0、FP32/TF32；
保留EMA decay .999与init_updates10560，raw/EMA同步保存。约20k步仅是初始
预算建议，尚未验证；样本数按实际filter及log划分核查后确定。8相机若不能
维持4×8，4×4×2累积仅作为候选，须记录BN与序列sampler差异。

navtrain内按log划分独立val，候选5k/10k/15k/20k验证；navtest只做最终评测。
正式执行前须完成数据与split校验、真实场景坐标/输出核查、单卡与四卡两步
smoke及100步运行健康检查；非有限loss/grad、数据异常、OOM或设备失败停止。
这些均是未执行方案，不代表已授权NAVSIM正式训练。官方PDMS与项目
nuScenes-PDMS3 proxy不能混用。
