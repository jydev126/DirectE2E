# DirectE2E 研究路线

用户于 2026-12-03 确认的方向：

1. 先复现 BEV-Planner（[NVlabs 官方代码](https://github.com/NVlabs/BEV-Planner)，
   [CVPR 2024 论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Is_Ego_Status_All_You_Need_for_Open-Loop_End-to-End_Autonomous_CVPR_2024_paper.pdf)），
   建立可运行、可追溯的 open-loop planning 基线。
2. 基线成立后，优先进行下述 Ego State Query 条件化B-only训练，用户于2026-12-04
   已授权接入并训练，暂不开展融合位置消融。
3. ParaDrive 式并行的感知/预测/规划架构或更强的 backbone 留作后续候选，
   具体方向由用户选择，不预先承诺模型收益。

除下述已获授权的B-only训练外，其余路线仍为研究意图；运行事实见STATUS。

## BEV-Planner Ego State Query 条件化

用户指定框架：保留 Driving Command 的 `MLN(3)`，新增单层
`nn.Linear(9, 256)`，在 Command 条件化之后、场景 Attention 之前相加：
`Q = MLN(Q_learned, command) + Linear(ego_state)`。B-only关闭BEV状态注入，
回归层直接接收256维Planning Feature。状态输入沿用现有9维
`gt_ego_lcf_feat`，轨迹仍为`[B, 3, 6, 2]`。

实现集中在`mmdet3d/models/fbbev/planner_head/naive_planner.py`：增加
`ego_status_fusion='late'`并保留`with_ego_status`。状态开启且选择query时构建
Linear，以`.to(ego_query)`对齐输入后相加，再unsqueeze；late沿用265维回归
输入，query保持`[B, 1, 256]`。Attention后的状态拼接限定为late。

本次只运行B-only，新增小配置`configs/bev_next/bev_planner_ego_query.py`
直接继承`bev_planner_ppu4_resume.py`，关闭顶层状态、开启head状态并选query。
沿用4×8、4 workers/rank、12epoch/10,548iter、indexed infos以及既有优化器、
LR、EMA、日志与保存设置。不会因基配置名带resume而恢复旧训练；实际run从
nuImages视觉初始化开始，planner/optimizer/EMA新建，不指定resume/load权重。

实现保持克制：Linear默认初始化，不增加状态归一化、激活、门控、额外
LayerNorm、异常兜底、配置校验框架或checkpoint迁移机制。Attention/Map
Attention、memory、loss及评测沿用现有实现。Planning Head比late净增256参数，
比无状态head增加2,560；本次BEV状态模块关闭。

本次问题是验证B-only架构能按既有协议健康训练并产出独立权重；暂不执行
A-only或其他融合组合。固定9维状态、
Command MLN、R50 nuImages初始化、数据/split、采样、全局batch32、12epoch、
优化器/LR、seed0、FP32/TF32和EMA；训练末尾验证失败后按用户请求独立评测
final EMA，不另开消融或逐epoch评测任务。

执行阶梯为静态核对、服务器batch1/8的head数值与梯度检查、真实小样本单卡
和四卡各两步smoke、正式B-only训练前100iter跟踪。验证产物在run的preflight
目录，正式run留存experiment.json、解析配置、源码哈希、初始化权重哈希和
日志。非有限loss/grad、状态路径或形状错误、数值/旧分支回归、数据异常、
设备失败或OOM时停止推进并定位。100iter健康后结束训练主动跟踪；
实际结果见STATUS。

上述接入、数值检查、单/四卡smoke和12 epoch训练迭代已完成；内置末尾验证
失败后独立入口已完成最终EMA全量评测，实际状态及结果见STATUS。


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
