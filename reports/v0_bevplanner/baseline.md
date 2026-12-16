# BEV-Planner nuScenes 基线实验

更新：2026-12-06。基线训练 run：`bevplanner_ppu4_bs32_seed0_20261203_1908`。

## 问题与当前结果

第12 epoch的 **final EMA** 保留为原管线nuScenes开环消融的历史对照。
Phase 0已实证相机跨曝光ego变换携带运动信息，不能称为干净的无状态视觉基线；
详见[数值自证与准入结论](BEVPLANNER_SIMPLE_UPGRADE.md)。
对照模型为论文表 1 ID 10，无 ego-status 输入，使用四帧历史。官方配置启用
自定义分布式验证钩子，钩子实际评测 EMA。选择这一权重遵循该入口的行为。
论文表格未给出 ID 10 对应的权重哈希。[论文表 1](https://arxiv.org/html/2312.03031v2#S4.T1) ·
[官方配置](https://github.com/NVlabs/BEV-Planner/blob/01c28d6db56a178ee3a65bf017fe7996360ef026/configs/bev_next/bev_planner.py#L10-L15) ·
[官方验证钩子](https://github.com/NVlabs/BEV-Planner/blob/01c28d6db56a178ee3a65bf017fe7996360ef026/mmdet3d/models/fbbev/utils/eval_hook.py#L93-L99)

| nuScenes val，三个预测时长的均值 | L2（m） | 车辆碰撞 CR（%） | 路缘碰撞 CCR（%） |
|---|---:|---:|---:|
| 论文表 1 ID 10 | 0.55 | 0.59 | 4.26 |
| 本项目 final EMA，10,548 步 | **0.56784** | **0.61861** | **4.34330** |
| EMA 减论文展示值 | +0.01784 m | +0.02861 个百分点 | +0.08330 个百分点 |
| 同一步 final raw | 0.58273 | 0.60559 | 4.26516 |

同一权重固定报告三项指标，后续改动可沿用同一 split、几何修复与评测入口比较。
该结论仅支持原管线内部对照，不作为移除隐藏运动通道后新方案的公平基线。当前只有一次独立训练，剩余差值的
来源及跨训练波动尚未测定。

旧推理代码的坐标变换错误使原 12 epoch raw 与 final EMA 验证全部无效。
本地及用户明确授权的远端旧结果和曲线已删除；不能据其判断过拟合。
有效训练日志和固定输入诊断对照不受影响。
修复后的 final raw 于 2026-12-04 11:19:41 CST、final EMA于11:27:22 CST
完成。二者均通过完整6019/5119校验，预测与汇总已取回本地；几何/分场景
评分于11:31:59 CST全部完成，exit0，未新增OOM。修复后的12个raw epoch全量Val曲线已重建；final EMA单独列出。
原因及控制实验见 [几何修复实验](BEVPLANNER_DIAGNOSIS.md)。

## `bev_planner_ego_query.py` 与论文 ++

问题：自车状态只通过 `Linear(9,256)` 注入 command 条件化后的 planning
query，关闭 BEV 状态注入和回归前状态拼接；与论文 BEV-Planner++ 及项目
无状态基线比较。论文 ++ 在 BEV 和 planner 两处使用状态，故模型并不相同。

训练 run `work_dirs/bevplanner_b/ppu4_bs32_seed0_20261204_2118`：R50
nuImages 视觉初始化，planner/optimizer/EMA 新建，nuScenes train，seed0，
FP32/TF32，4×8，12 epoch / 10,548 步；训练迭代完成并保存 final raw/EMA。
内置末尾验证因 MMCV 的 `_use_replicated_tensor_module` 属性与当前 Torch
不兼容而失败，整个训练 attempt exit 1。评测使用独立入口、几何修复后的
实际源码和 final EMA（SHA256
`075aec19e4dc3fd48c58807359c6c6d471c36036ab75e553e1425aea53113b43`）；
训练与评测的模型和配置源码哈希一致。

nuScenes val 全量评测 exit 0，150 个场景、6,019 帧，L2/CR/CCR 使用其中
5,119 个完整 3 秒未来帧；各项为 1/2/3 秒累计指标的均值，越低越好。
Val loss 全帧 0.21723，完整未来帧 0.24360。

| 模型 | L2（m） | CR（%） | CCR（%） |
|---|---:|---:|---:|
| [论文 BEV-Planner++，表1 ID12](https://arxiv.org/html/2312.03031v2#S4.T1) | 0.35 | 0.34 | 3.16 |
| `bev_planner_ego_query.py` final EMA | 0.32299 | 0.47535 | 3.11910 |
| `bev_planner_ego_query.py` 减论文展示值 | −0.02701 m | +0.13535 个百分点 | −0.04090 个百分点 |
| 本项目无状态基线 final EMA | 0.56784 | 0.61861 | 4.34330 |

| 指标 | `bev_planner_ego_query.py` 1s | 2s | 3s | 论文 ++ 1s / 2s / 3s |
|---|---:|---:|---:|---|
| L2（m） | 0.13821 | 0.28927 | 0.54147 | 0.16 / 0.32 / 0.57 |
| CR（%） | 0.00000 | 0.31256 | 1.11350 | 0.00 / 0.29 / 0.73 |
| CCR（%） | 0.27349 | 2.50049 | 6.58332 | 0.35 / 2.62 / 6.51 |

逐帧预测、provenance 与汇总位于
`eval_results/bevplanner_b/ppu4_bs32_seed0_20261204_2118/final_ema/`；
全量 token 唯一和场景数已核对。CPU 从保存的预测/GT复算逐帧累计 L2，
各时长最大差 3.84e-7 m；原生碰撞标记计数与汇总一致。当前仅一个种子，
论文值只有展示精度且权重未知；项目无状态基线训练曾回滚并重置 EMA，
所以差值是本次运行的比较，不能单独归因于融合位置或作为统计显著性结论。

## 配置与数据

| 项目 | 实际配置 |
|---|---|
| 官方源码 | NVlabs BEV-Planner `01c28d6db56a178ee3a65bf017fe7996360ef026` |
| 原训练代码 | `research/bevplanner-ppu`，`570e5014d6d26817d28e3df4744f6c66cee78c60` |
| 恢复代码 | `d7b4701324c7265f4222d153e67b441096d89cc1`；indexed infos、sampler 恢复 |
| 配置 | 当前入口 `configs/bev_next/bev_planner.py`；训练当时的四卡和恢复配置见Git `1892552:configs/bev_next/`及原run快照 |
| 模型 | R50；71,367,359 参数；6 相机 256×704；128×128 BEV；4 帧历史；plan-only L1；无 ego status |
| 数据 | nuScenes v1.0-trainval；700 train / 150 val scenes；28,130 / 6,019 帧 |
| 有效未来 | train 23,930 / val 5,119 帧具有完整未来 3s；轨迹 6×0.5s |
| 训练 | 4 PPU × batch8，global batch32；4 workers/rank；879 iter/epoch；12 epoch / 10,548 iter |
| 优化 | AdamW，LR 1e-4，backbone 倍率 0.1，WD .01，warmup500，cosine min ratio .001，clip35，EMA、SyncBN |
| 随机与精度 | seed0；FP32，保留官方 allow_tf32 设置 |
| 运行栈 | Torch `2.9.0+ali.10.ppu2.1.0.cu130`；4×PPU-ZW810E；环境见 [env](../../env/README.md) |

R50 使用 [OpenMMLab nuImages 初始化](https://download.openmmlab.com/mmdetection3d/v0.1.0_models/nuimages_semseg/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth)，
文件 308,515,644 bytes；318/318 backbone entries 严格匹配，官方
`init_weights` 实际加载核验通过。这不是完整 planner checkpoint。
2026-12-03 的公开渠道核查未找到原论文完整训练权重，因此采用自行训练。

原生 infos 使用官方 converter/get_gt，保留原 split、标签、数据增强和损失。
仅缓存重复 annotation/CAN 索引、按完整场景并行转换，并修复 NumPy 旧别名
与空目标轨迹 shape。850 场景转换及 keyframe 路径检查通过；四个真实 train
样本、val 动态目标/地图边界 GT 加载通过。共享原始数据只读。

## 执行阶梯与停止条件

先核查初始化权重、数据计数与真实 pipeline，再做单卡/四卡两步 smoke、
首100步正式训练健康检查，然后完成原调度。非有限 loss/梯度、不可恢复数据
错误、OOM 或持续设备失败时停止排障。工程 smoke 不用于论文指标比较。

评测先校验 checkpoint、连续真实样本、原生 loss/metrics 与几何 scorer；
几何修复后还须核对 batch1/训练 batch 与 CPU 的数值一致性。正式推理按完整
scene 分给四个独立 rank，每卡 batch1、workers2，保持场景历史。
只在 6,019 unique indices/tokens、150 scenes、5,119 完整未来帧及有限数值
全部通过后汇总；任一 rank 失败或样本来源不匹配即停止。

逐 epoch 比较采用全部12个 raw checkpoint，EMA 单独列出。Val loss 用原
`NaivePlannerHead.loss` 对 eval prediction 计算，主值覆盖6,019帧，同时
单列完整3s子集。原生 L2/CR/CCR 只计5,119完整未来帧；Train 为增强训练模式
下的日志窗口均值，不能与 Val 视作完全相同的统计样本。

## 修复后逐 epoch 验证

每个raw checkpoint使用相同验证split和修复后的推理代码，均通过6019帧、150场景、5119个完整未来帧及有限数值检查；final EMA为独立点。训练loss为增强训练下的日志窗口均值，Val loss为eval预测的原生回归loss，统计样本和模式不同。

| Epoch | Val loss 全部帧 | Val loss 完整未来 | L2 avg (m) | CR avg (%) | CCR avg (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.65444 | 0.71963 | 1.76240 | 1.01582 | 4.64283 |
| 2 | 0.57216 | 0.62968 | 1.52094 | 0.89861 | 3.72469 |
| 3 | 0.56297 | 0.61803 | 1.45036 | 0.97024 | 5.05958 |
| 4 | 0.36034 | 0.40024 | 0.75351 | 0.83350 | 4.60376 |
| 5 | 0.41411 | 0.45749 | 1.00143 | 0.99629 | 5.17679 |
| 6 | 0.38637 | 0.42684 | 0.90302 | 0.78791 | 4.58423 |
| 7 | 0.31869 | 0.35459 | 0.60152 | 0.67070 | 4.36283 |
| 8 | 0.34029 | 0.37750 | 0.69015 | 0.67070 | 4.29771 |
| 9 | 0.31384 | 0.34892 | 0.59133 | 0.65117 | 4.27167 |
| 10 | 0.30728 | 0.34188 | 0.57431 | 0.66419 | 4.45399 |
| 11 | 0.31457 | 0.34982 | 0.60277 | 0.65117 | 4.42795 |
| 12 | 0.31033 | 0.34518 | 0.58273 | 0.60559 | 4.26516 |

全部帧Val loss最低为epoch 10（0.30728）；各指标各自的最优epoch不一定相同。

![修复后的训练与验证曲线](../../figure/BEVPlanner_train_val.png)

完整数据和代码/权重哈希见`eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/geometry_fixed_20261204/val_curve/`；逐帧预测和日志保留在服务器同名目录。

源码现已提到项目根目录。表中训练/恢复提交仍指实际实验的历史代码；当前
启动脚本改为显式配置/权重参数，恢复 counter 从 checkpoint 读取。上述历史
实验没有因目录调整重跑，其 provenance 和有效数值保持原样。

## 训练与恢复结果

| 最小验证 | 两步 loss | 两步 grad norm | 峰值 PPU memory |
|---|---|---|---|
| 单卡 batch8 | 3.3161 / 3.2838 | 1.7818 / 1.6772 | 19,911 MiB |
| 四卡 global batch32 | 2.6840 / 2.6728 | 1.5105 / 1.4933 | rank0 20,361 MiB |

两项均保存 raw/EMA checkpoint 和 TensorBoard；四卡 smoke exit0。
正式首100步 loss/grad 均有限，10-step窗口 loss 2.06743→1.18199，
iter100 grad norm 2.83759，rank0峰值20,625 MiB；TensorBoard标量回读通过。

2026-12-03 21:22 CST，iter7032保存时触发主机 cgroup 128 GiB OOM，
rank0被杀；PPU显存约20,915 MiB，并非设备显存耗尽。最新可用
`iter_6153.pth` 严格加载569 tensors、optimizer step6153；不存在有效iter7032。
大对象 infos 的 worker copy-on-write 增长及保存峰值是工程解释，未观测到完整
分进程峰值，不能精确归因到单一分配器。

恢复采用只读 indexed mmap annotations（train blob 1,531,111,861 bytes），
28,130唯一token、700场景、2,800 train groups核验通过；代表样本round-trip
轨迹/mask和真实pipeline通过，四rank sampler精确跳过6153个已完成batch。
保留四卡、每卡batch8、4 workers及原优化调度；训练中不额外持有val数据集。
历史BEV及随机增强RNG未保存在旧checkpoint，不能宣称逐位恢复。
EMA无匹配6153历史文件，从该raw权重重置，后续每879步与raw同步保存。

恢复稳定窗口中位1.059s/iter，原窗口1.098s/iter；恢复后507步时
RSS23.97 GiB、文件缓存32.90 GiB，未新增OOM。
2026-12-04 00:31:09 CST训练exit0；final `iter_10548.pth`（818M）和
`iter_10548_ema.pth`（273M）保存完成，末尾OOM kill计数仍为1。
iter10540 loss0.3020、grad norm1.5127。

训练曲线排除原分支iter6153之后回滚的窗口，拼接原10–6150与恢复6160–10540，
共1,054个10-step日志窗口。epoch按窗口终点iter分组，均值不是逐样本精确归约。
epoch1/12平均loss为0.62148/0.29615，下降52.35%。

![有效训练曲线](../../figure/BEVPlanner_train_loss.png)

## 修复后完整验证

final raw `iter_10548.pth`；seed0、相同test pipeline及权重，只等价修复两处
广播matmul为显式bmm。6,019 unique frames / 5,119完整未来帧，四rank PASS。

| 指标 | 1s | 2s | 3s | Avg |
|---|---:|---:|---:|---:|
| L2 (m) | 0.31140 | 0.54797 | 0.88881 | 0.58273 |
| CR (%) | 0.13675 | 0.42977 | 1.25024 | 0.60559 |
| CCR (%) | 0.84001 | 3.69213 | 8.26333 | 4.26516 |

Val原生回归loss为0.310331（全部帧）/0.345181（完整3s子集）。
Avg L2比论文高0.03273m（约5.95%），CR高0.01559个百分点，CCR高0.00516
个百分点。各epoch比较见上表；最低loss不代表所有指标同时最优。

final EMA `iter_10548_ema.pth`，相同完整split和校验：

| 指标 | 1s | 2s | 3s | Avg |
|---|---:|---:|---:|---:|
| L2 (m) | 0.30155 | 0.53285 | 0.86913 | **0.56784** |
| CR (%) | 0.13675 | 0.44931 | 1.26978 | **0.61861** |
| CCR (%) | 0.87908 | 3.92655 | 8.22426 | **4.34330** |

Val loss0.306327（全部6019帧）/0.340987（完整3s子集）。相对论文Avg
L2高0.01784m（约3.24%），CR高0.02861个百分点，CCR高0.08330个百分点。
与论文 1/2/3 s 的 0.30/0.52/0.83 m 比较，EMA 的累计 L2 分别高
0.00155/0.01285/0.03913 m。这里的 3 s L2 是六个轨迹点的平均距离。

### 独立复核与差异定位

从 raw、EMA 各四份逐帧预测重算。两组的 6,019 个不重复 token、索引、GT、指令和
mask 逐一相同，各有 150 个完整场景，每场景从首帧开始且在同一 rank 连续。
两组都按六步 mask 筛出 5,119 帧，符合作者明确给出的分母。对这些帧用 CPU
双精度从预测和 GT 坐标重新计算前 2/4/6 点的平均欧氏距离，相对逐帧原生 L2
的最大绝对差为 raw 4.12e-7 m、EMA 4.23e-7 m。另按原生逐帧二值标记重新计数，
EMA 在三个时长的车辆碰撞分别是 7/23/65 帧，路缘碰撞是 45/201/421 帧，
汇总与结果文件一致。此次计数复核沿用原生碰撞判定，CCR 的栅格只含地图边界。
[论文补充材料 B](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Li_Is_Ego_Status_CVPR_2024_supplemental.pdf) ·
[原生碰撞标签](../../mmdet3d/datasets/pipelines/loading.py#L405)

论文另按驾驶指令给出分组，可用来查看偏差出现的位置。[正文表 4、5](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_Is_Ego_Status_All_You_Need_for_Open-Loop_End-to-End_Autonomous_CVPR_2024_paper.pdf#page=6)

| 指令 | 本地有效帧 | 论文 L2 1/2/3 s（m） | 本地 EMA L2 1/2/3 s（m） | 论文 / 本地 EMA 平均 CR（%） |
|---|---:|---|---|---|
| 直行 | 4,437 | 0.27 / 0.47 / 0.78 | 0.28436 / 0.49763 / 0.81169 | 0.40 / 0.34558 |
| 左右转合计 | 682 | 0.43 / 0.78 / 1.23 | 0.41338 / 0.76198 / 1.24280 | 2.25 / 2.39492 |

EMA 在直行三个时长均略高，转弯在 1/2 s 略低、3 s 略高。论文表 4 的直行
Avg 刊为 0.48 m，同一行三个展示值的算术平均约为 0.507 m，两者的差距超出
两位小数的舍入范围。因此只按分时数值比对，不用该分组均值拆解总体差距。

已实证的故障发生在旧版 PPU batch1 推理的两处几何变换。固定权重、输入和
测试流程，只修运算实现，4 场景对照的平均 L2 从 3.59301 降至 0.63623 m。
修复后的几何数值、全量 GT 及逐帧指标均有对应检查。[几何实验](BEVPLANNER_DIAGNOSIS.md)

论文使用 8 张 V100 × 4，本地为 4 张 PPU × 8，二者总 batch 均为 32，训练均为
12 epoch。本次从第 6,153 步恢复，EMA 从该步 raw
重新初始化，历史 BEV 和增强 RNG 也未随 checkpoint 恢复。本项目没有作者
完整权重或逐帧输出，也没有用本地相同权重、同一段连续输入在参考 NVIDIA 栈
上重放。现有证据无法把剩余偏差定为设备误差或量化各项贡献。后续若需区分
推理栈与训练的影响，可先用当前 EMA 在两端从场景首帧做固定权重对照，比较
几何、BEV 特征及轨迹。训练波动需要独立训练对照。[论文 §4.1](https://arxiv.org/html/2312.03031v2#S4.SS1)


## 论文参照（非本项目实测）

[BEV-Planner paper Table 1](https://arxiv.org/html/2312.03031v2), no ego status
BEV-Planner ID10 vs UniAD ID1 and two ego-status variants. Values cumulative
and 3s-complete protocol (L2 in m, CR/CCR %), 1s / 2s / 3s / average:

| Model | L2 | CR | CCR |
|---|---|---|---|
| BEV-Planner ID10 | 0.30 / 0.52 / 0.83 / 0.55 | 0.10 / 0.37 / 1.30 / 0.59 | 0.78 / 3.79 / 8.22 / 4.26 |
| UniAD ID1 (no ego) | 0.59 / 1.01 / 1.48 / 1.03 | 0.16 / 0.51 / 1.64 / 0.77 | 0.35 / 1.46 / 3.99 / 1.93 |
| UniAD ID2 (ego in BEV) | 0.35 / 0.63 / 0.99 / 0.66 | 0.16 / 0.43 / 1.27 / 0.62 | 0.21 / 1.32 / 3.63 / 1.72 |
| UniAD ID3 (ego in BEV+planner) | 0.20 / 0.42 / 0.75 / 0.46 | 0.02 / 0.25 / 0.84 / 0.37 | 0.20 / 1.33 / 3.24 / 1.59 |

Original UniAD CVPR 2023 endpoint metrics: L2 0.48/0.96/1.65/1.03;
collision 0.05/0.17/0.71/0.31%. [UniAD official repo](https://github.com/OpenDriveLab/UniAD)
also reports newer endpoint L2 0.29/0.89/1.53/0.90 and collision
0.15/0.20/0.53/0.29%. Keep these reference columns separate: validity masks,
endpoint vs cumulative and collision implementation matter. No published
matching fine-grained scenario scores are assumed; no fabricated UniAD cells.

## 几何评分协议与边界

Official NAVSIM PDM score uses NAVSIM's data and PDM controller simulation at
4s/10Hz. Current BEV-Planner predicts only 3s on nuScenes; there is no established
NAVSIM conversion/evaluation here. UniAD repo NAVSIM R34 published PDMS 83.4,
NC 97.8, DAC 91.9, TTC 92.9, Comfort 100, EP 78.8. [DriveArena](https://github.com/PJLab-ADG/DriveArena)
publishes UniAD nuScenes open-loop PDMS 0.910 (NC .993, DAC .995, EP .914,
TTC .947, C .848), also not the same evaluator. Do not claim either reference
as directly comparable to this project diagnostic.

Declared `nuScenes-PDMS3`: use 3s/10Hz natural cubic spline of 0.5s planner
waypoints, oriented ego footprint (4.084×1.85 m, native reference offset),
logged labeled valid actors interpolated by instance, map drivable-area union,
any collision NC, full-footprint DAC, positive expert-route projected progress
EP (short reference <=5m gets 1), constant-velocity 1s TTC, comfort C with
NAVSIM-inspired acceleration/jerk/yaw thresholds. Per-token score
`NC*DAC*(5*EP+5*TTC+2*C)/12`, aggregate per scenario; GT trajectory baseline
also scored. This is an explicitly adapted open-loop proxy, **not official
NAVSIM PDMS, DriveArena PDMS, or closed-loop simulation**. The evaluator writes code provenance and per-token
components into each corrected output directory when scoring completes. Metric interpretation: no fault attribution,
interpolated tracked valid boxes rather than simulator, GT progress denominator,
not exact NAVSIM smoothing. See [NAVSIM v1.1 scorer](https://github.com/autonomousvision/navsim/blob/v1.1/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py).


最终几何评分包含endpoint L2/碰撞、3s FDE90、PDMS3及分量、每场景、转向、
速度、地点、路口、30m交通密度、heading change、描述中的雨夜等分组；只在
有效样本上计分并记录分组数量，各维度可重叠。匹配公开基线不存在时留空。
修复后raw/EMA各5119个有效样本、175个总计/场景/属性分组均已完成，
本地已取回metrics.json及scenario_metrics.csv，原生指标与curve_summary
一致。此处PDMS3按0–100显示，仅为上述独立诊断proxy：

| 几何诊断 | raw | EMA | GT |
|---|---:|---:|---:|
| nuScenes-PDMS3 | 85.63964 | 85.93136 | 89.09781 |
| NC | 97.55812 | 97.57765 | 99.19906 |
| DAC | 91.01387 | 90.97480 | 98.45673 |
| EP | 93.50550 | 94.65628 | 100.00000 |
| TTC | 95.52647 | 95.35065 | 99.47255 |
| C | 99.98046 | 100.00000 | 48.27115 |
| 3s FDE90 (m) | 3.95204 | 3.87843 | — |

GT comfort仅48.27%，说明此插值/阈值协议对原始日志轨迹敏感，尚未完成
comfort proxy校准；不能把模型C接近100解读为驾驶优于人类，也不能将
PDMS3与官方NAVSIM/DriveArena分数直接比较。这项限制不影响原生L2/CR/CCR。

## Final EMA 的 Blind Test

固定两份 final EMA、同一 nuScenes val、seed=0、FP32/TF32，只改变指定输入。
各模型覆盖 150 场景、6,019 帧；指标在完整 3s 未来的同一批 5,119 帧上计算。
L2/CR/CCR 是 1/2/3s 原生指标均值，PDMS3 是项目 3s 开环 proxy（0–100），不是官方 NAVSIM PDMS。
先跑两帧原生评分一致性检查，再全量执行；token、场景重置、非有限值或原生指标不符即停止。

- `bev_blind`：规划头入口的 BEV 置零。
- `image_black`：原始 RGB 黑图按原管线归一化，值为 `-mean/std`，**不是零输入**。
- `image_zero`：归一化之后 `torch.zeros_like(imgs[0])`。
- `image_shuffle`：按目标 token 的固定散列，从其他 val 场景抽取当前六相机图像，保留目标
  帧标定、command 和标签。记录全部 donor token/scene；两模型配对一致，全部 donor 场景不同。
- `ego_blind`：Ego Query 的九维状态置零。

各分支独立维护 planner memory；三个图像分支还各自维护 encoder 历史，按目标场景边界
重置，完整场景内每帧都执行同一干预。Shuffle 保持真实图像内容分布，但有意破坏图像与
目标标签、几何和时序关联；它减少黑图分布异常这一混淆，不能证明消除了所有分布变化。

| 配置 | 条件 | L2 (m) | CR (%) | CCR (%) | PDMS3 |
|---|---|---:|---:|---:|---:|
| `bev_planner.py` | baseline | 0.567842 | 0.618610 | 4.343296 | 85.931361 |
| `bev_planner.py` | bev_blind | 3.799377 | 9.734974 | 8.009377 | 67.253515 |
| `bev_planner.py` | image_black | 2.091794 | 5.710751 | 5.613075 | 74.890704 |
| `bev_planner.py` | image_zero | 0.606762 | 0.703262 | 4.382366 | 85.221671 |
| `bev_planner.py` | image_shuffle | 0.601077 | 0.703262 | 4.603764 | 85.258888 |
| `bev_planner_ego_query.py` | baseline | 0.322985 | 0.475353 | 3.119099 | 87.920119 |
| `bev_planner_ego_query.py` | bev_blind | 0.357737 | 0.462330 | 3.132122 | 87.623142 |
| `bev_planner_ego_query.py` | image_black | 0.369041 | 0.533958 | 3.294914 | 87.830931 |
| `bev_planner_ego_query.py` | image_zero | 0.325108 | 0.475353 | 3.158169 | 88.001419 |
| `bev_planner_ego_query.py` | image_shuffle | 0.325257 | 0.442795 | 3.112587 | 88.002197 |
| `bev_planner_ego_query.py` | ego_blind | 6.530314 | 9.982418 | 0.286514 | 46.792823 |

两个模型新 baseline 在全部 token 上的局部/全局轨迹与既有 final EMA 最大差均为 0 m，
原生 L2/碰撞指标完全一致。原 `image_blind` 现明确称 `image_black`，其数值保持一致。

`bev_planner.py` 的 `image_zero`/`image_shuffle` L2 仅比 clean 增加 6.85%/5.85%，
与黑图的 +268.38% 明显不同。`bev_planner_ego_query.py` 对应增幅仅 0.66%/0.70%，
黑图为 +14.26%。所以 BEV 置零或黑图退化不能单独证明模型依赖当前视觉场景语义；
归一化零图和真实图像置乱揭示了这一证据边界。各分支仍保留目标帧标定、位姿字段、历史特征
与 command；当前配置关闭历史 BEV 的显式自车运动补偿，不能将字段保留等同于已经启用对齐。
新增Phase 0在同场景33帧隔离出相机跨曝光ego变换的运动通道：冻结LSS后误差明显增加，
同时冻结LSS与camera MLP后静止/高速帧BEV和预测完全相同。完整结果见消融报告，
本表仍是原管线的全量数值，不代表干净的无运动输入对照。

Ego Query 的状态置零 L2 为 6.5303 m，而 BEV 置零为 0.3577 m；状态置零后的预测更接近
静止，不能把同时降低的 CCR 解读为规划改善。所有结论限于这两份单种子权重和该评测协议。

逐时距指标、绝对差、相对差、逐帧预测与 donor 配对均保存。
[无状态模型汇总](../../eval_results/blind_test_audited/bev_planner/summary.json)
· [Ego Query 汇总](../../eval_results/blind_test_audited/bev_planner_ego_query/summary.json)
· [无状态逐帧审核](../../eval_results/blind_test_audited/bev_planner/paired_audit.json)
· [Ego Query 逐帧审核](../../eval_results/blind_test_audited/bev_planner_ego_query/paired_audit.json)。

## 纵向与横向 BEV Input × Grad

固定两份 final EMA、nuScenes val、seed=0、FP32/TF32。按 GT 末点分 stopped/straight/left/right，
每层从 6 个不同场景确定性抽样，共配对 24 帧、22 场景；从场景起点回放 390 帧。
两模型全部回放预测与既有全 val final EMA 最大差均为 0 m。首帧 CPU 独立反向与 PPU
的相对 L2 误差：`bev_planner.py` x/y 为 0.08369%/0.07533%，
`bev_planner_ego_query.py` 为 0.01221%/0.01176%。

归因公式不变：对实际 command 的每个累计 waypoint x/y 分别求梯度，
`A[t,h,w] = ||Grad(F)[t,:,h,w] × F[:,h,w]||₂`，再取六个时距均值。
相对图除以空间总量；原始图保持该幅值，所有模型/轴使用相同线性色标 `[0,0.001]`。
相对图明确标记逐图 PowerNorm；所有标题写原始 q99/max，Ego Query 另写 Ego/BEV 能量比。
[固定色标原始幅值对比](../../figure/bev_attribution/raw_comparison.png)。

下表均是逐帧统计量的等权均值；q99/max 的均值与聚合原始图的 q99/max 不是同一统计量。

| 配置 | 轴 | 原始 sum | 原始 q99 | 原始 max | 归一化峰值（%/cell） |
|---|---|---:|---:|---:|---:|
| `bev_planner.py` | x | 0.462578 | 0.000390902 | 0.031142 | 4.96575 |
| `bev_planner.py` | y | 0.0446209 | 4.05967e-05 | 0.00158227 | 5.83143 |
| `bev_planner_ego_query.py` | x | 0.15635 | 4.10849e-05 | 5.0045e-05 | 0.0443515 |
| `bev_planner_ego_query.py` | y | 0.0399199 | 7.82428e-06 | 9.36319e-06 | 0.0390508 |

空间相关性按每帧计算，再等权取均值。黑图使用独立的完整场景历史；LOO 是六次
“仅当前帧单相机置为原始黑图”的归因均值，每次使用完全相同的 clean 前序 encoder 历史。
`||F||` 是通道 L2，`||Grad||` 是通道 L2 后六时距均值。

| 配置 | 比较 | x Pearson / cosine | y Pearson / cosine |
|---|---|---:|---:|
| `bev_planner.py` | x vs y | 0.987903 / 0.986095 | 同左 |
| `bev_planner.py` | clean vs image_black | 0.690176 / 0.695943 | 0.697413 / 0.706558 |
| `bev_planner.py` | clean vs LOO 均值 | 0.903238 / 0.904718 | 0.920027 / 0.922900 |
| `bev_planner.py` | Grad×F vs F | 0.415887 / 0.335759 | 0.430201 / 0.367243 |
| `bev_planner.py` | Grad×F vs Grad | 0.982019 / 0.975740 | 0.977915 / 0.958585 |
| `bev_planner_ego_query.py` | x vs y | 0.972602 / 0.979176 | 同左 |
| `bev_planner_ego_query.py` | clean vs image_black | 0.892788 / 0.935502 | 0.877742 / 0.939532 |
| `bev_planner_ego_query.py` | clean vs LOO 均值 | 0.995541 / 0.997762 | 0.995577 / 0.998110 |
| `bev_planner_ego_query.py` | Grad×F vs F | 0.746296 / 0.873033 | 0.783681 / 0.907996 |
| `bev_planner_ego_query.py` | Grad×F vs Grad | 0.866628 / 0.904005 | 0.585774 / 0.880870 |

删除实验固定 planner 输入：删除最高归因的 `ceil(5% × H × W)` 个空间格点的全部通道，
与同样数量格点的 20 次确定性随机删除比较；每次恢复独立 head 状态。
`ΔTraj` 是相对 clean 的六个 waypoint 欧氏距离均值（不是 GT L2），胜出指 Top 的轨迹变化更大。
未删除的对照重算与 clean 差 <1e-4 m。

| 配置 | 轴 | Top-5% ΔTraj (m) | Random-5% ΔTraj (m) | 胜出率（480 对照/轴） |
|---|---|---:|---:|---:|
| `bev_planner.py` | x | 2.820945 | 0.024842 | 100.0% |
| `bev_planner.py` | y | 2.902047 | 0.024986 | 100.0% |
| `bev_planner_ego_query.py` | x | 0.105445 | 0.009793 | 100.0% |
| `bev_planner_ego_query.py` | y | 0.102445 | 0.009791 | 100.0% |

Ego Query 同时对 9 维 `gt_ego_lcf_feat` 求 Input×Grad，能量定义为逐 waypoint 的
`Σ(Input×Grad)²` 再取六时距均值；BEV 同样对全部 4,194,304 个元素求平方和。
下表为逐帧比值均值，按元素归一化比为 `(Ego能量/9)/(BEV能量/4,194,304)`。

| 轴 | Ego 原始能量 | BEV 原始能量 | Ego/BEV 原始能量比 | 按元素归一化能量比 |
|---|---:|---:|---:|---:|
| x | 142.365 | 6.43545e-06 | 2.6166e+07 | 1.21943e+13 |
| y | 1.16259 | 2.77951e-07 | 3.15127e+06 | 1.4686e+12 |

x/y 高相关是权重的真实特征，不能解读为清晰的纵横语义分工。Ego Query 的局部归因能量
由自车状态主导，黑图与 clean 的图形仍高度相似，LOO 均值与 clean 更接近。Top 删除比随机
有效表明局部排序具有干预作用，但其平均 ΔTraj 只有约 0.10 m；不能仅凭相对色阶把它
描述成强视觉依赖。平方能量比受模型局部导数与输入表征影响，不是全局因果贡献百分比。
分层样本不代表全 val 频数；未做全量归因或跨种子置信区间。

轨迹叠图删除了错误的 `+lidar2ego_translation`，仅做 LiDAR ego → CAM_FRONT ego 刚体变换。
用户确认采用保留真实变换的验收口径：四例 pred/GT 共起点，独立齐次变换的最大残差为 6.85e-13 m。静止示例 `scene-0925/4827`
两条轨迹起点距 CAM_FRONT 原点均为 0.00118742 m，满足 <0.05 m。
其余直行/左转/右转示例分别为 0.186561/0.265024/0.165905 m：这是约 35–37 ms 的
真实 ego 位姿时差，不能在保留真实刚体变换的同时宣称绝对距离全部 <0.05 m。
图中直接标注该位移，未平移热图、GT 框或车道线来伪造共原点。

每个模型保存 20 张图（四例 × 两轴 × 相对/原始，加四张聚合图），以及每帧原始数组、
黑图/LOO 数组、随机删除值和统计。
[无状态汇总](../../eval_results/bev_attribution/bev_planner/summary.json)
· [Ego Query 汇总](../../eval_results/bev_attribution/bev_planner_ego_query/summary.json)
· [无状态图件](../../figure/bev_attribution/bev_planner/)
· [Ego Query 图件](../../figure/bev_attribution/bev_planner_ego_query/)。

## 产物与复现入口

服务器路径均相对 `/ada/yjy/DirectE2E`；本地仅保留已取回的证据。

- 训练：`work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908/`；
  原始日志 `20261203_190828.log.json`、`20261203_231309.log.json`，
  本地副本为 `original.log.json`、`resumed.log.json`；含checkpoint、TensorBoard、恢复内存日志。
- [首100步记录](../../work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908/first100.json)、
  [逐epoch训练数据](../../work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908/epoch_train.csv)、
  [日志窗口](../../work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908/train_windows.csv)。
- 修复后评测：`eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/geometry_fixed_20261204/`；
  远端含source.patch、代码/权重SHA256、rank日志和逐帧预测。
  本地[raw汇总](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/geometry_fixed_20261204/raw/curve_summary.json)、
  [EMA汇总](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/geometry_fixed_20261204/ema/curve_summary.json)、
  [raw分组](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/geometry_fixed_20261204/raw/scenario_metrics.csv)、
  [EMA分组](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/geometry_fixed_20261204/ema/scenario_metrics.csv)
  与两份checkpoint各四rank逐帧预测、provenance及exit_status已保留。
- 当前训练与恢复入口：`env/train.py`；评测：`env/evaluation/val_curve.py`；
  图件：`env/evaluation/plot_train.py`。
