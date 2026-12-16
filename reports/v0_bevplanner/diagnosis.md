# BEV-Planner 推理几何修复实验

更新：2026-12-04。全量结果与配置见 [基线实验](BEVPLANNER_BASELINE.md)。

## 已确认的主因

当前厂商 Torch `2.9.0+ali.10.ppu2.1.0.cu130` / PPU 栈上，batch=1
且点集较大的广播 `matmul` 返回错误数值。已定位到本模型两处：

1. `LSSViewTransformerFunction.get_lidar_coor` 最后的 BDA 3×3 坐标变换。
2. `BEVPlanner.fuse_history` 的 4×4 历史采样网格变换。

正式训练每卡 batch8，在已测试同形状算子中正常；逐帧验证 batch1
触发错误。旧12 raw epoch与final EMA结果均受影响，错误推理产物已从本地和
远端删除，不能用于判断模型能力或过拟合；保留固定输入诊断对照证据。

这里定位的是当前运行栈的算子路径，不推断所有 PPU 版本或 NVIDIA
CUDA 都有同样问题。该结论不等于对完整训练所有算子的全面审计。

此前预检的缺口：BEVPool测试只覆盖池化核的小张量，真实两帧Val
预检只验证能执行、数值有限、输出结构和token有效，没有验证几何
正确性，也没有对比CPU及训练batch。错误坐标仍然有限，因此这些
检查都能通过。现已补上实际几何函数跨设备/跨batch回归要求。

## 因果证据

固定 final raw `iter_10548.pth`、相同输入、seed0、原 test pipeline、
FP32/TF32，不改变权重、BN 模式、标签或样本选择。

- 原预测八帧重放逐元素完全一致；改用官方 SyncBN eval 也逐元素
  一致，排除独立入口未转换 SyncBN 的猜测。
- 逐层 BN eval 与 CPU 计算相符。depth 特征方差接近训练 running
  variance，进入 BEV/历史后骤降；改变 BN 为 batch 统计只能缓解，
  不是有效修复，也未用于正式复评。
- 真样本坐标逐阶段比较：减平移、去图像增强和深度乘法误差0；
  相机外参阶段最大误差 `1.72e-5m`；BDA 广播乘法后误差突增至
  **4975.871m**。即使 BDA 为单位矩阵也不成立。
- 将同一输入复制为 batch8，原坐标实现与 CPU 最大误差仅
  `1.72e-5m`，其 BEV 输出与 CPU 几何生成的 BEV 完全一致。
  batch1 错误几何仅留下7538个落入网格的点。
- 在给定错误坐标下，BEVPool CUDA 累加与独立 CPU index-add
  最大误差 `1.91e-6`，说明不是该池化累加核产生了主要错误。
- 独立随机小程序复现大点集 3×3、4×4 广播乘法 batch1 错误，
  batch2/4/8 正常；显式 `bmm` 全部与 CPU 一致。42点轨迹变换未
  触发错误，未无根据修改该函数。

修复只将上述两处变换写为 `bmm(matrix, points.transpose(...))`，
数学公式、模型结构、权重、梯度目标和运行参数保持原意。

将修复用于`bev_planner_ego_query.py`训练时，真实batch8 smoke发现BDA的bmm结果经transpose
恢复形状后内存不连续，进入`voxel_pooling_prepare_v2`的`coor.long().view`
报错。已在`get_lidar_coor`返回前增加一处`.contiguous()`恢复连续布局。
真实相机标定的CPU/PPU、batch1/8、单位与旋转缩放BDA及历史恒等映射复核通过，
10项检查最大误差2.29e-5；单卡和四卡每卡batch8的两步训练及raw/EMA保存通过。
证据在`work_dirs/bevplanner_b/ppu4_bs32_seed0_20261204_2118/preflight/`。
该修复仅改变内存布局；已有有效batch1推理结果不因此作废。

| 相同八帧对照（局部诊断） | Avg L2 (m) |
|---|---:|
| 原始错误实现 | 6.91901 |
| 仅非 backbone BN 改 batch 统计（诊断，不用于复评） | 2.25251 |
| 仅修 BDA 乘法，保持 eval BN | 0.65930 |
| BDA + 历史网格均修正，保持 eval BN | 0.42399 |

扩大到前4场景160帧（136个完整3s样本），同 token 对比 L2
`3.59301 → 0.63623m`，完整未来子集 loss `1.24065 → 0.37089`。
这些是因果预检，不是论文精度复现。

## 数据与其它假设核验

- 全28130 train / 6019 val 从每帧 LiDAR sensor 全局位置差分，再
  旋转到当前 ego 方向，独立重算官方 converter 定义的轨迹。
  最大差分别 `7.67e-6m` / `4.98e-6m`；所有未来有效mask匹配。
  这是官方 sensor-displacement 定义的校验，不另改成 ego-origin GT。
- 官方 split 精确匹配700/150 scenes；每场景 prev-token链顺序正确。
- 全6019 val 原始 pickle 与 indexed缓存的 token、轨迹、mask、
  ego feature及位姿字段逐条一致，排除恢复时缓存转换污染这些字段。
- 原无状态基线代码相对官方 `01c28d6` 的 PPU 适配未改 planner 结构或
  轨迹 loss；此次几何修复前两处错误代码也与官方一致。
- BN训练计数在epoch1/7/12分别879/6153/10548；冻结 backbone BN
  计数0且running statistics不变。冻结状态与checkpoint步数核验通过。
- 没有调学习率、延长训练、重置BN或用验证标签重新校准权重。

证据：[标签与split审计](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/diagnosis_20261204/labels_audit.json)、
[逐阶段几何误差](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/diagnosis_20261204/geometry_stages.json)、
[独立算子复现日志](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/diagnosis_20261204/matmul_repro.log)、
[多场景对照](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/diagnosis_20261204/multiscene_summary.json)。

## 执行阶梯与停止条件

固定权重、原生split/标签、seed0、FP32/TF32；不进行optimizer更新。
先查源码、checkpoint/BN与汇总，再对连续少量样本原样重放；逐次改变BN实现、
输入处理或几何运算一个因素，用CPU参考核对。故障得到因果证据后才等价修复，
重复相同样本，再扩大到完整场景，最后独立全量验证final raw/EMA。
遇到非有限tensor、token/label来源不匹配、原样重放失败、资源争用或无法解释
的副作用则停止。诊断中的batch BN干预不用于论文指标。

## 证据与实现

本实验保留的是算子、标签审计及固定输入的修复对照；错误代码产生的旧全量
推理结果及曲线已从本地删除；用户明确授权后，远端旧`raw/ema/val_curve`
及本轮旧对照图也已删除，[清理记录](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/diagnosis_20261204/obsolete_cleanup.json)。
修复后完整raw/EMA、12个raw epoch评测及几何评分见基线实验；未重训。
固定输入诊断对照与全量结果分别保留，不混用为同一评测规模。

- [修复后预测审计](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/diagnosis_20261204/corrected_prediction_audit.json)
- [修复补丁](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/diagnosis_20261204/geometry_fix.patch)
- [CPU等价性检查](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/diagnosis_20261204/geometry_fix_verification_cpu.json)
- [PPU实际函数回归检查](../../eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/diagnosis_20261204/geometry_fix_verification_ppu.json)：
  batch1/8、旋转缩放增强对独立NumPy参考及历史恒等映射全部通过；
  PPU几何最大误差不超过2.29e-5m，历史恒等映射最大误差1.55e-5。
- [诊断程序](../../env/evaluation/diagnose.py)、[最小算子复现](../../env/evaluation/check_geometry_matmul.py)、
  [标签审计](../../env/evaluation/audit_labels.py)、[复评](../../env/evaluation/val_curve.py)

新增数值preflight须包含batch1、训练batch及CPU参考；仅有限loss、算子smoke
或checkpoint strict load不足以证明完整精度链路正确。
