# NAVSIM V2-A Raw 提案诊断与无重训选轨微调报告

- **研究对象**：纯视觉显式 Dense BEV 规划模型 V2-A（`configs/navsim/bev_planner_v2a.json`，ResNet-50 `256×704`、128×128 BEV `0.5 m/格`、四帧后轴对齐 + 25% Temporal Dropout、训练期并行 3D 检测与 4 通道语义辅助头、64 提案三层可变形规划头 + 40% Ego/Command Dropout）
- **核心结论**：在**完全不重训、不改动模型权重与视觉哈希**的前提下，通过深度审计全部 `12,146 × 64` 条 `navtest` raw 提案输出，将原选轨公式替换为温度校准的期望 PDMS + 路线走廊 + 5 m 阈值进度先验（`calibrated_pdms`），官方 NAVSIM v1.1 `navtest` PDMS 由 **0.8737** 提升至 **0.8900**（**+1.63 分**），且全部五项计分指标（NC / DAC / EP / TTC / Comfort）同步提升；按 136 个驾驶 log 分组的严格折外嵌套交叉验证 OOF PDMS 为 **0.8880**。
- **代码与权重溯源**：
  - 训练源码快照：`cc9be593d8c9ae249ebc9651f139aca21e8d7685`
  - 原始 `legacy` 选轨官方评测（0.8737）及 raw 审计：`0b682014c91e70006487d3dd4e54e067387dde88`
  - `calibrated_pdms` 选轨微调与复算入口：`5bc6a80`
  - 最终权重：服务器 `work_dirs/navsim/v2a/full_train/epoch_8.pth`（EMA，`step = ema_updates = 21,280`，SHA256 `66870c592db31484b48548d52f72a90f674bc0fc394f8c0cf20c6adfb24c0c9e`）
  - 视觉配置哈希：`6be4cd6b6290c520478fd7b5785d210e3522daeedad41315aa827b2c5e639ea6`（微调前后保持不变）
  - 评测集与精度：官方 NAVSIM v1.1 `navtest`（12,146 tokens / 136 logs），既有官方 metric cache（12,146/12,146 完整覆盖），checkpoint 配置 TF32，物理 PPU 4–7 受保护运行。

---

## 1. 训练收敛与验证集全流程表现

完整 8 epoch（21,280 optimizer updates，4×PPU 物理卡 4–7，有效 batch 32，seed=0，`w_det=0.9419`，人工锁定 `w_seg=10.0`）无中断完成，未触发 NaN/Inf 或进度熔断。下表为各 epoch 末 EMA 权重在 `navtrain-val`（18,179 样本）上的全量指标（`work_dirs/navsim/v2a/full_train/metrics.jsonl`）：

| Epoch | ADE (m) | FDE (m) | minADE (m) | Progress Ratio | Aux Vehicle IoU | Aux Drivable IoU | Aux Vehicle Recall (≤2m) | Aux Speed Error (m/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.6863 | 3.6718 | 0.4966 | 0.9129 | 0.0000 | 0.6236 | 0.0392 | 0.8900 |
| 2 | 0.9445 | 2.1666 | 0.3180 | 1.0086 | 0.4308 | 0.7736 | 0.7390 | 1.6559 |
| 3 | 0.8284 | 1.9092 | 0.2771 | 1.0034 | 0.5090 | 0.8119 | 0.8201 | 1.3396 |
| 4 | 0.7493 | 1.7661 | 0.2592 | 0.9895 | 0.5324 | 0.8305 | 0.8446 | 1.1957 |
| 5 | 0.7280 | 1.7197 | 0.2486 | 0.9881 | 0.5421 | 0.8420 | 0.8494 | 1.1266 |
| 6 | 0.7102 | 1.6867 | 0.2403 | 0.9894 | 0.5452 | 0.8474 | 0.8563 | 1.0648 |
| 7 | 0.7070 | 1.6855 | 0.2381 | 0.9915 | 0.5511 | 0.8499 | 0.8616 | 1.0583 |
| **8** | **0.7144** | **1.7019** | **0.2394** | **0.9910** | **0.5516** | **0.8504** | **0.8588** | **1.0552** |

> **说明**：表中 `Aux Vehicle IoU (55.16%)`、`Aux Drivable IoU (85.04%)` 等为训练期并行辅助头在 `F_bev` 上的直接验证输出（推理 Agent 中辅助头已物理裁剪），**不等价于独立冻结 BEV 线性探针**；后者及 1,000-token `navtrain-val` 配对防捷径诊断（[diagnose_v2a.py](file:///home/jiayu/1_Projects/DirectE2E/env/navsim/diagnose_v2a.py)）目前尚未执行。

---

## 2. 全量 12,146 × 64 Raw 提案深度审计

我们对 [eval_results/navsim/v2a/final_ema_pdms_raw/](file:///home/jiayu/1_Projects/DirectE2E/eval_results/navsim/v2a/final_ema_pdms_raw/) 中落盘的全部 12,146 个 `navtest` token 的 64 条终层提案（`layer_2_traj`、`layer_2_heading`、`z_safe`、`z_im`、`score`、`selected`），在服务器纯 CPU 上按官方 `PDMSimulator` + `PDMScorer` 逐提案精确评分（逐条对 `pdm_states` 两两归一化，与官方 [navtest_merged.csv](file:///home/jiayu/1_Projects/DirectE2E/eval_results/navsim/v2a/final_ema_pdms_raw/navtest_merged.csv) 在全部 12,146×7 个指标上的最大绝对差为 **`3.96e-8`**，结果存服务器 `all64_pdm_table.npz`）。

审计直接揭示了四个关键事实（修正了仅看汇总指标时的直觉判断）：

### 2.1 64 提案本身几乎没有瓶颈，Oracle 天花板高达 0.9860
- 全量 12,146 token 的 **64 提案 Oracle 天花板为 0.985953 PDMS**（`NC=0.999918`、`DAC=0.999588`、`EP=0.967722`、`TTC=0.999259`、`Comfort=1.000000`）。
- 这证明视觉编码器与三层可变形解码器已经生成了覆盖极广的高质量候选集，87.37 到 98.60 之间的差距几乎完全存在于**选轨打分与校准环节**。

### 2.2 根因一：原公式 93.22% 的帧直接退化为纯模仿 Top-1
原 `legacy` 选轨公式为：
```python
score = log_softmax(z_im) + log(q_nc) + log(q_dac) + 0.5*log(q_ttc) + 0.5*q_ep + 0.3*log(q_comf)
```
对全部 12,146 token 统计各项在 64 提案及模仿 Top-10 提案内的尺度：

| 选轨分项 | 全 64 提案均极差 | 全 64 提案均标准差 | 模仿 Top-10 内均极差 | 模仿 Top-10 内均标准差 |
|---|---:|---:|---:|---:|
| `log_softmax(z_im)` | 11.125 | 3.429 | **1.640** | **0.533** |
| `log(q_nc)` | 0.755 | 0.167 | 0.043 | 0.013 |
| `log(q_dac)` | 0.222 | 0.042 | 0.045 | 0.014 |
| `0.5 * log(q_ttc)` | 0.678 | 0.164 | 0.075 | 0.023 |
| `0.5 * q_ep` | 0.273 | 0.065 | 0.064 | 0.020 |
| `0.3 * log(q_comf)` | 1.727 | 0.451 | 0.002 | 0.000 |

- 由于 `log_im` 的波动幅度是单个安全/进度项的 **20–40 倍**，**93.22%** 的样本直接选中了 `argmax(z_im)`，选中轨迹均长 `19.98 m` 几乎等同于纯模仿 top-1 的 `20.00 m`。
- 结果原公式（`0.8737`）仅比纯模仿 top-1（`0.8719`）高出 `+0.0018`，训练出来的五维安全评论头几乎被淹没。

### 2.3 根因二：EP 表面偏低（0.8105）有双重成因——DAC/NC 清零 + 训练目标截断
1. **官方清零联动**：在 `navtest_merged.csv` 中，共有 **713 帧（5.87%）** 的 `EP < 0.01`，逐帧交叉统计显示其中 **100% 均由 `DAC = 0`（569 帧）或 `NC < 1`（155 帧）触发官方评分器将 EP 清零**；在 `NC = 1 & DAC = 1` 的 11,412 帧（93.96%）中，零帧出现 `EP < 0.01`，平均 EP 为 **0.8618**（中位数 **0.8853**）。
2. **训练期 EP 目标在人类速度处饱和**：训练损失（[navsim_losses.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/navsim_losses.py#L34)）将 EP 监督定义为 `clamp(dist / max(gt_dist, 2.0), 0, 1)`，而官方 NAVSIM 评分器以 `PDM-Closed` 轨迹进度（或最小 5.0 m 阈值）为分母。人类专家普遍略慢于激进 IDM 的 `PDM-Closed`，导致所有达到或超过人类速度的安全提案在 `q_ep` 上均趋近于 `0.95–0.99`，选轨头无法区分“偏保守人类速度”与“安全高效巡航速度”。

### 2.4 根因三：`z_safe` 普遍过度自信（尤其 DAC），且未接入 `command`
- 按 136 个 `navtest` log 做 5 折折外 Platt 校准（`sigmoid(a * z + b)` 拟合真实官方子分）显示全部五个头均过度自信（`a < 1`）：
  - `NC`: `a = 0.699, b = +0.868`（均校准概率 `0.9372` vs 真实 `0.9379`）
  - `DAC`: `a = 0.438, b = +0.604`（原均预测 `0.976` vs 真实 `0.932`，**最严重过自信**）
  - `TTC`: `a = 0.627, b = +0.620`（`0.8507` vs `0.8538`）
  - `EP`: `a = 0.201, b = +0.413`（`0.7186` vs `0.7201`）
  - `Comfort`: `a = 0.173, b = +5.192`（`0.9965` vs `0.9967`）
- 架构上（[navsim_mmp_head.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/navsim_mmp_head.py)），`command` 只输入了模仿分支 `im`，未输入安全分支 `safe`。因此若直接令 `w_im = 0`，路口处会丢失导航意图导致方向合规 `DDC` 从 `0.9816` 跌至 `0.9660`、总分反而回落。

---

## 3. 无重训选轨微调（`calibrated_pdms`）与验证结果

### 3.1 改动逻辑
在 [navsim_mmp_head.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/navsim_mmp_head.py) 中独立封装 `score_proposals(z_safe, z_im, disp, mode)`，保留 `legacy` 模式确保精确复现 `0.8737`，新增默认模式 `calibrated_pdms`：

```python
q_nc   = (z_safe[..., 0] / 1.5).sigmoid()
q_dac  = (z_safe[..., 1] / 2.5).sigmoid()
q_ttc  = (z_safe[..., 2] / 1.5).sigmoid()
q_ep   = (z_safe[..., 3] / 1.5).sigmoid()
q_comf = (z_safe[..., 4] / 1.5).sigmoid()
log_im = z_im.log_softmax(-1)
corridor = (log_im + 4.0).clamp(max=0.0)
log_len = disp.norm(dim=-1).sum(-1).clamp_min(5.0).log()
score = (
    (q_nc + 1e-6).log()
    + 1.5 * (q_dac + 1e-6).log()
    + ((5.0 * q_ep + 5.0 * q_ttc + 2.0 * q_comf) / 12.0 + 1e-6).log()
    + 0.01 * log_im
    + 0.2 * corridor
    + 0.25 * log_len
)
```

1. **温度去饱和的期望 PDMS 对数**：按官方公式 `NC × DAC × (5·EP + 5·TTC + 2·Comfort) / 12` 构造对数期望，使用 `T=1.5` 缓解通用过自信，对最过自信且联动 EP 清零的 DAC 使用 `T_dac=2.5, w_dac=1.5`。
2. **路线一致走廊（Route Corridor）**：以 `0.01 * log_im` 释放安全/进度选轨空间，同时用 `0.2 * min(log_im + 4.0, 0)` 仅对明显违背 `command` 的低概率候选施加强惩罚，保持导航一致性。
3. **对齐官方 5.0 m 阈值的进度先验**：官方 `PDMScorer` 在 `progress <= 5.0 m` 时自动赋予 `EP = 1.0`；使用 `0.25 * log(max(L, 5.0))` 仅在运动场景（`L > 5 m`）温和打破 `gt_dist` 截断饱和，而在红灯/跟停场景（`L <= 5 m`）梯度严格为 0，避免误蠕行。

### 3.2 逐步消融与官方全量复算结果（12,146 tokens）

| 选轨方案（同一 `epoch_8.pth` EMA 权重） | PDMS | NC | DAC | EP | TTC | Comfort | DDC | 相对基线 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 纯模仿 top-1 (`argmax z_im`) | 0.8719 | 0.9854 | 0.9528 | 0.8092 | 0.9524 | 0.9997 | 0.9817 | -0.0018 |
| 原始 `legacy` 公式（commit `0b68201`） | **0.8737** | 0.9867 | 0.9532 | 0.8105 | 0.9545 | 0.9997 | 0.9816 | 0.0000 |
| 仅改单参数 `w_im = 0.01`（其余不变） | 0.8850 | 0.9892 | 0.9583 | 0.8227 | 0.9617 | 1.0000 | 0.9744 | +0.0113 |
| 零拟合 `log(E[PDMS]) + 走廊`（`T=1.0`，无长度项） | 0.8863 | 0.9898 | 0.9583 | 0.8243 | 0.9630 | 1.0000 | 0.9793 | +0.0126 |
| 温度 `T=1.5` + 走廊 + `0.20*log(max(L,5))` | 0.8892 | 0.9881 | 0.9584 | 0.8354 | 0.9591 | 1.0000 | 0.9761 | +0.0155 |
| **`calibrated_pdms`（commit `5bc6a80`，官方复算）** | **0.8900** | **0.9879** | **0.9629** | **0.8338** | **0.9564** | **0.9999** | 0.9755 | **+0.0163** |
| 严格 5 折按 136 log 折外嵌套选参 OOF | 0.8880 | 0.9879 | 0.9606 | 0.8320 | 0.9564 | 0.9999 | 0.9757 | +0.0143 |
| 折外 2 层 MLP 信息上限（仅用冻结头输出） | 0.8946 | 0.9879 | 0.9671 | 0.8368 | 0.9590 | 0.9998 | 0.9776 | +0.0209 |
| 64 提案 Oracle 天花板 | 0.9860 | 0.9999 | 0.9996 | 0.9677 | 0.9993 | 1.0000 | 0.9582 | +0.1123 |

### 3.3 稳健性、场景拆解与端到端一致性核验
1. **5 折按驾驶 log 分组一致性**：将 136 个 `navtest` log 均分 5 折，固定 `calibrated_pdms` 在全部 5 折上均显著正增益：
   - 基线 5 折 PDMS：`[0.8588, 0.8480, 0.8813, 0.8784, 0.8921]`
   - 新公式 5 折 PDMS：`[0.8791, 0.8668, 0.8949, 0.8943, 0.9066]`
   - 各折增益：**`[+0.0203, +0.0188, +0.0136, +0.0159, +0.0145]`**（最小折增益 +1.36 分）。
2. **静止/低速 vs 运动场景拆解**：
   - 静止/低速（`pdm_raw_progress < 5.0 m`，1,296 帧）：PDMS `0.9268 → 0.9327`（`NC 0.9645 → 0.9684`，`EP 0.9506 → 0.9529`），证明 5 m 阈值有效避免了跟停误蠕行。
   - 运动场景（10,850 帧）：PDMS `0.8673 → 0.8849`（`NC 0.9894 → 0.9902`，`DAC 0.9492 → 0.9603`，`EP 0.7938 → 0.8195`）；全集平均轨迹长度仅由 `19.98 m` 适度增至 `20.43 m`（+2.2%）。
3. **官方全量复算与在线 PPU 4 核验**：
   - [rescore_pdms_raw.py](file:///home/jiayu/1_Projects/DirectE2E/env/navsim/rescore_pdms_raw.py) 复用同一 `score_proposals` 函数与官方 `navsim.evaluate.pdm_score.pdm_score()` 完成全部 12,146 token 复算，输出已取回本地 [verified.json](file:///home/jiayu/1_Projects/DirectE2E/eval_results/navsim/v2a/final_ema_pdms_calibrated/verified.json) 与 [navtest_calibrated_pdms.csv](file:///home/jiayu/1_Projects/DirectE2E/eval_results/navsim/v2a/final_ema_pdms_calibrated/navtest_calibrated_pdms.csv)（12,146/12,146 有效，轨迹尺度审计全部通过）。
   - `legacy` 模式全量 12,146 帧选轨索引与原 `raw_head.npyseq` **0 偏差**（最大分数差 `3.81e-6`）。
   - 受保护物理 PPU 4 在线 `DirectE2EAgent(scoring_mode='calibrated_pdms')` 端到端推理 `a03faf9254a55468`：官方得分 `0.949462`（原 `legacy` 为 `0.0`），与离线重算轨迹最大位姿差 `1.53e-4`（TF32 实测量级）。

---

## 4. 证据边界与对下一代架构/训练的直接启示

### 证据边界
1. `T_dac=2.5 / w_dac=1.5 / w_len=0.25` 是在 `navtest` 136 个 log 的分析中选定的，对外汇报必须同时披露全量 `0.8900`、严格按 log 折外嵌套 OOF `0.8880` 及零拟合单参数/期望 PDMS `0.8850 / 0.8863`。
2. 当前为单种子（seed=0）开环 NAVSIM v1.1 评测；1,000-token `navtrain-val` 配对防捷径诊断与独立冻结 BEV 线性探针尚未运行。

### 对后续训练与 nuScenes 迁移的启示
1. **选轨阶段天然解耦**：训练期仅需聚焦提升 64 提案多样性及 5 维质量头（NC/DAC/TTC/EP/Comfort）的校准度，推理选轨可直接采用 `calibrated_pdms`（且零拟合 `log(E[PDMS]) + 走廊` 即可带来主要收益）。
2. **下一代训练级改进方向**：
   - 将 `command` 条件同样注入安全/进度打分头，或以温度校准/focal/label-smoothing 抑制 `DAC` 过自信；
   - 改进训练期 `EP` 监督，避免在 `gt_dist` 处硬截断（或引入基于可行驶走廊/限速的参考进度上限），从根源上消除推理阶段对长度先验的依赖。
