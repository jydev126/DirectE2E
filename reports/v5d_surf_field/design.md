# DirectE2E V5-D (`v5d_surf_field`) 表面锚定双层连续三维特征场架构设计规格书

> **命名说明：** `v5d_surf_field` = **Surface-Anchored Dual-Tier 3D Feature Field**（表面锚定双层连续三维特征场）。与 V5-A（`v5a_ego3d`，单尺度 3D-RoPE）、V5-B（`v5b_shell`，深度壳局部采样）、V5-C（`v5c_latent`，固定 456 槽 $Z=0$ 欧拉网格）区分，V5-D 将研究焦点收敛到端到端框架的**中间三维隐空间**本身。

---

## 1. 框架定位、设计原则与演进契约

### 1.1 DirectE2E 总体研究框架

V5 系列的核心目标是在统一框架下探索最优的**三维空间隐表征（Latent World Space）**，明确四段式模块边界，使每一段均可独立迭代升级而不破坏其余部分：

```text
多视角原始图像 (8 × 1080 × 1920)
   │
   ▼
[Stage 1 · 视觉编码器 Encoder]     当前：冻结双教师 (DINOv3 ViT-S/16 + Depth Pro 2-S)
   │                               未来：蒸馏为单一轻量多尺度视觉-几何学生网络
   ▼
[Stage 2 · 三维隐空间 WorldState]  ★ V5-D 核心设计焦点 ★
   │                               自车度量对数极坐标双高度表面锚点流形 (M = 1,280)
   │                               + 细层高分辨率视觉-几何视角场 (36×64) 与双统计深度壳 (72×128)
   │                               原生支持多帧时序刚体对齐叠加 (V5-D-Temporal)
   ▼
[Stage 3 · 规划器 Planner]         当前：权重共享运动学三轮精修 (KinematicBicycle + AdaLN)
   │                               未来：无缝替换为条件 Flow Matching (v_θ(Z_τ, τ | WorldState))
   ▼
[Stage 4 · 评分器 Scorer]          当前：沿用 V4 经验证的物理合规打分 + Energy 选轨
   │                               未来：接入任意组大小 G 的 GRPO 策略优化
   ▼
最终规划轨迹 (4 s / 8 点局部 SE2)
```

### 1.2 五条核心架构原则

1. **真双分辨率视觉-几何金字塔与双统计深度壳（True Act3D Multi-Scale Pyramid）：** 抛弃旧版 543 GiB 低清缓存，释放冻结双教师原有的高分辨率表征——保留 DINOv3 原生 `36×64` 语义（密度较 `16×28` 提升 $5.14\times$）、Depth Pro 2 `DPTDecoder` 融合 4 层金字塔后的 `36×64` 锐利边缘特征，以及精确 `15×15` 对齐的**双通道深度壳 `[d_med, d_near]`（`72×128`）**，防止中值池化抹除细杆/锥桶等前景遮挡物。
2. **自车度量空间表面锚定，彻底消除透视俯仰近距偏置（Pitch-Invariant Surface-Anchored World）：** 不使用固定 $Z=0$ BEV 网格，也不使用对相机俯仰角极度敏感的图像分块近点池化（图像级联近点选择会在下俯 `1.1°` 时将远端路面锚点从 `104 m` 压缩至 `28 m` 并把近车与远路特征混叠到同一坐标）；而是直接在自车三维度量空间中将全部 `18,432` 个 `36×64` 观测点按**对数径向环 × 前密方位扇区 × 地面/高空双高度层**聚合成固定容量的 **`M = 1,280`** 个表面锚点，每个有效锚点以簇内精确 FP32 三维质心 `(x, y, z)` 为坐标、特征与坐标严格同源、天然去重跨相机重叠、彻底与相机俯仰角解耦。
3. **纯场景解耦与原生时序可扩展（Scene-Only & Temporal-Ready）：** 隐空间 `WorldState` 每帧仅构建一次，与候选轨迹和导航指令完全无关；所有世界锚点均位于统一自车度量三维系并携带时间戳 $\Delta t$，未来叠加 $H$ 帧历史仅需将历史 `S_world` 按 $T_{\text{ego}_0 \leftarrow \text{ego}_{t-k}}$ 刚体对齐并接入预留的时序交叉注意力槽位，复杂度随历史帧数线性增长 $O(H \cdot M^2)$。
4. **物理一致的局部探针与真实车身外包络足迹（Occlusion-Safe Probe & 7-Point Vehicle Envelope）：**
   - 局部探针 $\Phi_{\text{fine}}$ 严格分离**绝对观测置信度 $C_{\text{obs}}$** 与**多相机相对视觉权重 $w_c$**，避免单相机重度遮挡被归一化洗白为满分权重，并确保重叠区边缘可见相机压倒中心遮挡相机；
   - 车身查询不再只查中轴四圆心（`y = 0` 无法在无 GT SDF 时直接分辨 `1.10 m` 压沿与 `1.50 m` 安全），而是直接覆盖与 NAVSIM 官方 DAC 对齐的**7 点真实车身外包络（四角 + 左右中腰 + 前中轴）**，并按左右侧分路保留横向手性。
5. **稳健底座与清晰演进边界（Proven Planner & Scorer Backbone）：** 仅在 Planner 内部三轮同构精修间遵循 Act3D `weight_tying`（配 `AdaLN` 调制，原生对接 Flow Matching）；Planner 与 Scorer 共享 `WorldState` 和 $\Phi_{\text{fine}}$，但各自使用独立的全局读头 $\Phi_{\text{global}}^{\text{plan}} / \Phi_{\text{global}}^{\text{score}}$ 且对 Scorer 传入的**全部运动学张量（`poses, v, a, kappa`）完整 `detach`**。暂不采用 V4-B 的余量回归与 Boltzmann Soft-Min，沿用 V4 稳定验证的 `BCE + Pairwise + suppress + Energy` 口径，同时令 Scorer 原生支持任意候选数 $G$ 以对接 GRPO。

### 1.3 总体数据流架构

```mermaid
flowchart TD
    subgraph ST1["Stage 1: 冻结双教师多尺度编码器 (未来可蒸馏为单学生)"]
        IMG["8路去畸变原图 [8, 1080, 1920]"] --> DINO["DINOv3 ViT-S/16 @ 576×1024\ndino_fine [8, 36, 64, 384]"]
        IMG --> DP["Depth Pro 2-S @ 1088×1920\ndpt_fine [8, 36, 64, 64] + dp_coarse [8, 18, 32, 384]\ndepth_shell [8, 2, 72, 128] (d_med, d_near)"]
    end

    subgraph ST2["Stage 2: V5-D 隐空间 — 表面锚定双层连续三维特征场 (WorldState)"]
        DP --> UNPROJ["精确整数对齐 FP32 反投影\nP_fine [B, 8, 72, 128, 3] + 双通道深度与双掩码"]
        DINO --> TFINE["36×64 细观测构建 (18,432 token)\nDINO + DPT + dp_coarse + 2×2深跳几何 + 射线 + Δt"]
        DP --> TFINE
        UNPROJ --> TFINE
        TFINE --> POOL["自车度量对数极坐标双高度聚合 (确定性 index_add_)\n20对数环 × 32前密方位 × 2高度层 = M = 1,280 表面锚点\n(簇内精确3D质心 P_world + 同源特征均值 + 中心化方差)"]
        POOL --> ENC["SurfaceWorldEncoder (3层 Pre-LN)\n3D-RoPE Self-Attn(1280×1280)\n+ [预留 Temporal Cross-Attn 槽位] + SwiGLU"]
        ENC --> SWORLD["全局表面流形 S_world [B, 1280, 256]\n(精确 P_world [B, 1280, 3], V_world [B, 1280])"]
        SWORLD -->|"按 anchor_idx 逐像素深度一致 Gather (零跨深度模糊)"| FFINE["细层视觉-几何场 F_fine [B, 8, 96, 36, 64]\n(T_fine_0 + 深度一致全局上下文)"]
        TFINE --> FFINE
    end

    subgraph OPS["隐空间对外查询算子 (Piecewise-Differentiable 3D Field API)"]
        PHIF["Φ_fine(G | WorldState)\nd_near 严格自由空间 + 分离绝对置信度 C_obs 与多相机权重\n+ 可微有效性归一化双线性 + 最优视角 3×3 几何"]
        PHIGP["Φ_global_plan(Q, G | S_world)\n校准波长 3D-RoPE + QK-Norm + 一阶相对质心"]
        PHIGS["Φ_global_score(Q, G | S_world)\n独立参数 · 同结构校准波长 3D-RoPE"]
    end

    FFINE --> PHIF
    UNPROJ --> PHIF
    SWORLD --> PHIGP
    SWORLD --> PHIGS

    subgraph ST3["Stage 3: Planner — 权重共享运动学精修 (Flow-Matching-Ready)"]
        Z0["64 Control Anchors Z^0"] --> BIKE["KinematicBicycle (RK2 FP32)\ntraj_40 / traj_20 / traj_8 [B, 64, T, 3]"]
        BIKE -->|"512 航点 (traj_8) + ego_cond"| P1["全局时空查询 (Φ_global_plan)"]
        BIKE -->|"traj_20 × 7点真实车身外包络 × 双高度"| P2["全覆盖细层足迹查询 (Φ_fine)\n左/右/中/均分路保手性 → 局部时间交叉聚合至 8 步"]
        PHIGP -.-> P1
        PHIF -.-> P2
        P1 --> P3["双轴轨迹 Transformer (AdaLN 轮次调制)\n轨内 Temporal Self-Attn (8步)\n+ 跨候选 Mode Self-Attn (64轨)"]
        P2 --> P3
        P3 -->|"零初始化残差 ΔZ^r, r=1..3"| BIKE
    end

    subgraph ST4["Stage 4: Scorer — 解耦物理评分器 (V4 稳健口径 · GRPO-Ready)"]
        BIKE -->|"完整 detach 全运动学字典 (traj/v/a/κ), 任意组大小 G"| SC1["独立物理读取\nΦ_global_score(G×8) + Φ_fine(G×traj_24×7×2)\n精确切片 traj_20→Road, traj_8→Col/HW"]
        PHIGS -.-> SC1
        PHIF -.-> SC1
        SC1 --> SC2["2层跨候选交互 Transformer [B, G, 256]"]
        SC2 --> SAFE["物理安全三头 (严格隔离 command)\nz_road / z_col / z_hw"]
        SC2 --> IM["模仿头 (唯一 command 入口, 40% dropout)\nz_im"]
        SAFE --> EN["V4 Energy Selection 最终选轨"]
        IM --> EN
    end
```

---

## 2. 全新整数对齐多尺度教师特征与输入契约

针对 NAVSIM 原生去畸变图像 **`1080 × 1920`（精确 `9 : 16`）**，所有特征分辨率均为原生像素的严格整数倍，彻底消除非整数分箱与半像素错位，并补充前景深度分位数以修补中值池化漏检细小障碍物的物理漏洞。

### 2.1 三层精确整数对齐分辨率设计

| 层级 | 网格尺寸 $(H_s, W_s)$ | 像素步长 $s$（原生 px） | 特征来源与提取方式（复用现有冻结双教师） | 物理分辨率（前摄 25 m） |
| --- | --- | ---: | --- | --- |
| **双统计细层深度壳** | `2 × 72 × 128` | `15 × 15` | Depth Pro 2-S 原生 `1080 × 1920` 米制深度按精确无重叠 `15×15`（225 像素）统计两路：<br>① **`d_med`**：有效深度中值（抗孤立噪点，提供平滑表面坐标）；<br>② **`d_near`**：有效深度 **10% 分位**（225 像素中第 22 近有效点；有效点不足时按 `floor(0.1 * count)` 夹紧至 `0`），满足 $d_{\text{near}} \le d_{\text{med}}$，防止电线杆、护栏、锥桶等细前景目标被中值抹除 | 约 `0.24 m / 格` |
| **细层视觉-几何场** | `36 × 64` | `30 × 30` | ① **DINOv3 ViT-S/16** 输入双三次缩放至 **`576 × 1024`**（精确 `9:16`、16 整数倍，零纵横比畸变），直接保留原生 `36×64×384` patch token；<br>② **Depth Pro 2-S** `DPTDecoder` 输出 `(544, 960, 64)` 裁去底部 4 行填充得精确 `1/2` 原图 `(540, 960, 64)`，经**精确 `15×15` 平均池化**得 `36×64×64` 锐利边缘特征 | 约 `0.48 m / 格`（较旧 `16×28` 密度高 **`5.14×`**） |
| **粗层几何隐特征** | `18 × 32` | `60 × 60` | Depth Pro 2-S block-11 `(68, 120, 384)` 经精确面积加权投影至 `18×32×384`，保留深层度量几何表征；在线无模糊 `2×2` 最近邻展开对齐至 `36×64` 参与细观测融合 | 约 `0.97 m / 格` |

### 2.2 精确针孔投影与三坐标系零误差闭合公式

NAVSIM 原生内参 $K$ 遵循 OpenCV 像素索引约定（原生像素 $i \in \{0, \dots, 1919\}$ 中心位于 $u_{\text{nat}} = i$，$c_x \approx 959.5$）。整数步长 $s \in \{15, 30, 60\}$ 下，格 $k \in \{0, \dots, W_s - 1\}$ 聚合原生像素 $\{ks, \dots, (k+1)s - 1\}$，其精确原生中心为：

$$u_{\text{nat}}(k) = k \cdot s + \frac{s - 1}{2}, \qquad v_{\text{nat}}(r) = r \cdot s + \frac{s - 1}{2}$$

1. **反投影（构建 `P_fine`）：** 直接用原生 $K^{-1}[15c + 7.0,\; 15r + 7.0,\; 1]^T$ 乘以 `d_med(r, c)` 并经 $T_{\text{ego} \leftarrow \text{cam}}$ 变换至自车系，不额外保存缩放内参 `K_shell`。
2. **前向投影至连续格索引 $(u_s, v_s)$：** 先用原生 $K$ 得 $(u_{\text{nat}}, v_{\text{nat}})$，再算：
   $$u_s = \frac{u_{\text{nat}} + 0.5}{s} - 0.5, \qquad v_s = \frac{v_{\text{nat}} + 0.5}{s} - 0.5$$
   格 $k$ 中心严格位于 $u_s = k$，邻域中心取 `u0 = floor(u_s + 0.5)`，亚像素偏移 $\delta u = u_s - u_0 \in [-0.5, +0.5]$。
3. **前向投影至 `F.grid_sample(..., align_corners=False)` 归一化坐标：**
   $$u_{\text{norm}} = \frac{2(u_s + 0.5)}{W_s} - 1 \equiv \frac{2(u_{\text{nat}} + 0.5)}{1920} - 1, \qquad v_{\text{norm}} \equiv \frac{2(v_{\text{nat}} + 0.5)}{1080} - 1$$
   该归一化坐标在所有尺度 $s \in \{1, 15, 30, 60\}$ 上完全一致，且视锥边界 $|u_{\text{norm}}| \le 1, |v_{\text{norm}}| \le 1$ 与 `-0.5 <= u_s <= W_s - 0.5` 零误差等价。

### 2.3 输入数据契约与全新缓存存储核算

| 输入字段 | 张量形状 | 落盘 / 运行类型 | 语义与约束（严格对齐 `env/navsim/data.py` 与 `V4Dataset`） |
| --- | --- | --- | --- |
| `dino_fine` | `[B, 8, 36, 64, 384]` | FP16 缓存 / FP32 运行 | 冻结 DINOv3 ViT-S/16 @ `576×1024` 原生高分辨率语义特征 |
| `dp_dpt_fine` | `[B, 8, 36, 64, 64]` | FP16 缓存 / FP32 运行 | 冻结 Depth Pro 2-S `DPTDecoder` 4 层金字塔融合后 `15×15` 池化特征 |
| `dp_coarse` | `[B, 8, 18, 32, 384]` | FP16 缓存 / FP32 运行 | 冻结 Depth Pro 2-S block-11 面积投影几何隐特征 |
| `depth_shell` | `[B, 8, 2, 72, 128]` | FP16 缓存 / FP32 运行 | 通道 0 为 `d_med`（中值），通道 1 为 `d_near`（10% 前景分位）；无效/天空为 `0.0` |
| `ego2cam` | `[B, 8, 4, 4]` | FP32 | 自车后轴系到各相机系刚体变换（逆矩阵在线用 $R^T, -R^T t$ 求解） |
| `K` | `[B, 8, 3, 3]` | FP32 | 原生 `1920×1080` 去畸变针孔内参矩阵 |
| `ego_status` | `[B, 4]` | FP32 | 严格对齐 NAVSIM 真实字段 `[vx, vy, ax, ay]`（无角速度） |
| `command` | `[B, 4]` | FP32 | 4 维导航 one-hot 指令，**严格隔离于隐空间、Planner 与 Scorer 物理头之外，仅输入 Imitation 头** |
| `z0` | `[64, 8, 2]` | FP32 Buffer | 复用 V4 64 条运动学控制锚点（`anchors_v4_64.npz`） |

> **存储核算：** 不保存 FP16 `ego_xyz`，所有三维坐标均由 `depth_shell + ego2cam + K` 在线 FP32 反投影。单帧未压缩缓存为 `13.50 + 2.25 + 3.375 + 0.281 = 19.41 MiB`，103,288 帧全量约 **`1.91 TiB`**（若对 `dino_fine` 与 `dp_coarse` 做逐 token FP8/INT8 量化或 LZ4 压缩可降至 **`~1.05–1.35 TiB`**）。构建全量缓存前先跑 3,200 帧门禁缓存与空间覆盖审计，并核查 `/ada` PolarFS 余量。推理评测与未来学生网络均在线运行，不依赖离线缓存。

---

## 3. 隐空间核心一：`WorldState` 双层三维物理世界构建

`WorldState` 每帧由多视角特征单次构建，完全不依赖轨迹与导航指令，向所有下游模块暴露只读物理场：

```python
WorldState = {
    "S_world":   Tensor[B, 1280, 256],       # 全局表面流形特征（360° 跨相机拓扑）
    "P_world":   Tensor[B, 1280, 3],         # 各锚点精确 FP32 簇内三维表面质心
    "V_world":   BoolTensor[B, 1280],        # 锚点有效性掩码（空区严格置 False）
    "F_fine":    Tensor[B, 8, 96, 36, 64],   # 细层高分辨率视觉-几何融合场（含深度一致全局上下文）
    "V_fine":    Tensor[B, 8, 1, 36, 64],    # 细层有效像素浮点掩码（不裁高度，requires_grad=False）
    "D_shell":   Tensor[B, 8, 2, 72, 128],   # 双统计深度壳 [d_med, d_near]
    "P_fine":    Tensor[B, 8, 72, 128, 3],   # 细层精确 FP32 自车系 3D 表面坐标图（由 d_med 反投影）
    "V_ray":     BoolTensor[B, 8, 72, 128],  # 射线有效掩码（0.5 < d_near <= d_med < 150.0，不裁高度）
    "ego2cam":   Tensor[B, 8, 4, 4],
    "K":         Tensor[B, 8, 3, 3],
}
```

### 3.1 精确 FP32 细层表面反投影与双掩码分离

1. 对 `72 × 128` 网格中心按 §2.2 用原生 $K^{-1}$ 与 `d_med` 在线反投影得到精确 FP32 `P_fine: [B, 8, 72, 128, 3]`。
2. **双掩码严格隔离：**
   - `V_ray`（`[B, 8, 72, 128]`）：要求 `(d_near > 0.5) & (d_med > 0.5) & (d_med < 150.0)`（严格对齐缓存深度边界）。**不按高度裁剪**，保证高厢货车、龙门架与建筑立面在射线可见性中维持真实遮挡。
   - `V_fine`（`[B, 8, 1, 36, 64]`）：由对应 `2×2` 子块 `V_ray.any()` 转为冻结浮点常量（`requires_grad=False`），同样不裁高度，供 $\Phi_{\text{fine}}$ 有效性归一化使用。
   - `V_airspace`（`[B, 8, 36, 64]`）：用于写入驾驶空域表面锚点，要求对应三维坐标满足 $x \in [-40, 150]\text{ m},\; |y| \le 60\text{ m},\; z \in [-2.0, 4.5]\text{ m}$。

### 3.2 `36 × 64` 细观测构建（零中空虚点、零俯仰近距偏向）

对全部 8 摄 `36 × 64`（共 `18,432` 个细格），每格精确对齐 `2 × 2` 个 `72 × 128` 深度子格：

1. **真实表面参考点 `p_36`（避免跨边缘均出悬空点，也避免近距偏向）：**
   - 对每格 4 个子格的有效 `d_med` 升序排列，取**上中位真实子像素** `idx = order[count // 2]`（`count ∈ {1,2,3,4}` 分别取第 `0, 1, 1, 2` 索引，严格是四个真实观测点之一，永不在前景车与背景路之间插值出悬空坐标；且在地平线跨天/路格内不偏向底行近距像素）。
   - 记录参考子像素在 `2×2` 格内的中心偏移 $(\delta r_{\text{ref}}, \delta c_{\text{ref}}) \in \{-0.5, +0.5\}^2$。
2. **`2 × 2` 细层几何与边缘跳变编码（22 维 $\to$ 32 维）：**
   - 4 个子格相对 `p_36` 的精确 FP32 偏移 $\operatorname{signed\_log}(\operatorname{clip}(P_{\text{fine}} - p_{36}, -50, 50) \cdot V_{\text{ray}},\ s_0=0.25)$（12 维）；
   - 4 个子格的前景/背景深度跳变标志 $\operatorname{clip}((d_{\text{med}} - d_{\text{near}}) / \sigma_d,\ 0,\ 4) \cdot V_{\text{ray}}$（4 维，直接感知细杆与物体轮廓）；
   - 4 个子格的 `V_ray` 掩码（4 维）与 $(\delta r_{\text{ref}}, \delta c_{\text{ref}})$（2 维）。
   - 经 `LN(22) -> Linear(22, 32) -> GELU -> Linear(32, 32)` 输出 `f_sub36`（32 维）。
3. **观测特征融合 `FineObsProj`：**
   将 `dp_coarse`（`18×32×384`）无混合 `2×2` 展开至 `36×64×384`（避免双线性跨深度边缘串色），拼接 `[LN(dino_fine: 384); LN(dp_dpt_fine: 64); LN(dp_coarse_up: 384); f_sub36(32); r_ego(3); ln(1+d_safe)(1); Δt(1)]`（共 **869 维**，其中 `d_safe = d_cam.clamp_min(0.5)`，`Δt = 0.0`），经 `Linear(869, 256) -> LN(256) -> GELU -> Linear(256, 256)` 得 **`T_fine_0: [B, 8, 36, 64, 256]`**（`~V_fine` 位置置零）。

### 3.3 自车度量对数极坐标双高度表面锚点（`M = 1,280`）与 `SurfaceWorldEncoder`

为彻底根除图像级联近点采样在相机俯仰变化时的远距塌缩（如 `-1.1°` 下俯时远端路面锚点从 `104 m` 塌缩至 `28.4 m`）以及前景车/背景路坐标错配，直接在**自车三维度量空间**构建 `M = 1,280` 个真实表面锚点：

1. **对数径向 × 前密方位 × 双高度层三维聚类划分（$20 \times 32 \times 2 = 1,280$）：**
   对每个 `36 × 64` 像素的精确三维坐标 $p = (x, y, z)$，计算水平距离 $r = \operatorname{clip}(\sqrt{x^2 + y^2},\ 0.5,\ 150.0)$ 与方位角 $\phi = \operatorname{atan2}(y, x) \in [-\pi, \pi)$：
   - **20 个对数径向环（`0.5 m` $\to$ `150.0 m`）：**
     $$i_r = \min\!\left(19,\ \left\lfloor 20 \cdot \frac{\ln(r / 0.5)}{\ln(150.0 / 0.5)} \right\rfloor\right)$$
     近场（1.5–15 m）环宽仅 `0.4–3 m`，远场（60–150 m）仍保留独立对数环，**在 `-1.1° / 0° / +1.1°` 任意俯仰角下 `104 m` 远端路面均有稳定独立锚点**。
   - **32 个前密方位扇区（360° 全覆盖）：**
     前方 $[-60^\circ, +60^\circ]$ 占 **16 扇区**（每扇区 $7.5^\circ$）；左右侧 $[60^\circ, 120^\circ]$ 与 $[-120^\circ, -60^\circ]$ 各占 **6 扇区**（每扇区 $10^\circ$）；后方占 **4 扇区**（每扇区 $30^\circ$）。跨相机重叠区观测同一物体的像素天然落入同一锚点并自动去重。
   - **2 个垂直高度层（严格分离地面与立体目标）：**
     - 地面层（`h_bin = 0`）：$z \in [-2.0,\ 0.45]\text{ m}$（路面、路沿、标线）；
     - 高空/目标层（`h_bin = 1`）：$z \in (0.45,\ 4.5]\text{ m}$（车辆、行人、护栏、锥桶）。
     近处车辆（如 `15 m, z = 1.1 m`）与后方路面（如 `60 m, z = 0.0 m`）落入完全不同的 `(ring, height)` 槽位，**零跨深度特征污染**。
   - 锚点索引 `anchor_idx = (h_bin * 20 + i_r) * 32 + i_phi ∈ {0, ..., 1279}`。

2. **确定性同源质心聚合（纯向量化 `index_add_`，零 Python 循环，FP32 逐位确定）：**
   仅对满足 `V_airspace` 的有效 `36×64` 像素执行 `index_add_` 归约（单次 $O(N)$，PPU/CUDA 确定性模式下前反向均逐位一致）：
   - `count_m` 与 `V_world_m = (count_m > 0)`（空槽严格标记为无效，绝不生成虚假 $Z=0$ 空气点）；
   - **簇内精确三维表面质心：** $P_{\text{world}, m} = \frac{1}{\max(c_m, 1)}\sum_{i \in C_m} p_i$（因同一簇内点同环、同扇区、同高度层，质心与特征严格同源）；
   - **簇内同源特征均值 + 中心化几何分布编码：** 均值特征 $S_{\text{mean}, m} = \frac{1}{\max(c_m, 1)}\sum_{i \in C_m} T_{\text{fine}, 0, i}$，并采用**无抵消的两遍中心化 `index_add_` 公式**（全程仅用确定性 `index_add_`，不调用非确定性 `scatter_reduce(amin/amax)`）计算簇内真实三维标准差 $\sigma_{m} = \sqrt{\frac{1}{\max(c_m,1)}\sum_{i\in C_m}(p_i - P_{\text{world},m})^2 + 10^{-4}}$，拼合 $[\ln(1+c_m),\; \sigma_{x,m},\; \sigma_{y,m},\; \sigma_{z,m},\; \text{is\_elevated}]$（5 维）经 `Linear(5, 256)` 残差相加得 $S^{(0)} \in \mathbb{R}^{B \times 1280 \times 256}$（无效槽清零）。

3. **3 层 `SurfaceWorldEncoder`（固定形状 `[B, 1280, 256]`，零 `1152×4608` 瓶颈）：**
   每层依次执行（Pre-LN + QK-Norm + 校准波长 3D-RoPE，见 §4.2）：
   - **Global Surface Self-Attention（`1,280 × 1,280`）：** 按 `V_world` 使用有限 sentinel 屏蔽无效槽；相邻地面层（`z = 0.35 m`）与目标层（`z = 0.55 m`）在 3D-RoPE 下相距仅 `0.20 m`，第 1 层即无缝交互，消除 `0.45 m` 高度分界硬边效应。
   - **`[预留插槽] Temporal Memory Cross-Attention`：** 单帧版直通（Identity）；升级多帧时序时在此接入历史 `S_world`（见 §3.5）。
   - **SwiGLU FFN：** `256 -> 688 -> 256`。
   - 每层结束对 `~V_world` 严格清零；全盲帧（所有 `V_world == False`）输出严格为 `0` 且无 `NaN`。

### 3.4 深度一致的细层视觉-几何场 `F_fine`（零跨深度模糊、零天空稀释）

完成 `S_world` 全局跨相机编码后，直接按每个 `36 × 64` 像素已知的三维锚点归属 `anchor_idx` 执行 **$O(1)$ `gather` 回注全局上下文**（替代会产生跨物体边缘串色的 2D `4×` 上采样）：

- 对满足 `V_airspace` 的像素，直接取 `S_ctx_i = Linear_256_64(S_world)[anchor_idx_i]`；
- 对 **`z > 4.5 m` 且 `V_ray == 1` 的高厢货车/桥梁像素**，按其水平 `(i_r, i_phi)` 查取下方 `h_bin = 1`（目标层）锚点的全局上下文（若有效），避免高厢车顶被置零；对天空/无效深度（`~V_fine`）置零。
- 逐像素融合 `[T_fine_0 (256); S_ctx (64)] = 320` 维，经 `LN(320) -> Linear(320, 128) -> GELU -> Linear(128, 96) -> LN(96)` 输出 **`F_fine: [B, 8, 96, 36, 64]`**（纯逐像素 MLP，零 `Conv2d`/`BN2d`，`B=8` 仅占 `54 MiB`）。

### 3.5 原生时序升级协议（V5-D → V5-D-Temporal）

- 每帧仅需缓存压缩后的全局锚点 `(S_world^{(t-k)}, P_world^{(t-k)}, V_world^{(t-k)})`（至多 `1,280` 个，可选按有效与显著性保留前 `512` 个）。
- 在当前帧 $t = 0$，将历史锚点按自车里程计刚体变换至当前自车系：
  $$P_{\text{world}}^{(t-k \to 0)} = T_{\text{ego}_0 \leftarrow \text{ego}_{t-k}} \cdot P_{\text{world}}^{(t-k)}$$
  叠加正弦时间编码 `TimeEmbed(Δt_k)` 后接入 `SurfaceWorldEncoder` 预留的 **Temporal Cross-Attention**。
- 当前帧 1,280 个锚点通过同一套 3D-RoPE 即可在统一自车系内同时比对前后帧目标位置，自然涌现动态车辆速度矢量与短时遮挡记忆，且复杂度仅随历史帧数线性增长 $O(H \cdot M \cdot M_{\text{hist}})$。

---

## 4. 隐空间核心二：统一连续三维场查询算子

### 4.1 遮挡感知高分辨率局部探针 $\Phi_{\text{fine}}(G \mid \text{WorldState})$

**接口契约：** 输入任意三维点集 $G \in \mathbb{R}^{B \times Q \times 3}$（禁止传入 Anchor ID、轨迹序号或 `command`）；输出局部特征 $H_{\text{fine}} \in \mathbb{R}^{B \times Q \times 64}$。该算子为**分段可导（piecewise-differentiable）**：连续视觉特征 `f_vis` 与相对坐标偏移 `P_fine - g` 保持精确空间梯度，离散格切换与最优相机切换 `c*` 构成有限接缝（已在 §8 设立接缝跳变测试）。

1. **安全显式标量投影（防 PPU `batch=1` 异常与负深度 `NaN`）：**
   沿用 [perspective_shell_v5b_head.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/perspective_shell_v5b_head.py#L25-L39) 的显式标量乘加投至全部 8 摄得 $(x_c, y_c, d_c)$。**在任何除法或对数之前先计算安全深度** `d_safe = d_c.clamp_min(0.5)`，按 §2.2 得 `(un, vn)` 与 `72×128` 格坐标 `(u_shell, v_shell)`，`in_fov = (d_c > 0.5) & (|un| <= 1) & (|vn| <= 1)`。

2. **基于 `[d_med, d_near]` 的防细杆漏检可见性定义：**
   在 `torch.no_grad()` 下按 `u0 = floor(u_shell + 0.5).clamp(1, 126)`、`v0 = floor(v_shell + 0.5).clamp(1, 70)` 查取中心格 `d_med, d_near` 与 `v_ray = in_fov & V_ray[v0, u0]`。令 $\Delta d_{\text{med}} = d_{\text{safe}} - d_{\text{med}}$、$\Delta d_{\text{near}} = d_{\text{safe}} - d_{\text{near}}$、$\sigma_d = \operatorname{clip}(0.08 \cdot \max(d_{\text{safe}}^{\text{detach}}, 1.0),\ 0.5,\ 4.0)$：
   - **严格自由空间（必须位于前景 `d_near` 之前，杜绝细杆后方误判）：**
     $$p_{\text{free}, c} = \sigma\!\left(\frac{-\Delta d_{\text{near}} - \sigma_d}{0.5\,\sigma_d}\right) \cdot v_{\text{ray}, c}$$
     *（验证：10 m 细杆 + 30 m 背景时 `d_near=10, d_med=30`，20 m 查询点得 $p_{\text{free}} \approx 10^{-6}$、$p_{\text{occ}} \approx 1.0$。）*
   - **表面命中（命中前景或主表面）：**
     $$p_{\text{surf}, c} = \max\!\left(e^{-\frac{1}{2}(\Delta d_{\text{med}} / \sigma_d)^2},\; e^{-\frac{1}{2}(\Delta d_{\text{near}} / \sigma_d)^2}\right) \cdot v_{\text{ray}, c}$$
   - **遮挡概率（位于前景 `d_near` 之后且未命中主表面）：**
     $$p_{\text{occ}, c} = \sigma\!\left(\frac{\Delta d_{\text{near}} - \sigma_d}{0.5\,\sigma_d}\right) \cdot \left(1 - e^{-\frac{1}{2}(\Delta d_{\text{med}} / \sigma_d)^2}\right) \cdot v_{\text{ray}, c}$$

3. **分离“绝对观测置信度 $C_{\text{obs}}$”与“多相机相对权重 $w_c$”（修复单相机遮挡洗白与边缘切换不足）：**
   - 单相机无遮挡可见度（**不加入遮挡兜底项 `0.02 * p_occ`**）：
     $$v_{\text{vis}, c} = \min\!\left(1.0,\; p_{\text{surf}, c} + 0.25\, p_{\text{free}, c}\right) \cdot v_{\text{ray}, c} \in [0, 1]$$
   - 温和边缘衰减系数（下界 `0.25`，避免边缘可见相机被中心遮挡相机压制，且无 `0/0` 风险）：
     $$b_c = \left(0.25 + 0.75 \cdot \max\!\left(0,\; \min(1 - |u_n|, 1 - |v_n|)\right)\right) \cdot \mathbb{1}_{\text{in\_fov}}$$
   - **绝对观测置信度与置信度封顶权重：**
     $$C_{\text{obs}} = \max_c v_{\text{vis}, c} \in [0, 1], \qquad \tilde{w}_c = b_c \cdot v_{\text{vis}, c}, \qquad w_c = C_{\text{obs}} \cdot \frac{\tilde{w}_c}{\sum_{c'} \tilde{w}_{c'} + 10^{-6}}$$
     - **单相机重度遮挡（$3\sigma$）：** $C_{\text{obs}} = 0.011,\; w_c = 0.011$（不再被洗白成 `1.0`），视觉特征自动衰减至遮挡回退分支；
     - **双相机重叠区（中心相机被遮挡 $3\sigma$、边缘相机 $b=0.25$ 直接命中）：** $C_{\text{obs}} = 1.0$，边缘相机权重 **`95.7%`**（$2.5\sigma$ 达 `85.0%`，$10\sigma$ 达 `100.0%`）；
     - 跨 8 摄可见性共识 $s_{\text{vis}} = [\mathbb{1}_{\exists c:\, v_{\text{ray}, c}},\; \max_c p_{\text{free}, c},\; \max_c p_{\text{surf}, c},\; \max_c p_{\text{occ}, c} \cdot (1 - \max_c p_{\text{free}, c})] \in \mathbb{R}^4$。

4. **无虚假坐标梯度的有效性归一化视觉采样 + 最优相机 `3 × 3` 局部几何：**
   - **细层视觉读取（96 维）：** 在 `DeterministicSampling()`（[v3_sampling.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/v3_sampling.py)）下对 `F_fine` 与冻结常量 `V_fine`（`V_fine.requires_grad = False`）**同时保留 `grid` 梯度**执行双线性 `F.grid_sample`（**严禁对分母 `grid_sample(V_fine, grid)` 套 `torch.no_grad()`**，否则常值特征场在无效边界处会产生虚假非零坐标梯度）：
     $$\tilde{F}_c = \frac{\operatorname{grid\_sample}(F_{\text{fine}, c},\, \text{grid}_c)}{\operatorname{grid\_sample}(V_{\text{fine}, c},\, \text{grid}_c).\operatorname{clamp\_min}(0.25)}, \qquad f_{\text{vis}} = \sum_{c=1}^{8} w_c \, \tilde{F}_c \in \mathbb{R}^{B \times Q \times 96}$$
   - **最优可见单相机 `3 × 3` 局部几何（60 维，全无效分支严格安全清零）：**
     取 `c* = argmax_c(tilde_w_c)` 及有效标志 `has_vis = (tilde_w_c.max(cam) > 1e-6)`。在 `c*` 的 `72 × 128` 深度壳上 Gather `3 × 3` 邻域：
     - 有序自车系 3D 偏移 $\operatorname{signed\_log}(P_{\text{fine}, c^*, k} - g,\ s_0=0.25)$（27 维，保留对 $g$ 的连续梯度）；
     - 相对前景深度的归一化有符号余量 $\operatorname{clip}((d_{\text{safe}, c^*} - d_{\text{near}, c^*, k}) / \sigma_d,\ -4,\ 4)$（9 维）；
     - 邻域深度跳变/细障碍物标志 $\operatorname{clip}((d_{\text{med}, c^*, k} - d_{\text{near}, c^*, k}) / \sigma_d,\ 0,\ 4)$（9 维）；
     - 邻域 `V_ray` 有效掩码（9 维）；
     - 对齐与视角提示 $(\delta u, \delta v, \ln(1 + d_{\text{safe}, c^*}), \mathbf{r}_{\text{ego}, c^*})$（6 维，全部基于已安全夹紧的 `d_safe` 计算，随后立即执行 `torch.where(has_vis, f_geo, 0.0)` 防止无效分支向 MLP 注入任意相机坐标或 `0 * NaN`）。
   - **置信度门控输出（区分盲区与遮挡）：**
     拼接 `[f_vis (96); f_geo_3x3 (60); s_vis (4)] = 160` 维送入 `LocalProbeMLP: LN(160) -> Linear(160, 128) -> GELU -> Linear(128, 64)`，按绝对观测置信度 $C_{\text{obs}}$ 与回退分支融合：
     $$H_{\text{fine}} = C_{\text{obs}} \cdot \operatorname{LocalProbeMLP}(\cdot) + (1 - C_{\text{obs}}) \cdot \operatorname{FallbackMLP}(s_{\text{vis}}) \in \mathbb{R}^{B \times Q \times 64}$$
     其中 `FallbackMLP(s_vis)` 自然区分“车底/视锥外盲区（`seen = 0`）”与“被前车/货车遮挡（`seen = 1, occ_eff ≈ 1`）”。

### 4.2 校准波长全局三维场查询 $\Phi_{\text{global}}(Q_{\text{in}}, G \mid S_{\text{world}}, P_{\text{world}}, V_{\text{world}})$

**接口契约：** 输入查询特征 $Q_{\text{in}} \in \mathbb{R}^{B \times Q \times 256}$ 与三维锚点 $G \in \mathbb{R}^{B \times Q \times 3}$；输出更新后的全局特征 $H_{\text{global}} \in \mathbb{R}^{B \times Q \times 256}$。

1. **物理校准的多尺度各向异性 3D-RoPE（16 对旋转通道 100% 活跃）：**
   单头维度 $d_h = 32$ 切分为 **X 轴 12 维（6 对）、Y 轴 12 维（6 对）、Z 轴 8 维（4 对）**，各 Head 组按显式物理波长区间 $[\lambda_{\min, h, a}, \lambda_{\max, h, a}]$ 等比布频：
   $$\lambda_{h,a,k} = \lambda_{\min, h, a} \cdot \left(\frac{\lambda_{\max, h, a}}{\lambda_{\min, h, a}}\right)^{k / (m_a - 1)}, \qquad \theta_{h,a,k}(p_a) = \frac{2\pi \, p_a}{\lambda_{h,a,k}}, \quad k = 0, \dots, m_a - 1$$

   | Head 分组 | 水平波长 $[\lambda_{\min}, \lambda_{\max}]_{xy}$ | 垂直波长 $[\lambda_{\min}, \lambda_{\max}]_{z}$ | 驾驶空域相位范围与物理职责 |
   | --- | --- | --- | --- |
   | Head 0, 1 | `[2.0 m, 32.0 m]` | `[0.5 m, 4.0 m]` | 近场精细路沿、相邻车身与静态障碍 |
   | Head 2, 3, 4 | `[8.0 m, 128.0 m]` | `[1.0 m, 10.0 m]` | 中距车道走势、路口拓扑与并线间隙 |
   | Head 5, 6, 7 | `[32.0 m, 400.0 m]` | `[2.5 m, 20.0 m]` | 150 m 旋转 135° / 6.5 m 旋转 117°，全视野单调无死通道 |

2. **QK-Norm + 确定性安全注意力（`d_k = d_v = 32`）+ 无截断一阶相对质心：**
   - 旋转前对每头 $Q, K$ 独立执行 `RMSNorm(32)`；显式计算 `logits = (q @ k^T) / sqrt(32)`，对 `~V_world` 填有限 sentinel `finfo.min / 2`，`softmax` 后再次清零无效位，盲驾全零帧绝无 `NaN`。
   - 复用注意力权重 `weights [B, 8, Q, 1280]` 计算未截断、无 TF32 抵消的一阶相对注意力质心：
     $$\Delta \mu_g^h = \left(\sum_{m=1}^{1280} \alpha_{g,m}^h P_{\text{world}, m} - g\right) \cdot \mathbb{1}_{\exists m:\, V_{\text{world}, m}}$$
   - 拼接 `[O_feat (256); signed_log(Δμ_g, s_0=1.0) (24)] = 280` 维，经 `Linear(280, 256)` 接 Pre-LN 残差与 SwiGLU FFN。

---

## 5. 下游规划器接口：权重共享运动学精修器（Flow-Matching-Ready）

沿用 V4 精确 RK2 `KinematicBicycle`（[kinematic_bicycle.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/kinematic_bicycle.py)，输出 `traj_40 / traj_20 / traj_8` 末维均为 3 `(x, y, yaw)`）与 64 条控制锚点 `z0: [64, 8, 2]`。

### 5.1 输入隔离与初始化

- **严格本体状态正则化：** 训练时对 4 维 `ego_status = [vx, vy, ax, ay]` 施加 40% 随机置零与高斯噪声 `[0.2, 0.2, 0.15, 0.15]`，拼接 dropout 标志位构成 5 维 `ego_cond`（`KinematicBicycle` 积分始终使用真实 `vx`）。
- **严格导航指令隔离：** `command` 不进入 Planner 任何分支。
- **锚点初始化：** `init = bike(z0, vx)['traj_8']`，`Q_traj^(0) = AnchorMLP(init[..., :2].flatten(2)) + ProposalsEmb(64)`（`[B, 64, 256]`）。

### 5.2 7 点真实车身外包络足迹定义（对齐官方 Pacifica 四角 DAC）

为解决仅查中轴四圆心在无 GT SDF 时无法直接分辨车身左右边界越界的缺陷，按官方 Pacifica 尺寸（[navsim_losses.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/navsim_losses.py#L8-L12)：前悬 `+4.049 m`、后悬 `-1.127 m`、半宽 `±1.1485 m`、几何中心 `+1.461 m`）在每时刻自车局部系下定义 **7 点真实车身外包络**，按左右侧显式分组：

| 分组 | 局部坐标 $(x_{\text{local}}, y_{\text{local}})$（相对后轴，单位 m） | 物理覆盖职责 |
| --- | --- | --- |
| **左侧包络（3 点）** | `(+4.049, +1.1485)`、`(+1.461, +1.1485)`、`(-1.127, +1.1485)` | 左前角、左中腰、左后角（严格覆盖官方左双角 DAC 与弯道内轮差） |
| **右侧包络（3 点）** | `(+4.049, -1.1485)`、`(+1.461, -1.1485)`、`(-1.127, -1.1485)` | 右前角、右中腰、右后角（严格覆盖官方右双角 DAC 与右侧路沿） |
| **前中轴（1 点）** | `(+2.500, 0.000)` | 捕获车道正中锥桶、水马与前车尾部静态障碍 |

每点在双高度 $z_{\text{low}} = 0.15\text{ m},\; z_{\text{high}} = 0.85\text{ m}$ 调用共享 $\Phi_{\text{fine}}$，融合双高度后叠加可学习槽位嵌入 `FootprintSlotEmb(7)` 得 `H_pt: [B, G, T, 7, 64]`，再按**保手性四路归约**压缩为每步足迹特征：

$$H_{\text{step}} = \operatorname{MLP}_{256 \to 128}\!\left(\left[\max(\text{左 3 点});\; \max(\text{右 3 点});\; \text{前中轴};\; \operatorname{mean}(\text{全 7 点})\right]\right) \in \mathbb{R}^{B \times G \times T \times 128}$$

左右侧极值显式分通道保留，直接向转向曲率残差 $\Delta \kappa$ 提供“左逼近 vs 右逼近”的明确方向信号。

### 5.3 跨轮次权重共享精修循环（$r = 1, 2, 3$，真 Act3D `weight_tying` + `AdaLN`）

三轮精修**共享同一套** $\Phi_{\text{global}}^{\text{plan}}$、足迹聚合器与双轴轨迹 Transformer，由 `c_r = RoundEmb(r)` 经 **AdaLN-Zero** 调制（末层 `ControlHead_r: Linear(256, 2)` 每轮独立并**零初始化**）：

1. **Step 1 — 512 航点（`traj_8`）全 8 头全局读取：**
   对 `traj_8` 构造 13 维动态状态 $(t_w/4,\, x/50,\, y/20,\, \sin\psi,\, \cos\psi,\, v/15,\, a/4,\, \kappa/0.2,\, \text{ego\_cond})$，经 `ActionStateMLP(13, 128, 256)` 加至 $Q_{\text{traj}}^{(r-1)}$，在 $(x, y, z=0.5\text{ m})$ 调用 $\Phi_{\text{global}}^{\text{plan}}$ 得 `H_wp: [B, 64, 8, 256]`。
2. **Step 2 — `traj_20` 零盲区 7 点外包络足迹读取与全可微时间聚合：**
   在 `traj_20`（20 步，0.2 s 间隔，即使 `15 m/s` 高速前后车体仍有 `2.18 m` 纵向重叠）上运行 §5.2 得 `H_step: [B, 64, 20, 128]`；以 8 个航点为 Query、20 步 `H_step`（加步时相对编码）为 KV，施加固定尺度时间高斯偏置 $-(t_{20} - t_w)^2 / (2 \times 0.4^2)$ 执行单层局部交叉注意力得 `H_local_wp: [B, 64, 8, 128]`。
3. **Step 3 — 双轴轨迹交互 Transformer：**
   拼接 `[H_wp(256); H_local_wp(128)]` 投影回 256 维并接 `AdaLN(c_r)`；依次执行 **1 层轨内 Temporal Self-Attention**（`[B*64, 8, 256]`）与 **1 层跨 64 候选 Mode Self-Attention**（轨级池化 `[B, 64, 256]` 交互后门控残差广播回 8 步）。
4. **Step 4 — 控制残差更新：** 输出 `ΔZ^r: [B, 64, 8, 2]`，更新 $Z^r = Z^{r-1} + \Delta Z^r$ 与 $Q_{\text{traj}}^{(r)}$。

### 5.4 Generator 损失与 Flow Matching 无缝升级映射

- **当前损失：** 完整沿用 V4 经验证的 `generation_losses`（[navsim_v4_planner_head.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/navsim_v4_planner_head.py#L205-L229)）：`rec`（WTA + 6 伪标签匈牙利匹配，层权 `0.25/0.5/1.0`）+ `road`（15.0）+ `veh`（25.0）+ `smooth`（0.5，层权 `0.2/0.4/1.0`）。不引入会泄漏预测误差梯度的 `L_gen_local`。
- **未来 Flow Matching 升级映射：** `WorldState`、$\Phi_{\text{fine}}$、$\Phi_{\text{global}}^{\text{plan}}$ 与双轴 Transformer **100% 零改动复用**，仅将 `RoundEmb(r)` 换为 `SinusoidalTimeEmb(τ)`、将残差输出改为流速度场 $v_\theta(Z_\tau, \tau \mid \text{WorldState})$ 即可。

---

## 6. 下游评分器接口：解耦物理评分器（V4 稳健口径 · GRPO-Ready）

### 6.1 严格梯度边界与精确 `traj_24 = traj_20 ∪ traj_8` 时间对齐

1. **全量运动学状态 `detach`（修复 `v / a / κ` 隐性梯度泄漏）：**
   进入 Scorer 前，对 `KinematicBicycle` 末轮输出字典的**全部张量**（`traj_40, traj_20, traj_8, v, a_knots, kappa, kappa_knots`）统一执行 `.detach().float()`，保证 Scorer 损失对 Planner 所有参数的梯度严格为 `None`，同时允许 Scorer 物理监督梯度回传更新 `WorldState` 与 $\Phi_{\text{fine}}$。
2. **精确 24 步并集采样（修复 `traj_8` 并非 `traj_20` 子集的索引错误）：**
   [kinematic_bicycle.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/kinematic_bicycle.py#L56-L61) 中，`traj_20` 取 `traj_40` 的 20 个奇数下标（`0.2, 0.4, ..., 4.0 s`），而 `traj_8` 取 `4::5`（`0.5, 1.0, ..., 4.0 s`），其中四个半秒时刻 `s ∈ {4, 14, 24, 34}` **不在 `traj_20` 内**。因此 Scorer 从 `traj_40.detach()` 提取精确并集 **`traj_24`**（20 个奇数步 + 4 个半秒步，单次批量调用 $\Phi_{\text{fine}}$，整秒不重复查询）：
   - 按 `idx_20` 切片得精确 20 步足迹特征 `H_sc_step20` $\to$ **Road 分支**（与 `road_distance` 监督严格对齐）；
   - 按 `idx_8` 切片得精确 8 步足迹特征 `H_sc_step8` $\to$ **Collision / Headway 分支**（与 `vehicle_distance` 监督严格对齐）。

### 6.2 参数共享矩阵与任意组大小 $G$ 物理打分

| 模块 | 跨阶段 / Planner-Scorer 共享策略 | 依据 |
| --- | --- | --- |
| 冻结双教师 | 冻结共享 | 未来蒸馏为单学生 |
| `WorldState`（`FineObsProj` + `SurfaceWorldEncoder` + `FineVisProj`） | 全模型共享（每帧构建一次） | 统一三维隐空间 |
| 校准波长 3D-RoPE 频率表 | 全模型共享 | 一致的三维空间度量 |
| $\Phi_{\text{fine}}$ 局部探针 | Planner + Scorer 共享 | 纯几何客观局部表面与视觉特征解码 |
| $\Phi_{\text{global}}^{\text{plan}}$ | **仅 Planner 三轮内共享**（`AdaLN`） | 遵循 Act3D 同构 `weight_tying`，对齐 Flow Matching |
| $\Phi_{\text{global}}^{\text{score}}$ | **Scorer 独立参数** | 隔离生成与安全判别注意力 |
| Scorer `Road / Collision / Headway / Imitation` 头 | 各自独立 | 物理安全与导航模仿严格解耦 |

给定任意组大小 $G$ 的 detached 候选集（当前 $G = 64$，未来 GRPO 可为任意采样组大小 $G$）：

1. **独立全局动态读取（$\Phi_{\text{global}}^{\text{score}}$）：** 对 `traj_8.detach()`（`G × 8` 航点 + detached `v, a, κ, ego_status`，**严禁含 `command`**）调用独立 $\Phi_{\text{global}}^{\text{score}}$ 得 `H_sc_glob: [B, G, 8, 256]`。
2. **高分辨率 7 点外包络足迹读取（$\Phi_{\text{fine}}$）：** 在 `traj_24.detach()` 上运行 §5.2，精确切分得 `H_sc_step20: [B, G, 20, 128]` 与 `H_sc_step8: [B, G, 8, 128]`；沿时间步做严格单调无偏聚合（`[max_pool; attentive_pool]`）分别得 `H_sc_local_road: [B, G, 256]` 与 `H_sc_local_col: [B, G, 128]`。
3. **跨候选交互（2 层 Self-Attention，`[B, G, 256]`）：**
   `Q_sc = TrajMLP(poses_8, v, κ) + EgoMLP(ego_status) + MeanPool(H_sc_glob) + H_sc_local_road`，经 2 层候选间 Self-Attention + FFN + `out_ln` 得 `Q_sc_out: [B, G, 256]`。
4. **物理安全三头（严格隔离 `command`）与模仿头（唯一 `command` 入口）：**
   - `z_road = RoadHead([Q_sc_out; H_sc_local_road])`
   - `z_col = ColHead([Q_sc_out; MaxPool(H_sc_glob); H_sc_local_col])`
   - `z_hw = HwHead([Q_sc_out; MaxPool(H_sc_glob); EgoSpeedEmb(ego_status); H_sc_step8[:, :, 0]])`（全局动态跟车为主、仅近程 `t = 0.5 s` 辅以静态足迹，杜绝远期 `t = 3.5 s` 查 `t = 0` 静态深度壳的时空错配）
   - `z_im = ImHead(Q_sc_out + gate(cond).sigmoid() * cond)`（严格保留 40% null-command dropout）。

### 6.3 损失函数、选轨口径与 GRPO 对接

- **Scorer 损失（完整沿用 V4 稳定验证配方）：**
  $$\mathcal{L}_{\text{scorer}} = \operatorname{BCE}(z_{\text{safe}}, y_{\text{geo}}) + 0.5 \cdot \frac{1}{3}\sum_{i=0}^{2}\mathcal{L}_{\text{pair}}(z_{\text{safe}, i}, y_{\text{geo}, i}) + \mathcal{L}_{\text{im}}(\text{ADE-soft KL}) + 0.25 \cdot \mathcal{L}_{\text{suppress}}(z_{\text{im}}, y_{\text{geo}})$$
- **Energy 选轨：** 完整沿用 V4 默认公式（`alpha_road=1.5, alpha_col=1.5, alpha_hw=0.5, w_im=0.1, w_prog=0.0, w_jerk=0.02`）。
- **未来 GRPO 对接：** 同一帧仅构一次 `WorldState`，策略采样 $G$ 条轨迹送入本 Scorer（或闭环奖励器），`Q_sc` 的跨候选交互天然适配组内优势归一化。

---

## 7. FP32 确定性显存、算力与存储核算

基于项目强制要求（**FP32 + `torch.use_deterministic_algorithms(True)` + `DeterministicSampling()`**，必然走 **Math SDPA**），按单卡 `B = 8` 固定形状诚实核算反向保留激活峰值（消除了旧版 `1,152 × 4,608` 交叉注意力后，总显存反而更低）：

| 模块 / 计算项 | 关键张量形状（`B = 8`，固定形状） | 确定性 Math SDPA 反向保留激活估算（FP32） | 说明 |
| --- | --- | ---: | --- |
| `P_fine` + `T_fine_0` + `F_fine` + `index_add_` 锚点聚合 | `[8, 8, 72, 128, 3]` + `[8, 8, 96, 36, 64]` | **`~0.45 GiB`** | 固定形状，零动态分配器碎片 |
| `SurfaceWorldEncoder`（3 层自注意力） | `3 × [8, 8, 1280, 1280]` (`0.39 GiB`/层) | 无 ckpt: **`~2.7 GiB`**<br>开 ckpt: **`~1.1 GiB`** | Math SDPA 反向保留 logits + probs（约 `2.3×`） |
| $\Phi_{\text{global}}^{\text{plan}}$（3 轮）+ $\Phi_{\text{global}}^{\text{score}}$（1 轮） | `4 × [8, 8, 512, 1280]` (`160 MiB`/轮) | **`~1.45 GiB`** | 固定形状，含一阶相对质心 |
| $\Phi_{\text{fine}}$（7 点车身外包络 × 双高度） | Planner `3 × 17,920` + Scorer `1 × 21,504`<br>`[8, Q, 160 → 128 → 64]` | **`~2.1 GiB`** | 跨相机先融合再过 MLP + 单相机 `3×3` Gather |
| 双轴轨迹交互 & Scorer 跨候选交互 | `[512, 8, 256]` + `[8, 64, 256]` | `< 0.15 GiB` | 可忽略 |
| 参数（约 16M～20M）+ AdamW + 梯度 + 损失 + 工作区 | — | **`~1.4 GiB`** | — |
| **单卡训练总峰值显存（FP32 确定性，待实测确认）** | **`B = 8`** | **无 ckpt: `~8.2–9.5 GiB`**<br>**开 ckpt: `~6.5–7.5 GiB`** | **4× PPU (96 GiB) 与 8× RTX 5090 (32 GiB) 均充裕** |

---

## 8. 结构门禁、几何自检与实施阶梯

### Stage 0 · CPU 确定性单测与反事实结构门禁（全部 9 项 PASS 方可上设备）

1. **三坐标系零误差对齐单测：** 验证原生反投影 `P_fine`、`72×128` 格中心 Gather $(u_s, v_s)$ 与 `36×64` `grid_sample(..., align_corners=False)` `(un, vn)` 在四角与格中心误差 `< 1e-6`。
2. **表面锚点俯仰不变性与前景/背景隔离单测：** 在合成平坦道路（`-1.1° / 0° / +1.1°` 俯仰）+ 15 m 前景车场景下，验证三组俯仰角的最远路面锚点均保持 `> 100 m`（无近距塌缩），且 15 m 车与后方路面落入不同高度/径向锚点、零跨深度混叠。
3. **细杆自由空间与双相机遮挡权重单测：** ① 15×15 块中 5 列 10 m 杆 + 10 列 30 m 背景，断言 20 m 处 `p_free < 1e-4`、`p_occ > 0.99`、`C_obs < 1e-4`；② 单相机 `3σ` 遮挡断言 `C_obs < 0.02`（不被归一化为 `1.0`）；③ 双相机重叠区中心相机 `3σ` 遮挡、边缘相机（`b=0.25`）直接命中，断言边缘相机权重 `> 0.90`，且 `|u_n|=1` 边界零 `NaN`。
4. **常值特征场有效性归一化零梯度单测：** 构造边界邻接无效区的常值 `F_fine`，断言可微分母归一化后对查询点坐标 $G$ 的梯度严格为 `0.0`（排除 `no_grad` 分母导致的虚假坐标梯度）。
5. **7 点车身外包络横向分辨与 `traj_24` 对齐单测：** ① 构造路沿距中轴 `1.10 m` 与 `1.50 m` 的镜像场景，验证 `H_step` 左右分路特征显著区分且左右镜像对称；② 验证 Scorer `traj_24` 切片与 `KinematicBicycle` 输出的 `traj_20`、`traj_8` 逐元素完全相等。
6. **全盲帧安全、零 `command` 泄漏与接缝有界单测：** ① 全零深度与掩码下零 `NaN / Inf`（含负 `d_c` 安全夹紧与全无效 `argmax` 保护），且 $\Delta \mu_g^h \equiv 0$；② 切换 4 方向 `command`，断言 `WorldState`、Planner 输出、`z_safe` 最大绝对差严格 `0.0`，`z_im` 变化 `> 0.01`；③ 在相机拼接缝与深度格切换点扰动 $g \pm 10^{-3}\text{ m}$，确认 `f_vis` 连续且整体特征跳变有界有限。
7. **校准波长 3D-RoPE 相对平移不变性与活跃度单测：** 整体平移 $G$ 与 $P_{\text{world}}$，断言 $\Phi_{\text{global}}$ 输出绝对差 `< 1e-5`；验证全部 8 头 16 对旋转通道在 `150 m × 6.5 m` 内均有效旋转。
8. **初始化检查与激活态梯度隔离（严格拆分）：**
   - *冷启动初始化测试：* 断言 `ControlHead_r` 权重与偏置全零，首步 `L_gen` 反传后 `ControlHead_r` 梯度非零（保证第 2 步解锁上游梯度）；
   - *激活态梯度隔离测试：* 微幅确定性激活 `ControlHead_r` 后，① 仅反传 $\mathcal{L}_{\text{scorer}}$，断言 Planner 全参数及 `traj / v / a / κ` 梯度严格为 `None`，`WorldState` 与 $\Phi_{\text{fine}} / \Phi_{\text{global}}^{\text{score}}$ 梯度均 `> 0`；② 反传 $\mathcal{L}_{\text{gen}}$，断言横向坐标梯度可穿透 $\Phi_{\text{fine}}$ 传回 $Z$，且跨 64 候选交互对非当前模态梯度非零。
9. **FP32 逐位确定性单测：** 同种子连续两次前向 + 反向（含 `index_add_` 与 `DeterministicSampling()`），断言损失与全参数梯度 `max_abs_diff == 0`。

### Stage 1 · 3,200 帧门禁缓存、真实空间覆盖审计与 100 步设备门禁

1. 先按新整数对齐格式构建 3,200 帧门禁缓存（核验在线/离线教师逐位一致及 PolarFS 容量与吞吐）。
2. **真实数据表面锚点空间覆盖审计（10 分钟 CPU 只读检查）：** 在 3,200 帧真实缓存上统计 1,280 个锚点的有效率、各对数环（近/中/远 50–150 m）路面与目标层覆盖率及不同日志俯仰角下的一致性，确认无隐性透视盲区后再建全量缓存。
3. 在 4× PPU（物理 4–7）或 8× RTX 5090 执行 100 步真实 DDP 门禁：核查全步有限性、总损失收敛、全部子模块梯度非零、全黑/全零深度盲驾选轨显著偏移，以及实测峰值显存与单步耗时。

### Stage 2 · 训练上限与评测设计

通过门禁后构建全量 103,288 帧多尺度缓存，训练上限为 12 轮（31,920 步，EMA，按完整 18,179 帧 `navtrain-val` 默认选轨 PDMS 选最佳轮），仅对验证最佳轮执行一次 `navtest`（v1.1 PDMS + v2 单阶段 EPDMS）与 `navhard` 双阶段评测。可另行执行**零重训交叉评分诊断**（固定 V5-C 与 V5-D 已落盘的 `navtest` 64 候选，交叉运行 `V5-C Scorer` 与 `V5-D Scorer` 的 `C→D` / `D→C` 推理），直接剥离“隐空间+评分器判别力”与“规划器候选质量”的各自贡献。

## 9. 实现与运行证据

本轮问题是表面锚点和七点双高度探针能否在真实多摄数据上覆盖远近场、向共享编码器传递物理监督，并支撑 V4 默认选轨。对照 V5-C 时，输入尺度、隐空间、规划器和评分读取均有变化，不能把后续指标差异单独归因于锚点。

- [配置](../../configs/e2e/navsim_v5d_surf_field.json)沿用 V5-C 的从零训练、seed 0、4×8、AdamW 单组学习率 1e−4、前 1,000 步预热和余弦衰减、EMA 0.999。正式训练每轮 2,660 步，最后一批按当轮随机顺序补齐 11 帧。训练与验证使用 FP32、关闭 TF32、确定性算法和 Math SDPA。冻结教师沿用 DINO FP32 与 Depth Pro 2-S 原生 BF16 编解码、FP32 深度头，四组特征落盘 FP16。
- [缓存提取](../../env/e2e/build_v5d_cache.py)对有效深度做中值统计，偶数时取中间两点平均。近端分位按本文“第 22 近”采用从 1 开始的秩 `max(1, floor(count/10))`。4 个子格的上中位取实际观测点。[三维场](../../mmdet3d/models/fbbev/planner_head/surface_field_v5d.py)和[规划评分头](../../mmdet3d/models/fbbev/planner_head/surf_field_v5d_head.py)一次构建场，四次读取局部足迹，Scorer 对整份运动学状态断梯度。24 步并集从连续航向的 `traj_40` 取样，与 `traj_8` 比较时按同一规则归一化航向。
- [Stage 0](../../env/e2e/test_v5d.py) 在 PPU 主机仅用 CPU 通过 9/9 项。合成 −1.1°、0°、+1.1° 最远地面质心均为 104.5 m。3σ 单摄遮挡置信度 0.01119，边缘相机命中时权重 0.95714。全局读取平移误差 5.36e−7，切换导航命令时安全头和候选不变，模仿 logit 最大变化 0.0377。260 个参数张量重复反传梯度最大差为 0。
- 服务器基线 `61d4298b`，独立同步的工作区代码以 `work_dirs/e2e/navsim_v5d_surf_field/units.json`、各阶段 `release.json` 的 SHA256 为准。训练控制与验证入口分别见 [v5d_train.py](../../env/e2e/v5d_train.py) 和 [v5c_val.py](../../env/e2e/v5c_val.py)。验证固定使用完整 navtrain-val，逐轮按默认选轨的官方 PDMS 保存最优 EMA。

### 9.1 Stage 1 实测

物理 PPU 4–7 通过节点与 UUID 检查。[3,200 帧门禁缓存](../../work_dirs/e2e/navsim_v5d_surf_field/cache/gate_train.json)用时 437.6 s（含启动与回放），共 65,123,961,600 字节。16 个提取进程各抽首批 4 帧重新在线提取，64 帧所有字段与落盘结果逐位一致。缓存与训练进程各自退出码为 0。

[空间覆盖](../../work_dirs/e2e/navsim_v5d_surf_field/coverage.json)跨 730 个日志，1,280 槽平均占用率 28.77%。50–150 m 范围内地面层和目标层至少有一个观测的帧分别占 95.44% 和 99.78%。按前摄安装俯仰角（−2.374° 至 −0.331°）分四组，两层覆盖帧占比分别为 94.58%–96.22%、99.54%–100%。最远地面观测距离 P10 / 中位 / P90 为 58.31 / 86.04 / 139.68 m。真实场景存在遮挡与地形差异，不能从分组统计推断每帧均有百米路面锚点。

[四卡 DDP](../../work_dirs/e2e/navsim_v5d_surf_field/gate/summary.json)使用 3,200 个不重复的训练帧，100 步均有限。137 个含参数的子模块在门禁内均有非零梯度。下表给出[逐步记录](../../work_dirs/e2e/navsim_v5d_surf_field/gate/iterations.jsonl)的首末均值。总损失下降主要来自重建与评分，道路与车辆项轻微上升，门禁只检验训练健康。

| 区间 | 加权总损失 | rec | road | veh | smooth | scorer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 第 1–20 步 | 37.7011 | 17.3517 | 0.3846 | 0.2478 | 3.4780 | 6.6464 |
| 第 81–100 步 | 36.8115 | 16.4728 | 0.3890 | 0.2577 | 3.4777 | 6.3213 |

末批 32 帧逐帧保留原车状态、命令和标定，八摄全黑 RGB 经双教师重新编码，10 帧改选，最大位移 3.739 m。只将双通道深度壳置零，9 帧改选，最大位移 3.738 m。第 11–100 步均值 / 中位耗时 0.804 / 0.791 s。实际可训练参数 8,752,952，单卡峰值分配 / 预留 12.036 / 12.531 GiB，资源规划以此实测为准，替代第 7 节估算。

### 9.2 完整验证与提前结束

全量流水线于 2026-12-17 16:04:31 北京时间启动。12 月 18 日 16:07 用户明确选择结束训练，第 29,151 步对应 Ep11 的 2,551/2,660。Ep11 没有完整验证，排除在选轮范围外。每轮按同一 18,179 帧 navtrain-val、默认选轨、EMA 和官方 v1.1 PDMS 比较。[原始曲线](../../work_dirs/e2e/navsim_v5d_surf_field/train/curve.json)中的分数如下。

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PDMS | 0.837081 | 0.869418 | 0.874062 | 0.878716 | 0.880585 | 0.880712 | 0.881423 | 0.880824 | **0.881959** | 0.880448 |

Ep5–10 的最大差为 0.151 个百分点，Ep10 比 Ep9 下降 0.151 个百分点。验证表现趋平，单轮回落不足以判定持续过拟合。只依据完整验证锁定 Ep9 的第 23,940 步 EMA，未使用 navtest 或 navhard 选轮。

[显式早停验收](../../env/e2e/v5d/finish.py)核对主动终止的启动器和信号、连续训练步、10 轮分片与评分摘要，以及 Ep9 最佳权重和 Ep10 末轮权重。原链路退出码保持为 1。训练版本的依赖文件在隔离目录按 SHA256 复核。正式[评测锁](../../eval_results/e2e/navsim_v5d_surf_field/best.json)绑定完成记录、权重、训练版本和推理源码。

### 9.3 Ep9 回放验收与诊断入口

[并行入口](../../env/e2e/v5d/replay.sh)固定检查点、64 候选和默认选轨。val 沿用各轮保存格式，选中轨迹为 FP32，其他候选为 FP16。Ep9 的 18,179 帧已通过回放索引深度校验（PDMS `0.881959`，702 帧为零），并已完成全部 1,163,456 条候选的官方 v1.1 评分（[official.json](../../eval_results/e2e/navsim_v5d_surf_field/epoch_9/official.json)：`oracle_pdms = 0.974858`，选轨断层 `9.290 pp`，选中轨迹最大误差 `2.98×10⁻⁸`）。

navtest 12,146 帧、navhard 5,912 帧均已完成全量评分，见[最佳轮正式评测](results.md#4-最佳轮正式评测)。本次不包含独立的 V5-C 交叉评分诊断。

完整的训练动态对照、全候选 AUROC/校准分析、动静态碰撞拆解与暴露问题归因见独立报告 **[V5-D 实验结果与定量诊断](results.md)**。

## 10. V5-D-Temporal 四帧视觉实验

检验同一场景三帧历史的全局运动线索和局部道路证据对 64 候选生成、排序和安全表现的影响。单帧参照为本报告第 9 节的 Ep9 EMA。新增[配置](../../configs/e2e/navsim_v5d_temporal.json)、[时序模块](../../mmdet3d/models/fbbev/planner_head/temporal_v5d.py)与[独立入口](../../env/e2e/v5dt/run.sh)。设计基线与本地 HEAD 均为 `5a8e0c83983639af9be3e6d37f459ff6c9c078f4`。开始前已有 `env/e2e/v5d/{accept.py,stage2.sh}`、`env/e2e/navcart/attribution.py` 及文档等工作区变更，单帧训练头与缓存程序无差异。本次在原工作树新增文件，服务器 Git 基线为 `61d4298b`，执行版本以各阶段 release.json 为准。

- 每个监督样本按原始 log 和 token 定位官方四帧，核对 SQLite 位姿、八摄路径、内外参与畸变。只保留当前车况、命令和监督。实际时间间隔取日志微秒时间戳。复用单帧当前行在同一批次中的原始未融合结果，历史编码每批最多 8 帧且无梯度。无跨批状态。
- 当前 1,280 个槽按 160 分块，一次查询全部 3,840 个历史槽。历史质心按后轴 SE(2) 正变换，射线使用桶内距离质心最近的实测支撑点。时间姿态、可见性和离散程度进入独立可训练投影。无效键全屏蔽，输出投影从零开始，只更新当前 S_world。
- 额外道路支路在原 Scorer 返回后处理。每条候选取 20 个时刻、7 点、0.15 m，用逆变换读取最近两帧。连续遮挡要求双线性非零权重邻格都支持，当前 free / surf 会压低历史。探针证据断梯度，149 维输入经门控和池化产生单一道路残差。原 Energy、损失、规划器与其他 logit 不变。训练时两路共享样本级 0.25 历史 dropout。
- 用户指定 5090 使用 8×4，seed 0，单组 AdamW，lr 1e−4，1,000 步预热与余弦，EMA 0.999，FP32、禁 TF32、确定性采样。每轮 2,660 步，最多 12 轮。按完整 18,179 帧默认 EMA val PDMS 选优。相邻两次严格下降即停，持平或回升清零。数据、设备、数值、梯度、盲测、峰值或趋势门禁失败则不进入正式训练。

### 10.1 输入覆盖与几何诊断

RTX 5090 工作区 `work_dirs/e2e/navsim_v5d_temporal/` 的 `windows.json`、`diagnostic.json` 和 `geometry.json` 保存覆盖、诊断样本和 120 组分位数。原缓存的索引、教师权重、提取源码、教师源码和字段定义均按哈希或原值核对。只读复用的旧特征来自 PPU Torch 2.9.0+ali / OpenCV 4.10，新提取用 CUDA Torch 2.11.0+cu128 / OpenCV 4.11。两套运行时的浮点输出未假定逐位相同。

| 分区 | log | 窗口 | 唯一历史帧 | 旧库可复用 | 待补唯一帧 | 预计新增字节 |
|---|---:|---:|---:|---:|---:|---:|
| train | 978 | 85,109 | 113,560 | 72,637 | 40,923 | 832,833,712,674 |
| val | 214 | 18,179 | 23,966 | 15,682 | 8,284 | 168,589,655,592 |

500 个训练日志各取一个窗口，seed 0。原始姿态保留 z、俯仰与侧倾。用当前后轴系半径 1–59 m、步长 2 m、方位步长 5°、高度 0 / 0.15 / 0.85 m 的相同探针，分别投到三帧历史八摄。两种姿态投影都有效时，按有效探针数加权，水平 / 垂直绝对差均值 0.311 / 9.073 px，47.28% 跨越 15 px 深度格。这里衡量姿态简化差异，不代表真实像素对应误差。

| 理想平路高度 | 32.01 → 31.99 m 的射线实际落地深度 | 最近格 occ 跳变 | 逆深度对照 occ 跳变 | 31.99 m 的 need |
|---|---|---:|---:|---:|
| 地面 0 m | 32.01 → 31.99 m | 0.72565 | <1e−9 | 0.04082 |
| 车身 0.15 m | 35.57 → 35.54 m | 0.000735 | 0.000216 | 0.00350 |
| 车身 0.85 m | 73.87 → 73.82 m | <1e−8 | 回退 | 0 |

仅离线检查 4×4 逆深度平面与 5% 残差、近端界限。10 m 细杆遮挡 30 m 背景的 101 个边界采样误放行 0。真实有效深度样本的回退率 55.85%，纵向扰动 0.3 px 时平均单摄 occ 跳变由 0.001120 到 0.001144，不能推断道路合规性改善。20 m 单摄合成查询中，30 m 自由空间和 10 m 前景遮挡分别给出 need 1.39e−11 与 0.99997。当前被挡时若 0.5 s 前恰有表面命中，即使旧车已经离开，仍可能得到 0.534 的历史权重。

CPU 测试 16/16 通过，包含原单帧 9 项。独立 scorer_loss 更新后，时间姿态、射线与局部投影的梯度范数分别为 3.41e−4、3.00e−4、1.04e−4。真实 navhard 原始和合成分支各一条 AgentInput 取出 4 帧，未执行正式评分。训练完成后才可锁定最佳 EMA。四种开关结果属于同权重推理消融，单帧 Ep9 为独立训练对照。

### 10.2 缓存与执行证据

诊断和门禁各补 489、2,767 个新历史帧，各抽 64 帧重提取后按字段逐字节一致。门禁另存 32 个窗口的 128 帧全黑输入特征。3,200 个当前帧中，远处地面和高层有有效槽的比例为 95.44% 和 99.78%。原始证据见 `cache/{diagnostic,gate}.json` 与 `coverage.json`。余下 45,951 帧预计 935,159,737,338 字节，由正式入口在门禁通过后提取。

额外 CPU 回归见 `extra8.log`。共用参数初值一致，合成输入检查交叉评分、单帧 64 候选评分接口和恢复后的模型、优化器更新。按真实验证集标识模拟八卡合并，构造 PDMS 序列 0.70、0.69、0.69、0.68、0.67，第 3 轮清零、第 5 轮早停，最佳轮保留第 1 轮。这些数值只用于检验控制逻辑。

先前 RTX 5090 四卡 × 8 的两步真实数据检查完成，百步门禁于第 36 步中断，已移到 `partial_4x8/`。改用八卡 × 4 后按用户要求暂缓启动，记录存于 `paused_before_8gpu/`。八卡两步检查、独立百步门禁、全量训练、验证及正式评测均未执行。尚无时序效果或八卡吞吐结论。
