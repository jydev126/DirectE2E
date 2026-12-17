# DirectE2E V5-D (`v5d_surf_field`) 表面锚定双层连续三维特征场架构设计规格书

> **命名说明：** `v5d_surf_field` = **Surface-Anchored Dual-Tier 3D Feature Field**（表面锚定双层连续三维特征场）。与 V5-A（`v5a_ego3d`，单尺度 3D-RoPE）、V5-B（`v5b_shell`，深度壳局部采样）、V5-C（`v5c_latent`，固定 456 槽 $Z=0$ 欧拉网格）区分，V5-D 将研究焦点收敛到端到端框架的**中间隐空间**本身。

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
   │                               双层连续三维特征场：全局表面锚点流形 + 细层高分辨率视角场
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

结合前序 V5-A/B/C、V4-B 实证结果以及 Act3D（arXiv:2306.17817，`zhouxian/act3d-chained-diffuser`）的核心机理，V5-D 严格遵守以下五条原则：

1. **真双分辨率视觉-几何金字塔（True Act3D Multi-Scale Pyramid）：** 彻底抛弃旧版 543 GiB 单尺度低清缓存（`16×28` 粗语义 + `64×112` 中值深度），释放冻结双教师原有的高分辨率表征——保留 DINOv3 原生 `36×64` 语义（密度较 `16×28` 提升 $5.14\times$）、Depth Pro 2 `DPTDecoder` 融合 4 层金字塔后的 `36×64` 锐利边缘特征，以及精确 `15×15` 像素对齐的 `72×128` 深度壳，使细层场真正具备分辨路沿、标线、水马与路中静止车辆的物理能力。
2. **表面锚定、零固定网格、零无坐标黑盒（Surface-Anchored World State）：** 删除 V5-C 的 456 固定 $Z=0$ 网格槽，也不在数千个原始 token 上做无法向多帧扩展的 $O(N^2)$ 自注意力；而是从真实三维观测表面构建固定容量的 $M = 1,152$（`8 × 9 × 16`）表面锚点，每个锚点均绑定精确 FP32 自车系坐标 $(x, y, z)$ 与时间戳 $\Delta t$，以 $O(M \cdot N_{\text{obs}} + M^2)$ 完成跨相机 360° 拓扑编码，兼顾固定张量形状（零显存碎片、零 DDP 负载倾斜）与多帧线性可扩展性。
3. **纯场景解耦与原生时序可扩展（Scene-Only & Temporal-Ready）：** 隐空间 `WorldState` 每帧只构造一次，严禁混入任何候选轨迹、Anchor ID 或导航指令；所有全局表面锚点天然位于统一度量三维坐标系，未来叠加 $H$ 帧历史时仅需将历史帧 `S_world` 按自车运动刚体变换 $T_{\text{ego}_0 \leftarrow \text{ego}_{t-k}}$ 并打上 $\Delta t$ 标记即可直接接入预留的时序交叉注意力槽位，无需重构隐空间。
4. **遵循 Act3D 前提的算子解耦与权重共享（Clean Field Operators & Valid Weight Tying）：** 隐空间向上暴露两个可微连续三维场算子——高分辨率遮挡感知局部探针 $\Phi_{\text{fine}}$ 与校准波长全局表面查询 $\Phi_{\text{global}}$。仅在 **Planner 内部三轮同构精修** 之间共享 $\Phi_{\text{global}}^{\text{plan}}$ 权重（配 `AdaLN` 轮次/时间调制，复现 Act3D 的跨阶段权重绑定收益并直接同构于 Flow Matching）；**Planner 与 Scorer 之间** 共享底层 `WorldState` 与 $\Phi_{\text{fine}}$，但全局读头 $\Phi_{\text{global}}^{\text{plan}}$ 与 $\Phi_{\text{global}}^{\text{score}}$ 相互独立，杜绝生成与判别任务的注意力冲突。
5. **稳健底座，规避已证伪风险（Proven Planner & Scorer Backbone）：** 暂不采用 V4-B 已验证存在高估及 `navhard` 动态避碰退化风险的“逐时刻道路余量回归 + Boltzmann Soft-Min + 可学习 cliff 标定”路径，亦不引入无监督不确定度 `u_local` 或在未 `detach` 坐标上施加会诱导坐标偏移的局部辅助回归损失；完整保留 64 候选跨模态 Self-Attention、`ego_status`/`nav_cmd` 40% dropout、`suppress` 损失以及 V4 稳定验证的 `BCE + Pairwise + Energy` 选轨体系。

### 1.3 总体数据流架构

```mermaid
flowchart TD
    subgraph ST1["Stage 1: 冻结双教师多尺度编码器 (未来可蒸馏为单学生)"]
        IMG["8路去畸变原图 [8, 1080, 1920]"] --> DINO["DINOv3 ViT-S/16 @ 576×1024\ndino_fine [8, 36, 64, 384]"]
        IMG --> DP["Depth Pro 2-S @ 1088×1920\ndpt_fine [8, 36, 64, 64]\ndp_coarse [8, 18, 32, 384]\ndepth_shell [8, 72, 128]"]
    end

    subgraph ST2["Stage 2: V5-D 隐空间 — 表面锚定双层连续三维特征场 (WorldState)"]
        DP --> UNPROJ["精确整数对齐 FP32 反投影\nP_fine [B, 8, 72, 128, 3] + 双掩码"]
        DINO --> OBS["18×32 粗观测构建 (4,608 token)\n语义 + 几何 + 保手性4×4偏移 + 射线 + Δt"]
        DP --> OBS
        UNPROJ --> OBS
        OBS --> SEED["9×16×8 = 1,152 真实表面锚点种子\n(P_world, V_world, Δt=0)"]
        SEED --> ENC["SurfaceWorldEncoder (2层 Pre-LN)\n3D-RoPE Cross(1152←4608)\n+ [预留 Temporal Cross 槽位]\n+ 3D-RoPE Self(1152×1152) + SwiGLU"]
        OBS --> ENC
        ENC --> SWORLD["全局表面流形 S_world [B, 1152, 256]\n(携带精确 P_world [B, 1152, 3])"]
        SWORLD -->|有效性归一化 4× 上采样| FFINE["细层视觉-几何场 F_fine [B, 8, 96, 36, 64]\n(36×64 DINO + DPT + 2×2深度 + 全局上下文)"]
        DINO --> FFINE
        DP --> FFINE
        UNPROJ --> FFINE
    end

    subgraph OPS["隐空间对外连续场算子 (Continuous 3D Query API)"]
        PHIF["Φ_fine(G | F_fine, D_shell, P_fine)\n遮挡感知多相机融合 + 有效性归一化双线性\n+ 最优相机 3×3 保手性局部几何"]
        PHIGP["Φ_global_plan(Q, G | S_world)\n校准波长 3D-RoPE + QK-Norm + 一阶相对质心"]
        PHIGS["Φ_global_score(Q, G | S_world)\n独立参数 · 同结构校准波长 3D-RoPE"]
    end

    FFINE --> PHIF
    UNPROJ --> PHIF
    SWORLD --> PHIGP
    SWORLD --> PHIGS

    subgraph ST3["Stage 3: Planner — 权重共享运动学精修 (Flow-Matching-Ready)"]
        Z0["64 Control Anchors Z^0"] --> BIKE["KinematicBicycle (RK2 FP32)\ntraj_8 / traj_20 [B, 64, T, 3]"]
        BIKE -->|512 航点 + ego_cond| P1["全局时空查询 (Φ_global_plan)"]
        BIKE -->|5,120 车身圆 × 双高度| P2["全覆盖细层足迹查询 (Φ_fine)\n逐时刻 Max+Mean → 局部时间交叉聚合至 8 步"]
        PHIGP -.-> P1
        PHIF -.-> P2
        P1 --> P3["双轴轨迹 Transformer (AdaLN 轮次调制)\n轨内 Temporal Self-Attn (8步)\n+ 跨候选 Mode Self-Attn (64轨)"]
        P2 --> P3
        P3 -->|零初始化残差 ΔZ^r, r=1..3| BIKE
    end

    subgraph ST4["Stage 4: Scorer — 解耦物理评分器 (V4 稳健口径 · GRPO-Ready)"]
        BIKE -->|"Z^3 最终候选 poses.detach()，任意组大小 G"| SC1["独立物理特征读取\nΦ_global_score(G×8) + Φ_fine(G×20×4)"]
        PHIGS -.-> SC1
        PHIF -.-> SC1
        SC1 --> SC2["2层跨候选交互 Transformer [B, G, 256]"]
        SC2 --> SAFE["物理安全三头 (严格隔离 nav_cmd)\nz_road / z_col / z_hw"]
        SC2 --> IM["模仿头 (唯一 nav_cmd 入口, 40% dropout)\nz_im"]
        SAFE --> EN["V4 Energy Selection 最终选轨"]
        IM --> EN
    end
```

---

## 2. 全新整数对齐多尺度教师特征与输入契约

抛弃旧版 543 GiB 缓存后，针对 NAVSIM 原生去畸变图像分辨率 **`1080 × 1920`（严格 `9 : 16` 纵横比）**，设计一套**三层严格整数倍对齐**的视觉-几何特征金字塔，彻底根除旧缓存中 `1080/64 = 16.875`、`1920/112 = 17.143` 非整数分箱与半像素错位问题。

### 2.1 三层精确整数对齐分辨率设计

| 层级 | 网格尺寸 $(H_s, W_s)$ | 像素步长 $s$（原生 px） | 特征来源与提取方式（均复用现有冻结双教师） | 物理分辨率（前摄 25 m 处） |
| --- | --- | ---: | --- | --- |
| **细层深度壳** | `72 × 128` | `15 × 15` | Depth Pro 2-S 原生 `1080 × 1920` 逆深度转米制深度后，做**精确无重叠 `15×15` 中值池化** | 约 `0.24 m / 格` |
| **细层视觉-几何场** | `36 × 64` | `30 × 30` | ① **DINOv3 ViT-S/16** 输入双三次缩放至 **`576 × 1024`**（精确 `9:16`、16 整数倍，零纵横比畸变），直接保留原生 `36×64×384` patch token（不再 `2×2` 池化丢分辨率）；<br>② **Depth Pro 2-S** `DPTDecoder` 输出 `(544, 960, 64)` 裁去底部 4 行填充得精确 `1/2` 原图 `(540, 960, 64)`，经**精确 `15×15` 平均池化**得 `36×64×64` 边界增强特征 | 约 `0.48 m / 格`（较旧 `16×28` 空间密度高 **`5.14×`**） |
| **粗层全局观测** | `18 × 32` | `60 × 60` | ① `dino_coarse`：`dino_fine` 在线 `2×2` 平均池化（不重复存盘）；<br>② `dp_coarse`：Depth Pro 2-S block-11 `(68, 120, 384)` 经精确面积加权投影至 `18×32×384`；<br>③ `dpt_coarse`：`dp_dpt_fine` 在线 `2×2` 平均池化 | 约 `0.97 m / 格` |
| **全局表面锚点** | `9 × 16` | `120 × 120` | 每 `2×2` 个粗层格在线聚合成 1 个真实三维表面锚点，8 摄固定共 **`M = 1,152`** 个锚点 | 自适应透视覆盖 360° × 150 m |

### 2.2 精确针孔投影与三坐标系零误差闭合公式

NAVSIM 标定矩阵 $K$ 遵循 OpenCV 像素索引约定：原生像素 $i \in \{0, \dots, 1919\}$ 中心位于 $u_{\text{nat}} = i$（主点 $c_x \approx 959.5$）。在步长为整数 $s \in \{15, 30, 60\}$ 的下采样网格上，格索引 $k \in \{0, \dots, W_s - 1\}$ 精确聚合原生像素 $\{ks, ks+1, \dots, (k+1)s - 1\}$，其严格原生像素中心为：

$$u_{\text{nat}}(k) = k \cdot s + \frac{s - 1}{2}, \qquad v_{\text{nat}}(r) = r \cdot s + \frac{s - 1}{2}$$

由此可证**反投影、整数 Gather 与 PyTorch `F.grid_sample(..., align_corners=False)` 三套坐标严格等价，零半像素偏移**：

1. **细层反投影（离线/在线构建 `P_fine`）：** 直接用原生 $K^{-1}$ 乘以 $[u_{\text{nat}}(c),\, v_{\text{nat}}(r),\, 1]^T$（其中 $u_{\text{nat}}(c) = 15c + 7.0,\; v_{\text{nat}}(r) = 15r + 7.0$），再乘深度 $D_{\text{shell}}(r, c)$ 并经 $T_{\text{ego} \leftarrow \text{cam}}$ 变换至自车系。**不再额外构造或保存缩放矩阵 `K_shell`**。
2. **前向投影至连续格索引 $(u_s, v_s)$：** 对相机系点 $(x_c, y_c, d_c)$ 先用原生 $K$ 投影得 $(u_{\text{nat}}, v_{\text{nat}})$，再变换为步长 $s$ 的连续格坐标（格 $k$ 中心严格在 $u_s = k$，覆盖 $[k - 0.5, k + 0.5)$）：
   $$u_s = \frac{u_{\text{nat}} + 0.5}{s} - 0.5, \qquad v_s = \frac{v_{\text{nat}} + 0.5}{s} - 0.5$$
   - 整数邻域中心取 `u0 = floor(u_s + 0.5)`（即 `round(u_s)`），亚像素偏移 $\delta u = u_s - u_0 \in [-0.5, +0.5]$。
3. **前向投影至 `F.grid_sample(..., align_corners=False)` 归一化坐标：**
   $$u_{\text{norm}} = \frac{2(u_s + 0.5)}{W_s} - 1 \equiv \frac{2(u_{\text{nat}} + 0.5)}{1920} - 1, \qquad v_{\text{norm}} \equiv \frac{2(v_{\text{nat}} + 0.5)}{1080} - 1$$
   该归一化坐标**在所有尺度 $s \in \{1, 15, 30, 60\}$ 上完全一致**，且视锥边界 $|u_{\text{norm}}| \le 1, |v_{\text{norm}}| \le 1$ 与 `-0.5 <= u_s <= W_s - 0.5` 精确等价。

### 2.3 输入数据契约与全新缓存存储核算

| 输入字段 | 张量形状 | 落盘 / 运行类型 | 语义与约束（严格对齐本地 `env/navsim/data.py` 与 `V4Dataset`） |
| --- | --- | --- | --- |
| `dino_fine` | `[B, 8, 36, 64, 384]` | FP16 缓存 / FP32 运行 | 冻结 DINOv3 ViT-S/16 @ `576×1024` 原生高分辨率语义特征 |
| `dp_dpt_fine` | `[B, 8, 36, 64, 64]` | FP16 缓存 / FP32 运行 | 冻结 Depth Pro 2-S `DPTDecoder` 融合 4 层金字塔后 `15×15` 池化特征 |
| `dp_coarse` | `[B, 8, 18, 32, 384]` | FP16 缓存 / FP32 运行 | 冻结 Depth Pro 2-S block-11 面积投影粗几何隐特征 |
| `depth_shell` | `[B, 8, 72, 128]` | FP16 缓存 / FP32 运行 | 精确 `15×15` 中值米制度量深度（米）；天空/无效值编码为 `0.0` |
| `ego2cam` | `[B, 8, 4, 4]` | FP32 | 自车后轴系到各相机系的刚体变换（逆矩阵在线用 $R^T, -R^T t$ 精确求解） |
| `K` | `[B, 8, 3, 3]` | FP32 | 原生 `1920×1080` 去畸变针孔内参矩阵 |
| `ego_status` | `[B, 4]` | FP32 | 严格对齐 NAVSIM 真实字段 `[vx, vy, ax, ay]`（无角速度） |
| `command` | `[B, 4]` | FP32 | 4 维导航 one-hot 指令，**严格隔离于隐空间、Planner 与 Scorer 物理头之外，仅输入 Imitation 头** |
| `z0` | `[64, 8, 2]` | FP32 Buffer | 复用 V4 64 条运动学控制锚点（`anchors_v4_64.npz`） |

> **说明与存储核算：** 不再离线保存 FP16 量化 `ego_xyz`（避免 100 m 处高达 `6.2 cm` 的量化误差与双份几何不一致），所有三维坐标均在模块一按 FP32 由 `depth_shell + ego2cam + K` 实时反投影（耗时 `< 0.2 ms`）。单帧未压缩缓存为 `13.50 + 2.25 + 3.375 + 0.141 = 19.27 MiB`，103,288 帧全量约 **`1.90 TiB`**（若对 `dino_fine` 与 `dp_coarse` 采用逐 token FP8/INT8 量化或 LZ4 压缩，可压至 **`~1.05–1.35 TiB`**）。构建全量缓存前须实测 `/ada` PolarFS 可用配额与写入速率；推理评测（`navtest` / `navhard`）与未来蒸馏后的学生网络均在线运行，不依赖离线缓存。

---

## 3. 隐空间核心一：`WorldState` 双层三维物理世界构建

`WorldState` 是 V5-D 隐空间的核心数据结构，每帧由图像特征单次前向构造，输出四个只读物理场组件供下游 Planner 与 Scorer 反复查询：

```python
WorldState = {
    "S_world":   Tensor[B, 1152, 256],       # 全局表面流形特征（已融合跨相机 360° 拓扑）
    "P_world":   Tensor[B, 1152, 3],         # 各锚点精确 FP32 自车系 3D 表面坐标
    "V_world":   BoolTensor[B, 1152],        # 锚点有效性掩码
    "F_fine":    Tensor[B, 8, 96, 36, 64],   # 细层高分辨率视觉-几何融合场（含全局上下文）
    "V_fine":    Tensor[B, 8, 1, 36, 64],    # 细层有效像素掩码（不裁高度，防天空零稀释）
    "D_shell":   Tensor[B, 8, 72, 128],      # 细层米制深度壳
    "P_fine":    Tensor[B, 8, 72, 128, 3],   # 细层精确 FP32 自车系 3D 表面坐标图
    "V_ray":     BoolTensor[B, 8, 72, 128],  # 射线有效掩码（0.5 < d < 150.0，不裁高度）
    "ego2cam":   Tensor[B, 8, 4, 4],
    "K":         Tensor[B, 8, 3, 3],
}
```

### 3.1 精确 FP32 细层表面反投影与双掩码分离

1. 对 `72 × 128` 网格中心 $u_{\text{nat}}(c) = 15c + 7.0,\; v_{\text{nat}}(r) = 15r + 7.0$，使用原生 $K^{-1}$ 计算单位相机射线并用 $R_{\text{cam} \to \text{ego}} = R_{\text{ego} \to \text{cam}}^T$、$t_{\text{cam} \to \text{ego}} = -R_{\text{ego} \to \text{cam}}^T t_{\text{ego} \to \text{cam}}$ 在线反投影得到精确 FP32 `P_fine: [B, 8, 72, 128, 3]`。
2. **双掩码严格隔离：**
   - `V_ray`（`[B, 8, 72, 128]`）：仅要求 `0.5 < depth_shell < 150.0`（严格对齐 [build_v5b_cache.py](file:///home/jiayu/1_Projects/DirectE2E/env/e2e/build_v5b_cache.py#L242) 深度区间）。**严禁按高度裁剪**，确保大型货车高厢体、龙门架与建筑立面保持有效遮挡，不把盲区误判为自由空间。
   - `V_fine`（`[B, 8, 1, 36, 64]`）：由对应 `2×2` 子块 `V_ray.any()` 得到，同样不裁高度，用于 $\Phi_{\text{fine}}$ 双线性采样时的有效性归一化。
   - `V_obs`（`[B, 8, 18, 32]`）：粗观测与表面锚点沿用驾驶空域过滤 $x \in [-40, 150]\text{ m},\; |y| \le 60\text{ m},\; z \in [-2.0, 4.5]\text{ m}$，让全局表面自注意力聚焦于可交互驾驶空域。

### 3.2 `18 × 32` 粗观测 Token 与保手性 `4 × 4` 局部几何编码

将 `P_fine` 重排为与 `18 × 32` 对齐的 `4 × 4` 子块 `[B, 8, 18, 32, 16, 3]`：

1. **精确前景参考点 `p_obs`（FP32）：** 对每块 16 个子像素按有效深度稳定升序排列，取**第 4 近有效回波**（不足 4 个则取最远有效回波）作为该观测格的物理坐标 $p_{\text{obs}, i} \in \mathbb{R}^3$，并记录该参考子像素在 `4×4` 块内的归一化坐标偏移 $(\delta r_{\text{ref}}, \delta c_{\text{ref}}) \in [-1.5, 1.5]^2$（消除参考点位置随深度跳动造成的局部偏移歧义）。
2. **保手性有序 `4 × 4` 局部几何编码 `LocalGeomEncoder`：**
   $$\Delta p_{i,m} = \operatorname{clip}\left(P_{\text{fine}, i, m} - p_{\text{obs}, i},\ -50.0,\ +50.0\right) \cdot \mathbb{1}_{V_{\text{ray}}}(i, m)$$
   $$\tilde{\Delta p}_{i,m} = \operatorname{sign}(\Delta p_{i,m}) \cdot \ln\left(1 + \frac{|\Delta p_{i,m}|}{0.25}\right), \quad m \in \{0,\dots,15\}$$
   因为减数与被减数均为同一精确 FP32 表面图，零量化噪声。拼接有序偏移（48 维）、`V_ray` 掩码（16 维）与参考子像素位置 $(\delta r_{\text{ref}}, \delta c_{\text{ref}})$（2 维），共 **66 维**，经 `LN(66) -> Linear(66, 64) -> GELU -> Linear(64, 64)` 得 $f_{\text{sub}, i} \in \mathbb{R}^{64}$。
3. **观测射线与时间提示：** 相机光心指向 $p_{\text{obs}, i}$ 的自车系单位射线 $\mathbf{r}_{\text{ego}, i} \in \mathbb{R}^3$、对数深度 $\ln(1 + d_{\text{cam}, i})$（1 维），以及相对当前帧的时间戳 $\Delta t \in \mathbb{R}^1$（单帧固定为 `0.0`，为后续时序叠加预留）。
4. **观测融合投影：** 将 `dino_fine` 和 `dp_dpt_fine` 在线 `2×2` 平均池化得 `dino_coarse (384)` 与 `dpt_coarse (64)`，拼接 `[LN(dino_coarse); LN(dp_coarse); LN(dpt_coarse); f_sub; r_ego; ln(1+d_cam); Δt]`（共 `384+384+64+64+4+1 = 901` 维），经 `Linear(901, 256) -> LN(256) -> GELU -> Linear(256, 256)` 输出 `T_obs: [B, 4608, 256]`（无效位置置零）。

### 3.3 `M = 1,152` 表面锚点种子与 `SurfaceWorldEncoder`

为了同时满足**零固定网格**、**固定形状无显存碎片**、**亚 GiB 确定性注意力**与**多帧线性可扩展**，不直接在 4,608 观测点上做 $O(N^2)$ 自注意力，而是将每个相机 `18 × 32` 观测按 `2 × 2` 分组为 **`9 × 16`** 个表面锚点（8 摄固定共 **`M = 1,152`**）：

1. **真实表面锚点初始化：**
   - `V_world`: 每 `2×2` 组内 `V_obs.any()`（典型有效 850～1,000 / 1,152）；
   - `P_world`: 组内有效 `p_obs` 中相机深度最近的前景有效点（保证每个有效锚点严格落在真实观测三维表面上，无效组坐标置 `0`）；
   - `S^{(0)}`: 组内有效 `T_obs` 的掩码均值，加上 `SeedGeomMLP` 对 4 个子点有效标志与相对偏移 $\operatorname{signed\_log}(p_{\text{obs}} - P_{\text{world}}, 0.5)$（`4 + 12 = 16` 维 $\to$ `256` 维）的残差编码。
2. **2 层 `SurfaceWorldEncoder`（Pre-LN + QK-Norm + 校准波长 3D-RoPE）：**
   每层依次执行：
   - **Surface-to-Observation Cross-Attention（`1,152 ← 4,608`）：** 所有 1,152 个表面锚点以 3D-RoPE 交叉查询全部 8 摄 4,608 个粗观测（按 `V_obs` 有限 sentinel 屏蔽），聚合跨相机重叠区与细粒度局部几何。
   - **`[预留插槽] Temporal Memory Cross-Attention`：** 单帧版直通（Identity）；升级多帧时序时在此插入历史锚点交叉注意力（见 §3.5）。
   - **Global Surface Self-Attention（`1,152 × 1,152`）：** 锚点间在统一自车系三维空间执行 3D-RoPE 自注意力（按 `V_world` 屏蔽），建立 360° × 150 m 跨相机路口拓扑与远近目标关联。
   - **SwiGLU FFN：** `256 -> 688 -> 256`。
   - **盲驾安全保证：** 每层结束对 `~V_world` 锚点显式置零；当某帧 `V_obs` 全为 False（盲驾测试）时，有限 sentinel 掩码与输出置零保证零 `NaN` 且特征严格归零。

### 3.4 `36 × 64` 细层视觉-几何融合场 `F_fine`

这是 V5-D 相对 V5-B/C 及旧版草案最关键的感知升级：将**真正的 `36 × 64` 高分辨率视觉特征**与**全局跨相机上下文**合入细层场，同时彻底杜绝无效区（天空/高厢车）的零向量稀释：

1. **有效性归一化全局上下文上采样：**
   将 `S_world` 还原为网格 `[B, 8, 9, 16, 256]`，经 `Linear(256, 64)` 降维为 `S_ctx`，与浮点有效性图 `V_world_map: [B, 8, 1, 9, 16]` 一同执行 `4×` 双线性上采样至 `36 × 64`，按有效性归一化：
   $$S_{\text{ctx\_fine}} = \frac{\operatorname{Upsample}_{4\times}(S_{\text{ctx}} \cdot V_{\text{world\_map}})}{\operatorname{Upsample}_{4\times}(V_{\text{world\_map}}).\operatorname{clamp\_min}(0.25)}$$
   确保地平线附近的路面与 `z > 4.5 m` 高厢车不会因邻接无效天空格被零向量稀释。
2. **`2 × 2` 子像素深度局部几何（16 维）：** 对每个 `36 × 64` 格对应的 `2 × 2` 个 `72 × 128` 深度点，计算相对格内最近有效点的 $\operatorname{signed\_log}$ 3D 偏移（12 维）与 `V_ray` 掩码（4 维）。
3. **逐像素融合（零 `Conv2d` / 零 `BatchNorm`）：** 拼接 `[LN(dino_fine: 384); LN(dp_dpt_fine: 64); sub_geo(16); S_ctx_fine(64)]`（共 **528 维**），经逐像素 MLP `LN(528) -> Linear(528, 128) -> GELU -> Linear(128, 96) -> LN(96)` 输出 **`F_fine: [B, 8, 96, 36, 64]`**（B=8 FP32 仅占 **54 MiB**）。

### 3.5 原生时序升级协议（V5-D → V5-D-Temporal）

为确保单帧隐空间完成后可直接叠加 4 帧（或更长）历史而**不重写任何主干模块**，`WorldState` 预留严格定义的流式时序记忆接口：

- **历史帧刚体对齐：** 仅缓存过去 $H$ 帧（如 $t \in \{-1.5, -1.0, -0.5\}\text{ s}$）压缩后的全球表面锚点 `(S_world^{(t-k)}, P_world^{(t-k)}, V_world^{(t-k)})`（每帧仅 $1,152$ 个 token，可选按前景/道路显著性保留前 512 个）。在当前帧 $t=0$，用自车里程计刚体矩阵将其坐标变换至当前自车系：
  $$P_{\text{world}}^{(t-k \to 0)} = T_{\text{ego}_0 \leftarrow \text{ego}_{t-k}} \cdot P_{\text{world}}^{(t-k)}$$
- **时间编码与线性复杂度融合：** 为每个历史锚点注入正弦时间编码 `TimeEmbed(Δt_k)`，拼入 `SurfaceWorldEncoder` 预留的 **Temporal Cross-Attention** KV 队列（形状 `[B, H·M_hist, 256]`）。当前帧 1,152 个表面锚点通过**同一套 3D-RoPE** 同时比对历史时刻与当前时刻在相同自车坐标下的三维点云位置——**运动车辆在前后帧的物理位移（速度矢量）与被短暂遮挡目标的持久记忆均在隐空间内自然涌现**，且注意力复杂度仅随历史帧数线性增长 $O(H \cdot M \cdot M_{\text{hist}})$（4 帧 `1152 × 3456` 仅约 `0.95 GiB`）。

---

## 4. 隐空间核心二：统一连续三维场查询算子

隐空间对下游所有模块（Planner、Scorer、以及未来 Flow Matching / GRPO）仅暴露两个纯几何驱动的连续三维查询函数。

### 4.1 高分辨率遮挡感知局部探针 $\Phi_{\text{fine}}(G \mid \text{WorldState})$

**接口契约：** 输入任意三维点集 $G \in \mathbb{R}^{B \times Q \times 3}$（禁止传入 Anchor ID、轨迹索引或 `command`）；输出局部连续视觉-几何表征 $H_{\text{fine}} \in \mathbb{R}^{B \times Q \times 64}$。

1. **显式标量投影（兼容 PPU `batch=1` 限制，零半像素误差）：**
   沿用 [perspective_shell_v5b_head.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/perspective_shell_v5b_head.py#L25-L39) 的显式标量乘加避免 PPU 广播 `matmul` 异常，将 $G$ 投至全部 8 摄得 $(x_c, y_c, d_c)$，按 §2.2 计算统一的 `(un, vn)` 与 `72×128` 格坐标 `(u_shell, v_shell)`，视锥掩码 `in_fov = (d_c > 0.5) & (|un| <= 1) & (|vn| <= 1)`。
2. **遮挡感知多相机融合（修复原草案仅按 `w_border` 选 Top-2 导致遮挡倒退的缺陷）：**
   - 在 `torch.no_grad()` 下查取 `D_shell (72×128)` 中心格深度 $d_{\text{shell}}$ 与 `v_ray = in_fov & (d_shell > 0.5) & (d_shell < 150.0)`。
   - 计算有符号射线深度余量 $\Delta d_c = d_c - d_{\text{shell}}$ 与距离自适应容差 $\sigma_d = \operatorname{clip}(0.08 \cdot \max(d_c^{\text{detach}}, 1.0),\ 0.5,\ 4.0)$：
     $$p_{\text{surf}} = e^{-\frac{1}{2}(\Delta d_c / \sigma_d)^2} \cdot v_{\text{ray}}, \quad p_{\text{free}} = \sigma\!\left(\frac{-\Delta d_c - \sigma_d}{0.5\sigma_d}\right) v_{\text{ray}}, \quad p_{\text{occ}} = \sigma\!\left(\frac{\Delta d_c - \sigma_d}{0.5\sigma_d}\right) v_{\text{ray}}$$
   - 定义严格为正的边缘平滑衰减 $b_c = \left(0.05 + 0.95 \cdot \max(0,\, \min(1 - |u_n|, 1 - |v_n|))\right) \cdot \mathbb{1}_{\text{in\_fov}}$（避免视锥边缘出现 `0/0` NaN）。
   - **可见性优先多相机权重：** 令未归一化权重为 $\tilde{w}_c = b_c \cdot (p_{\text{surf}} + 0.25\, p_{\text{free}} + 0.02\, p_{\text{occ}}) \cdot v_{\text{ray}}$，跨 8 摄归一化得 $w_c = \tilde{w}_c / \max(\sum_{c'} \tilde{w}_{c'}, 10^{-6})$。重叠区中**无遮挡视角自动主导**，同时在相机拼接缝平滑过渡；跨 8 摄构造与 V5-C 等价的 4 维多视角可见性共识：
     $$s_{\text{vis}} = \left[\mathbb{1}_{\exists c:\, v_{\text{ray}, c}},\ \max_c p_{\text{free}, c},\ \max_c p_{\text{surf}, c},\ \max_c p_{\text{occ}, c} \cdot \left(1 - \max_c p_{\text{free}, c}\right)\right] \in \mathbb{R}^4$$
3. **高分辨率视觉采样与最优视角 `3 × 3` 保手性几何（先融合再过 MLP，降显存 $2.5\times$）：**
   - **细层视觉读取（96 维）：** 在 `DeterministicSampling()`（[v3_sampling.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/v3_sampling.py)）下对 `F_fine` 做双线性 `F.grid_sample`，并用 `no_grad` 的 `V_fine` 双线性采样值除以 `clamp_min(0.25)` 做有效性归一化（保持对查询点坐标 $G$ 的精确连续梯度），再按 $w_c$ 跨 8 摄加权和得 $f_{\text{vis}} \in \mathbb{R}^{B \times Q \times 96}$。
   - **最优可见单相机 `3 × 3` 保手性局部几何（51 维）：** 仅对可见权重最大的单相机 $c^* = \arg\max_c w_c$ 在 `72 × 128` 深度壳上 Gather 周围 $3 \times 3$ 邻域（避免混叠不同朝向相机的像素网格顺序，同时把 Gather 与 MLP 显存减半）：
     - 有序自车系相对 3D 偏移（27 维）：$\operatorname{signed\_log}(P_{\text{fine}, c^*, k} - g,\ s_0=0.25)$（对 $g$ 保持连续梯度）；
     - 归一化有符号射线余量（9 维）：$\operatorname{clip}((d_{c^*} - D_{\text{shell}, c^*, k}) / \sigma_d,\ -4,\ 4)$；
     - 邻域射线有效掩码（9 维）：`V_ray` 对应 9 点；
     - 对齐与视角提示（6 维）：$(\delta u, \delta v, \ln(1 + d_{c^*}), \mathbf{r}_{\text{ego}, c^*})$。
   - **紧凑局部编码：** 拼接 `[f_vis (96); f_geo_3x3 (51); s_vis (4)] = 151` 维，经 `LN(151) -> Linear(151, 128) -> GELU -> Linear(128, 64)`，按 `vis_any = s_vis[..., 0:1]` 门控融合盲区向量 `e_unobserved (64)`，输出 $H_{\text{fine}} \in \mathbb{R}^{B \times Q \times 64}$。

### 4.2 校准波长全局三维场查询 $\Phi_{\text{global}}(Q_{\text{in}}, G \mid S_{\text{world}}, P_{\text{world}}, V_{\text{world}})$

**接口契约：** 输入查询特征 $Q_{\text{in}} \in \mathbb{R}^{B \times Q \times 256}$ 与三维锚点坐标 $G \in \mathbb{R}^{B \times Q \times 3}$；输出更新后的全局空间特征 $H_{\text{global}} \in \mathbb{R}^{B \times Q \times 256}$。

1. **物理校准的多尺度各向异性 3D-RoPE（零浪费死通道）：**
   单头维度 $d_h = 32$ 切分为 **X 轴 12 维（6 对）、Y 轴 12 维（6 对）、Z 轴 8 维（4 对）**。各 Head 分组按显式物理波长区间 $[\lambda_{\min, h, a}, \lambda_{\max, h, a}]$ 等比布频（彻底修复原草案远距 Head 出现 1–9 km 死通道的问题）：
   $$\lambda_{h,a,k} = \lambda_{\min, h, a} \cdot \left(\frac{\lambda_{\max, h, a}}{\lambda_{\min, h, a}}\right)^{k / (m_a - 1)}, \qquad \theta_{h,a,k}(p_a) = \frac{2\pi \, p_a}{\lambda_{h,a,k}}, \quad k = 0, \dots, m_a - 1$$

   | Head 分组 | 水平波长 $[\lambda_{\min}, \lambda_{\max}]_{xy}$ | 垂直波长 $[\lambda_{\min}, \lambda_{\max}]_{z}$ | 驾驶空域内相位活跃度与职责 |
   | --- | --- | --- | --- |
   | Head 0, 1 | `[2.0 m, 32.0 m]` | `[0.5 m, 4.0 m]` | 近身 0.5 m 位移即转 90°；精细路沿、相邻车身与静态障碍 |
   | Head 2, 3, 4 | `[8.0 m, 128.0 m]` | `[1.0 m, 10.0 m]` | 中距车道走势、路口拓扑、邻车道并线间隙 |
   | Head 5, 6, 7 | `[32.0 m, 400.0 m]` | `[2.5 m, 20.0 m]` | 150 m 处仍转 135°（6.5 m 高度转 117°）；全视野单调无混叠远车回溯 |

2. **QK-Norm + 确定性安全注意力（`d_k = d_v = 32`）：**
   旋转前对每头 $Q, K$ 独立做 `RMSNorm(32)`。计算显式 `logits = (q @ k^T) / sqrt(32)`，对 `~V_world` 填有限 sentinel `finfo.min / 2`，`softmax` 后再次清零无效位，保证盲驾全零掩码不产生 `NaN` 且兼容 TF32/确定性反向（不再采用会踢掉融合核且在 TF32 下炸掉方差的 `d_v = 48` 拼接与 `O_2 - O_1^2` 二阶矩）。
3. **无截断数值稳定一阶相对注意力质心：**
   直接复用注意力权重 `weights [B, 8, Q, 1152]` 对未截断的精确坐标 `P_world [B, 1, 1152, 3]` 做凸组合（额外计算量 `< 0.5%`，150 m 处零 80 m 截断偏置，TF32 下零灾难性抵消）：
   $$\Delta \mu_g^h = \left(\sum_{m=1}^{1152} \alpha_{g,m}^h P_{\text{world}, m} - g\right) \cdot \mathbb{1}_{\exists m:\, V_{\text{world}, m}}$$
   对每头质心偏移做 $\operatorname{signed\_log}(\Delta \mu_g^h, s_0 = 1.0)$（8 头共 24 维），与 $O_{\text{feat}}$（256 维）拼接为 **280 维**，经 `Linear(280, 256)` 输出，接标准 Pre-LN 残差与 SwiGLU FFN。

---

## 5. 下游规划器接口：权重共享运动学精修器（Flow-Matching-Ready）

Planner 消费只读 `WorldState`，沿用 V4/V5-C 验证过的精确 RK2 `KinematicBicycle`（[kinematic_bicycle.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/kinematic_bicycle.py)，输出 `traj_8 [B, 64, 8, 3]` 与 `traj_20 [B, 64, 20, 3]`）及 64 条控制锚点 `z0: [64, 8, 2]`。

### 5.1 输入隔离与初始化

- **严格本体状态正则化（对齐 V4/V5-C）：** 训练时对 4 维 `ego_status = [vx, vy, ax, ay]` 施加 40% 随机置零与高斯噪声 `[0.2, 0.2, 0.15, 0.15]`，拼接 dropout 标志位构成 5 维 `ego_cond`（`KinematicBicycle` 积分始终使用真实实测 `vx`）。
- **严格导航指令隔离：** `command` 不进入 Planner 任何分支。
- **锚点初始化：** 计算 `init = bike(z0, vx)['traj_8']`，构造多模态查询底色 `Q_traj^(0) = AnchorMLP(init[..., :2].flatten(2)) + ProposalsEmb(64)`（`[B, 64, 256]`，保留模态身份区分）。

### 5.2 跨轮次权重共享精修循环（$r = 1, 2, 3$，真 Act3D `weight_tying` + `AdaLN`）

参考 Act3D 消融中“跨同构精修阶段共享权重”的核心收益（Table 2：`−17.5%`），三轮精修**共享同一套** $\Phi_{\text{global}}^{\text{plan}}$、足迹聚合器与双轴轨迹 Transformer，仅通过每轮的条件嵌入 `c_r = RoundEmb(r)` 经 **AdaLN-Zero** 调制层归一化尺度与门控（末层控制残差投影 `ControlHead_r: Linear(256, 2)` 保留每轮独立并**零初始化**）：

1. **Step 1 — 512 航点全 8 头全局读取：**
   对当前 `traj_8` 每个航点 $w \in \{0,\dots,7\}$ 拼接运动学状态 $(t_w/4,\, x/50,\, y/20,\, \sin\psi,\, \cos\psi,\, v/15,\, a/4,\, \kappa/0.2,\, \text{ego\_cond})$（13 维），经 `ActionStateMLP(13, 128, 256)` 加至 $Q_{\text{traj}}^{(r-1)}$，在锚点 $(x, y, z=0.5\text{ m})$ 调用 $\Phi_{\text{global}}^{\text{plan}}$，得 `H_wp: [B, 64, 8, 256]`。
2. **Step 2 — 零盲区高分辨率车身足迹读取与全可微聚合（彻底取消 `argmax` / `u_local` / `L_gen_local`）：**
   - 对 `traj_20` 全部 `64 × 20 × 4 = 5,120` 个精确车身圆（沿用 [navsim_losses.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/navsim_losses.py#L10-L12)：车长 `5.176 m`、车宽 `2.297 m`、半径 `1.3182 m`、圆心偏移 `s_j ∈ {-0.480, 0.814, 2.108, 3.402} m`）构造双高度查询点 $z_{\text{low}} = 0.15\text{ m},\; z_{\text{high}} = 0.85\text{ m}$，调用共享 $\Phi_{\text{fine}}$ 并融合双高度得 `H_circ: [B, 64, 20, 4, 64]`。
   - **逐时刻四圆极值保留聚合：** 对每个 0.2 s 时刻的 4 个车身圆拼接 `[max_pool_4; mean_pool_4]` 得 `H_step: [B, 64, 20, 128]`——天然保留任一车角突出压沿或擦碰静态障碍的极值证据，且 100% 对路沿和路中静止车辆/锥桶同等有效、全链路可微。
   - **局部时间交叉聚合（20 步 $\to$ 8 航点）：** 以 8 个航点特征作为 Query、20 步 `H_step`（加步时相对编码）作为 Key/Value，施加固定尺度的时间高斯偏置 $-(t_{20} - t_w)^2 / (2 \times 0.4^2)$（无无界风险项干扰），执行单层多头交叉注意力得 `H_local_wp: [B, 64, 8, 128]`。
3. **Step 3 — 双轴轨迹交互 Transformer（恢复 64 候选协同）：**
   - 拼接 `[H_wp(256); H_local_wp(128)]` 投影回 `256` 维并接 `AdaLN(c_r)`；
   - **轨内时序自注意力（Temporal Self-Attn，`[B*64, 8, 256]`）：** 1 层，将远端 3.5 s 处的窄道/来车约束回传至 0.5 s 处提前减速修角；
   - **跨候选模态自注意力（Inter-Candidate Self-Attn，`[B, 64, 256]`）：** 将 8 步均值池化为轨级 token 执行 1 层跨 64 候选 Self-Attention + FFN，再以门控残差广播回 8 步，恢复 V4/V5-C 的多模态排斥与走廊覆盖能力。
4. **Step 4 — 控制残差更新：**
   每步独立输出 `ΔZ^r: [B, 64, 8, 2]`（零初始化），更新 $Z^r = Z^{r-1} + \Delta Z^r$ 与 $Q_{\text{traj}}^{(r)}$，送入 `KinematicBicycle` 进入下一轮。

### 5.3 Generator 损失与 Flow Matching 无缝升级映射

- **当前损失：** 完全沿用 V4/V5-C 经验证的 `generation_losses`（[navsim_v4_planner_head.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/navsim_v4_planner_head.py#L205-L229)）：`rec`（WTA + 6 伪标签匈牙利匹配，层权 `0.25/0.5/1.0`）+ `road`（15.0）+ `veh`（25.0）+ `smooth`（0.5，层权 `0.2/0.4/1.0`）。**不引入 `L_gen_local`**，彻底杜绝预测误差梯度回传扭曲生成坐标。
- **未来升级 Flow Matching 的零重构接口：**

| 组件 | 当前 V5-D（三轮运动学精修） | 未来 V5-D-FM（条件 Flow Matching） |
| --- | --- | --- |
| `WorldState` + $\Phi_{\text{fine}}$ + $\Phi_{\text{global}}^{\text{plan}}$ | 每帧前向构建一次，三轮复用 | **100% 零改动复用**（每帧前向一次，ODE $S$ 步复用） |
| 轮次/时间调制 `AdaLN(c)` | `c = RoundEmb(r)` | 替换为 `c = SinusoidalTimeEmb(τ)`（$\tau \in [0, 1]$） |
| 输入轨迹 $Z$ | `Z^{r-1}`（来自固定锚点 `z0`） | 加噪控制流 $Z_\tau = (1-\tau)Z_0 + \tau Z_1$（或锚点条件截断流） |
| 网络输出 | 控制残差 $\Delta Z^r$ | 速度场 $v_\theta(Z_\tau, \tau \mid \text{WorldState})$，欧拉/中点积分 |

---

## 6. 下游评分器接口：解耦物理评分器（V4 稳健口径 · GRPO-Ready）

遵循审慎演进原则，**暂不采用 V4-B 的逐时刻道路余量回归、Boltzmann Soft-Min 或可学习 cliff 标定**，而是在全新的双层三维特征场 `WorldState` 上构建一套**干净、独立读头、支持任意候选组大小 $G$** 的物理评分器。

### 6.1 梯度边界与参数共享矩阵

最终候选轨迹 `traj_8 / traj_20` 严格执行 **`poses.detach()`**，确保 Scorer 损失对 Planner 参数的梯度严格为 `0.0`，同时允许 Scorer 物理监督梯度回传更新 `WorldState`（`SurfaceWorldEncoder` 与 `FineVisProj`）以及共享的 $\Phi_{\text{fine}}$：

| 模块 | 跨阶段 / Planner-Scorer 共享策略 | 依据 |
| --- | --- | --- |
| 冻结双教师（`DINOv3` + `Depth Pro 2-S`） | 冻结共享 | 未来统一蒸馏为单学生 |
| `WorldState`（`SurfaceWorldEncoder` + `FineVisProj`） | 全模型共享（每帧构建一次） | 统一三维隐空间，同时吸收规划与物理判别梯度 |
| 校准波长 3D-RoPE 频率表 | 全模型共享 | 全局一致的空间度量坐标系 |
| $\Phi_{\text{fine}}$ 细层局部探针 | Planner 三轮 + Scorer 共享 | 纯几何客观局部表面与视觉特征解码 |
| $\Phi_{\text{global}}^{\text{plan}}$ | **仅 Planner 三轮内共享**（`AdaLN` 调制） | 符合 Act3D 同构任务 `weight_tying` 前提，对齐 Flow Matching |
| $\Phi_{\text{global}}^{\text{score}}$ | **Scorer 独立参数** | 隔离生成与安全判别注意力焦点，避免梯度打架 |
| Scorer `Road / Collision / Headway / Imitation` 头 | 各自独立 | 物理安全与导航模仿严格解耦 |

### 6.2 任意组大小 $G$ 评分流程与物理头设计

给定任意候选集 `poses_20: [B, G, 20, 3]`（当前 $G = 64$，未来 GRPO 可为任意采样组大小 $G$），全部 `poses.detach()`：

1. **独立全局动态读取（$\Phi_{\text{global}}^{\text{score}}$）：**
   对 `poses_8`（`G × 8` 航点）构造动态状态查询（含 `t, x/50, y/20, sinψ, cosψ, v/15, a/4, κ/0.2, ego_status`，**严禁含 `command`**），调用独立 $\Phi_{\text{global}}^{\text{score}}$ 得 `H_sc_glob: [B, G, 8, 256]`（解除 V5-C 单 head 32 维瓶颈）。
2. **高分辨率全车身足迹读取（$\Phi_{\text{fine}}$）：**
   - 对 `poses_20` 全部 `G × 20 × 4` 个车身圆（双高度 $0.15\text{ m} / 0.85\text{ m}$）调用共享 $\Phi_{\text{fine}}$，每步经 `[max_pool_4; mean_pool_4]` 得 `H_sc_step: [B, G, 20, 128]`。
   - **严格单调无偏聚合：** 沿 20 步分别执行 `max_pool_20`（捕获单步压沿/静障极值）与学习型 `attentive_pool_20`（捕获全程环境态势），拼接投影得轨级细层安全摘要 `H_sc_local_road: [B, G, 256]`；另取对应 `traj_8` 的 8 步子集聚合得 `H_sc_local_col: [B, G, 128]`。
3. **跨候选交互（2 层 Self-Attention，`[B, G, 256]`）：**
   构造轨级表征 `Q_sc = TrajMLP(poses_8, v, κ) + EgoMLP(ego_status) + MeanPool(H_sc_glob) + H_sc_local_road`，经 2 层候选间 Self-Attention + FFN + `out_ln` 得 `Q_sc_out: [B, G, 256]`。
4. **物理安全三头（严格隔离 `command`）与模仿头（唯一 `command` 入口）：**
   - **Road 头 (`z_road`)：** `MLP([Q_sc_out; H_sc_local_road]) -> 1`（深度依赖 `36×64` 高分辨率视觉语义 + `72×128` 细层几何足迹）。
   - **Collision 头 (`z_col`)：** `MLP([Q_sc_out; MaxPool(H_sc_glob); H_sc_local_col]) -> 1`（融合全局动态来车与局部静态障碍）。
   - **Headway 头 (`z_hw`)：** `MLP([Q_sc_out; MaxPool(H_sc_glob); EgoSpeedEmb(ego_status); NearStatic0.5s]) -> 1`（**修复原草案拿 `t = 3.5 s` 未来前移坐标查 `t = 0` 静态深度壳的时空错配**，以全局动态表征为主、仅对近程 `t = 0.5 s` 辅以静态局部确认）。
   - **Imitation 头 (`z_im`)：** 严格沿用 V4/V5-C 的 **40% null-command dropout** 与门控注入 `Q_sc_out + gate(cond).sigmoid() * cond`，输出模仿 logits `z_im: [B, G]`。

### 6.3 损失函数、选轨口径与 GRPO 对接

- **Scorer 损失（完整沿用 V4 经验证配方）：**
  $$\mathcal{L}_{\text{scorer}} = \operatorname{BCE}(z_{\text{safe}}, y_{\text{geo}}) + 0.5 \cdot \frac{1}{3}\sum_{i=0}^{2}\mathcal{L}_{\text{pair}}(z_{\text{safe}, i}, y_{\text{geo}, i}) + \mathcal{L}_{\text{im}}(\text{ADE-soft KL}) + 0.25 \cdot \mathcal{L}_{\text{suppress}}(z_{\text{im}}, y_{\text{geo}})$$
  其中 `y_geo = [y_road, y_col, y_hw]` 由现有 `geometric_targets`（[navsim_v4_planner_head.py](file:///home/jiayu/1_Projects/DirectE2E/mmdet3d/models/fbbev/planner_head/navsim_v4_planner_head.py#L178-L184)）产出，保留 `0.25 * suppress` 明确压制危险轨的模仿概率。
- **Energy 选轨：** 完整沿用 V4 默认选轨公式与权重（`alpha_road=1.5, alpha_col=1.5, alpha_hw=0.5, w_im=0.1, w_prog=0.0, w_jerk=0.02`），零测试集调参。
- **未来 GRPO 对接：** 当 Planner 升级为随机 Flow Matching 策略后，同一帧仅需构造一次 `WorldState`（冻结或慢更新），从策略采样 $G$ 条轨迹送入本 Scorer（或闭环奖励器），`Q_sc` 的跨候选交互天然适配组内相对优势归一化 $\hat{A}_g = (r_g - \bar{r}) / \sigma_r$，直接驱动策略更新。

---

## 7. FP32 确定性显存、算力与存储核算

基于项目强制要求（**FP32 + `torch.use_deterministic_algorithms(True)` + `DeterministicSampling()`**，此时 PyTorch 必然使用 **Math SDPA**，不依赖无法开启的 FlashAttention），按固定形状逐模块诚实核算单卡峰值显存（以 PPU 96 GiB 单卡 `B = 8` 为基准，同时给出 RTX 5090 32 GiB 适配结论）：

| 模块 / 计算项 | 关键张量形状（`B = 8`，固定形状） | 确定性 Math SDPA 反向保留激活估算（FP32） | 优化与硬件适配说明 |
| --- | --- | ---: | --- |
| 细层场 `P_fine` + `F_fine` | `[8, 8, 72, 128, 3]` + `[8, 8, 96, 36, 64]` | `~0.15 GiB` | 固定形状，零动态分配器碎片 |
| `SurfaceWorldEncoder`（2 层） | Cross `[8, 8, 1152, 4608]` (`1.27 GiB`)<br>Self `[8, 8, 1152, 1152]` (`0.32 GiB`) | 无 ckpt: **`~7.5 GiB`**<br>开 2 层 ckpt: **`~2.2 GiB`** | Math SDPA 反向需同时保存 logits 与 softmax 权重（约 `2.3×`） |
| $\Phi_{\text{global}}^{\text{plan}}$（3 轮共享） | `3 × [8, 8, 512, 1152]` (`144 MiB`/轮) | **`~1.1 GiB`** | 较原草案 `512 × 3200` 显存与算力降 **`2.8×`** |
| $\Phi_{\text{global}}^{\text{score}}$（1 轮） | `[8, 8, 512, 1152]` (`144 MiB`) | **`~0.35 GiB`** | 独立读头，固定形状 |
| $\Phi_{\text{fine}}$（Planner 3 轮 + Scorer 1 轮） | `4 × [8, 10240, 151 → 128 → 64]` | **`~1.3 GiB`** | 跨相机先融合再过 MLP + 单相机 `3×3` Gather，较原草案降 **`2.5×`** |
| 双轴轨迹交互 & Scorer 跨候选交互 | `[512, 8, 256]` + `[8, 64, 256]` | `< 0.15 GiB` | 可忽略 |
| 参数（约 16M～20M）+ AdamW + 梯度 + 损失 + 缓存 | — | `~1.2 GiB` | 与 V5-C 参数量级接近 |
| **单卡训练总峰值显存（FP32 确定性）** | **`B = 8`** | **无 ckpt: `~11.5–13.5 GiB`**<br>**2 层 Encoder ckpt: `~6.5–8.0 GiB`** | **4× PPU (96 GiB) 极宽松；8× RTX 5090 (32 GiB) 用 `B=4` 或 `B=8`+ckpt 均可轻松运行** |

---

## 8. 结构门禁、几何自检与实施阶梯

按项目工程红线，在进入 12 轮完整训练前须按序通过以下 3 个阶梯：

### Stage 0 · CPU 确定性单测与反事实结构门禁（全部 8 项 PASS 才允许启动设备门禁）

1. **三坐标系零误差对齐单测：** 构造任意原生 $K$、外参 `ego2cam` 与三维点 $g$，验证原生反投影 `P_fine`、`72×128` 格中心 Gather 坐标 $(u_s, v_s)$ 与 `36×64` `F.grid_sample(..., align_corners=False)` 归一化坐标 `(un, vn)` 在四角与格中心处误差 `< 1e-6`，零半像素偏移。
2. **零固定网格与 `command` 零泄漏断言：** 静态扫描确认无固定空间坐标表或无坐标 Register；翻转 `command` 四个方向，断言 `WorldState`、Planner 三轮轨迹、`z_road / z_col / z_hw` 及 $\Phi_{\text{fine}}$ 输出的最大绝对差严格为 `0.0`，且 `z_im` 变化显著（`> 0.01`）。
3. **遮挡感知多相机融合单测：** 在两相机重叠区放置点 $g$，令中心视场相机（高 `b_c`）在 $g$ 前方存在遮挡物（$d_{\text{shell}} < d_c$）、边缘视角相机（低 `b_c`）直接命中表面（$d_{\text{shell}} = d_c$），断言无遮挡相机权重占绝对主导（`> 0.85`），且多视角共识 `free / occ` 与 V5-C `test_multiview` 一致；同时验证 $u_n = \pm 1.0$ 边界点零 `NaN`。
4. **有效性归一化防零稀释单测：** 将地平线以上天空与 `z > 4.5 m` 区域置为无效，断言紧邻地平线的有效路面在 `S_ctx_fine` 与 `F_fine` 双线性采样中不发生零向量稀释，高厢车位置 `V_fine == 1` 且特征非零。
5. **全盲帧安全与无 `-g` 泄漏单测：** 将 `V_ray`、`V_obs`、`depth_shell` 全置零，断言前向与反向零 `NaN / Inf`，且 $\Phi_{\text{global}}$ 的相对质心项 $\Delta \mu_g^h$ 严格为 `0.0`（不泄漏查询点绝对坐标 `-g`）。
6. **校准波长 3D-RoPE 相对不变性与活跃度单测：** 整体平移 $G$ 与 $P_{\text{world}}$ 任意位移 $(+30, -15, +2)\text{ m}$，断言 $\Phi_{\text{global}}$ 输出绝对差 `< 1e-5`；同时断言全部 8 个 Head 的所有旋转对在 150 m × 6.5 m 驾驶空域内均具有效相位变化。
7. **Scorer 梯度隔离与双轴轨迹梯度单测：** 仅反传 $\mathcal{L}_{\text{scorer}}$，断言 Planner 所有参数及 `candidates` 梯度严格为 `None`，同时 `SurfaceWorldEncoder`、`FineVisProj`、$\Phi_{\text{fine}}$ 与 $\Phi_{\text{global}}^{\text{score}}$ 梯度范数严格 `> 0`；再检验 Planner 损失可穿透 $\Phi_{\text{fine}}$ 双线性网格将横向位置梯度传回控制量 $Z$，且跨 64 候选交互对其他模态梯度非零。
8. **FP32 逐位确定性单测：** 相同随机种子下连续两次前向 + 反向（含 `DeterministicSampling()`），断言损失与所有参数梯度逐位一致（`max_abs_diff == 0`）。

### Stage 1 · 小样本缓存构建与 100 步真实设备门禁

1. 先按新三层整数对齐格式生成 3,200 帧门禁缓存（核对教师输出与在线提取误差 `== 0`、检查 PolarFS 写入吞吐与总容量余量）。
2. 在 4× PPU（物理 4–7，`4×8=32`）或 8× RTX 5090（`8×4=32`）执行 100 步真实 DDP 门禁：核查全步有限性、总损失收敛、全部子模块梯度范数 `> 0`、全盲输入与正常输入选轨显著偏移（验证未退化为自车状态盲驾）、以及实测峰值显存与单步耗时。

### Stage 2 · 全量缓存、12 轮训练与严格验证选优

门禁全部通过后，构建完整 103,288 帧双教师多尺度缓存并执行 12 轮训练（31,920 步，EMA，按完整 18,179 帧 `navtrain-val` 默认选轨 PDMS 选最佳轮），仅对验证最佳轮执行一次 `navtest`（v1.1 PDMS + v2 单阶段 EPDMS）与 `navhard` 双阶段评测，不基于测试集调参或重选轮次。
