# bev_planner_fb_mmp.py 设计详解

配置入口：[configs/bev_next/bev_planner_fb_mmp.py](../../configs/bev_next/bev_planner_fb_mmp.py)。代码基准为当前工作区，对应提交 `d53d4c8`；模型与训练实现承接 `5d35e8a`，最新提交补充评分管线的单位 BDA 元数据与占位地图过滤。

当前落地的 `bev_planner_fb_mmp.py`，是一套主动切断已识别运动捷径、主干训练期间不挂 BEV 语义监督头的视觉端到端规划架构。它去掉 Ego Status，禁止六相机跨曝光位姿差进入网络，也不对历史 BEV 做真实位姿对齐；前端通过深度监督与双路径投影建立空间几何，后端通过 32 条候选轨迹的模仿、蒸馏和安全约束，把驾驶任务的反馈传回视觉特征。

这套设计希望回答的问题是：**当速度与场景结构都必须从视觉中提取时，几何深度监督与多模态规划，能在 BEV 中形成多少可用于驾驶的车辆、道路和运动信息？** 训练与验收现已完成，实测证据见[独立验收报告](BEVPLANNER_FB_MMP_RESULTS.md)：观察到视觉依赖，固定冻结探针未显示明显语义收益。这里的“无语义头”不等于完全无语义监督：backbone 使用 nuImages 2D 监督预训练，规划损失也使用离线未来车辆框和真实道路地图。

## 一 总体架构与端到端数据流

整套系统可以分成三条相互配合的路径：在线视觉前向负责生成轨迹；训练监督负责教会提案拟人行驶、避障和留在道路内；训练结束后的独立验收负责检查模型是否真的读图、是否靠停车降低碰撞，以及 BEV 中是否出现可线性解码的语义。

在线模型的场景输入为六路图像、静态相机标定及图像增强矩阵，导航 Command 只在最后的模仿选轨头注入。序列起始标志仅用于清空历史。真实位姿、点云、车辆框、地图和自车运动状态用于构造监督或评测，不作为视觉前向的运动输入。

### 1.1 主干函数调用与张量流

下面的箭头表示函数调用或张量依赖；历史回环跨越相邻推理时刻。方括号内采用 PyTorch 的实际维度顺序。

```mermaid
flowchart TD
    INPUT["PrepareMMPImageInputs.__call__() → collate/scatter<br/>单样本图像 [6,3,256,704]<br/>组批后 [B,6,3,256,704] 与静态标定"]
    ENTRY["BEVPlannerFBMMP.forward_train()<br/>或 forward_test() → simple_test()"]
    EXTRACT["extract_img_bev_feat()"]
    IMAGE["BEVPlanner.image_encoder()<br/>ResNet-50 → CustomFPN<br/>[B,6,256,16,44]"]
    DEPTH["CM_DepthNet.get_mlp_input() → forward()<br/>Context [B,6,80,16,44]<br/>Depth [B,6,118,16,44]"]
    FWD["MMPForwardProjection.forward() 继承入口<br/>view_transform() → view_transform_core()<br/>get_lidar_coor() → voxel_pooling_v2()<br/>F_fwd [B,80,128,128]"]
    BWD["DepthAwareBackwardProjection.forward()<br/>project_points() → grid_sample()<br/>refine() → interpolate() × alpha<br/>残差 [B,80,128,128]"]
    CURRENT["F_curr = 前向 BEV + 反向残差<br/>[B,80,128,128]"]
    HISTORY["四帧历史缓存<br/>[B,320,128,128]<br/>序列开始时用当前帧填充"]
    CAT["torch.cat(current, history)<br/>[B,400,128,128]"]
    FUSE["history_fusion()<br/>Conv1×1 400→80 + BN + ReLU"]
    ENCODER["bev_encoder()<br/>CustomResNet → FPN_LSS<br/>[B,256,128,128]"]
    XY["拼接固定二维坐标 [B,2,128,128]<br/>coordinates(): Conv3×3 258→256 → Conv1×1<br/>F_bev [B,256,128,128]"]
    HEAD["DriveJepaStylePlannerHead.forward()<br/>两层 ProposalLayer.forward()<br/>32 条轨迹 [B,32,6,2]"]
    SAFE["safe_norm() → safe()<br/>NC 与 DAC logits [B,32,2]"]
    CMD["Command [B]<br/>训练期 40% 替换为 NULL_CMD"]
    IM["cmd_emb() → cnorm() → cmd_gate() → im()<br/>模仿 logits [B,32]"]
    SELECT["log_softmax + 安全 log 概率 → argmax<br/>selected [B,6,2]"]

    INPUT --> ENTRY --> EXTRACT --> IMAGE --> DEPTH
    DEPTH --> FWD
    DEPTH --> BWD
    FWD --> CURRENT
    BWD --> CURRENT
    CURRENT --> CAT
    HISTORY --> CAT
    CAT -. "前 320 通道 detach，留给下一帧" .-> HISTORY
    CAT --> FUSE --> ENCODER --> XY --> HEAD
    HEAD --> SAFE --> SELECT
    HEAD --> IM --> SELECT
    CMD --> IM
```

这里有两个容易在简图中漏掉的细节。第一，时序输入是**当前帧加四帧历史，共五帧**，先把 400 通道压回 80 通道，再进入 BEV encoder。第二，四帧历史均已 `detach`：当前损失能更新历史融合与后续网络，但不会反传到过去四次图像编码过程。这个实现没有跨五帧展开的反向传播。

### 1.2 符号与坐标约定

| 符号 | 当前值 | 含义 |
|---|---:|---|
| B | 训练时每卡 8；配对推理时 1 | 当前进程中的 batch，正式训练四卡合计 32 |
| N | 6 | 六路相机 |
| D | 118 | 深度桶，代表值为 1 + 0.5k m，k=0…117 |
| K | 32 | 规划提案数量 |
| T | 6 | 未来路点数，间隔 0.5 s，覆盖 3 s |
| S | 9 | 每个路点周围的局部采样点数 |
| A | 最多 32 | 缓存中的周围车辆数，与 K 含义不同 |
| C_body | 4 | 自车轮廓覆盖圆数，与相机数量无关 |
| BEV 物理域 | x∈[-16,48)，y∈[-32,32) m | x 向前、y 向左，0.5 m/格 |
| BEV 张量轴 | [B,C,Y,X] | 行对应 y，列对应 x；轨迹最后一维始终是 [x,y] |

BEV 第一个格心是 `(-15.75,-31.75)`，格点索引与世界坐标对应为：

```text
x = -16 + (ix + 0.5) × 0.5
y = -32 + (iy + 0.5) × 0.5

grid_x = 2 × (x + 16) / 64 - 1
grid_y = 2 × (y + 32) / 64 - 1
```

规划局部采样使用 `align_corners=False`，因此格心、归一化坐标与双线性插值采用同一约定。

组批后的 `img_inputs` 是七项元组；`extract_img_bev_feat()` 只把第 0 项送入图像编码器，把第 1–6 项作为相机几何参数：

| 元组位置 | 内容 | 张量维度 |
|---|---|---|
| 0 | 六路图像 | [B,6,3,256,704] |
| 1 / 2 | 静态 sensor→ego 旋转 / 平移 | [B,6,3,3] / [B,6,3] |
| 3 | 相机内参 | [B,6,3,3] |
| 4 / 5 | 图像增强 post_rot / post_trans | [B,6,3,3] / [B,6,3] |
| 6 | BDA 矩阵，当前为单位变换 | [B,3,3] |

## 二 感知前端 先切断运动捷径 再建立空间几何

### 2.1 静态标定把外参重新约束为安装关系

旧管线把每个相机曝光时刻的 ego 位姿变换到前相机时刻。这样得到的 rot/trans 不只有安装标定，还含有两个时刻之间的运动；即使图像清零，camera MLP 和 LSS 的投影分布仍可能读到车速线索。

新管线的 `PrepareMMPImageInputs.get_sensor2ego_transformation()` 只返回原始 sensor→ego 安装旋转和平移；`get_sensor_transforms()` 返回的 ego→global 矩阵固定为单位阵。与此同时，新 detector 直接维护历史特征缓存，不再调用旧的位姿 warp 或帧龄融合逻辑。网络保留的相机参数用于几何定位，不再携带已识别的跨曝光运动通道。

图像增强也与投影几何同步：缩放使用实际取整后的宽高比例，像素中心按 `(u+0.5)×scale−0.5` 变换，翻转按 `W−1−u` 计算。训练保留 resize/crop/flip 和继承的 GridMask，最终输入尺寸始终是 256×704；BDA 旋转为 0、缩放为 1、翻转关闭。

代码：[输入与标签管线](../../mmdet3d/datasets/pipelines/mmp_loading.py)、[新 detector](../../mmdet3d/models/fbbev/detectors/bev_planner_fb_mmp.py)。

### 2.2 图像编码与深度分布 给每个特征位置一个空间落点

ResNet-50 从同一份 nuImages 权重加载 318 个 backbone 条目，卷积 stage 不冻结；backbone BN 的参数和运行统计沿用冻结设置。CustomFPN 融合 stride 16 与 stride 32 特征，输出六相机共享的 256 通道图像特征。

`CM_DepthNet` 接收图像特征及 27 维相机参数描述，分别生成 80 通道 context 与 118 桶深度分布。相机参数向量由内参、图像增强、BDA 和静态外参组成。深度分支对 118 桶做 softmax，训练时使用稀疏点云投影的 one-hot 深度标签计算 BCE，权重固定为 0.5。

| 阶段 | 实际张量维度 |
|---|---|
| 归一化图像 | [B,6,3,256,704] |
| 合并相机维度送入 backbone | [6B,3,256,704] |
| ResNet stage 3 / stage 4 | [6B,1024,16,44] / [6B,2048,8,22] |
| CustomFPN 输出 | [6B,256,16,44]，还原为 [B,6,256,16,44] |
| camera MLP 输入 | [B,6,27]，进入 BN/MLP 前整理为 [6B,27] |
| 深度网络内部主特征 | [6B,512,16,44] |
| Context / Depth | [B,6,80,16,44] / [B,6,118,16,44] |
| 稀疏深度标签 | [B,6,256,704] |
| 下采样 one-hot 标签 | [B×6×16×44,118]，仅有效行参与 BCE |

标签下采样在每个 16×16 块中取最近的有效深度。它提供块级几何监督，不能被解释为块中心必然存在一条精确 LiDAR 射线。深度监督只直接训练相机深度分布；最终几何质量通过验证集 MAE、RMSE 和 AbsRel 检验。

代码：[继承的图像与 BEV 配置](../../configs/bev_next/bev_planner.py)、[CM_DepthNet](../../mmdet3d/models/fbbev/modules/depth_net.py)。

### 2.3 FB-BEV 双路径 一路投进去 一路反过来读取

**前向路径负责把有深度依据的图像特征放进 BEV。** `MMPForwardProjection.create_frustum()` 将射线设在 16×16 特征块中心，即像素坐标 `7.5+16j`。每个图像位置沿 118 个深度代表值展开，经过逆增强、内参反投影和静态外参变换，再落入 128×128 BEV。体素索引先做 floor，避免负边界附近的位置因整数截断被错误塞进第零格。

该路径复用既有 `bev_pool_v2` 编译算子，没有显式构造完整的“每个深度点 × 80 通道”大体积特征。几何坐标张量为 `[B,6,118,16,44,3]`；z∈[-5,3) m 使用一个 8 m 高度体素，最终输出 `F_fwd=[B,80,128,128]`。这个单层 z 聚合与反向路径的四个高度采样点是不同的定义。

**反向路径从 BEV 柱体出发，主动去图像中读取支持证据。** `DepthAwareBackwardProjection` 在同一物理域上布置 64×64 个 1 m 格心，每个格心设置四个高度 `[-1.5,-0.5,0.5,1.5] m`。16,384 个三维点投到六路图像，分别双线性读取 context 与深度分布，再按投影深度在相邻深度桶间插值得到权重。相机和高度两维完成归一化加权聚合后，经卷积细化、双线性上采样及可学习缩放，与前向 BEV 相加：

```text
F_bwd_coarse = Σ(camera,height) [context_sample × depth_weight]
              / (Σ(camera,height) depth_weight + 1e-6)

F_curr = F_fwd + alpha × Upsample(Conv3×3 + BN + ReLU(F_bwd_coarse))
alpha 初始值 = 0.1，训练中可学习
```

| 反投影阶段 | 张量维度 |
|---|---|
| 固定柱体点 | [64,64,4,3] |
| 六相机投影像素 / 相机深度 | [B,6,16384,2] / [B,6,16384] |
| 传给 grid_sample 的网格 | [6B,16384,1,2] |
| context 采样 / 全深度桶采样 | [6B,80,16384,1] / [6B,118,16384,1] |
| 展开后的 context / 权重 | [B,6,80,64,64,4] / [B,6,1,64,64,4] |
| 聚合后的粗 BEV | [B,80,64,64] |
| 上采样残差 / 当前融合 BEV | [B,80,128,128] / [B,80,128,128] |

反向路径不使用前景语义掩码，也不引入新的自定义 CUDA 算子；其采样与聚合由原生 PyTorch 完成。**“纯 PyTorch”描述的是新增反向路径，前向 LSS 仍使用已有 BEVPoolv2。** 深度加权是为反向采样提供几何依据，实际能补回多少有用信息需由结果衡量。

代码：[双路径投影](../../mmdet3d/models/fbbev/view_transformation/fb_mmp_projection.py)、[LSS 与 BEVPoolv2 调用](../../mmdet3d/models/fbbev/view_transformation/forward_projection/view_transformer.py)。

### 2.4 无位姿时序融合与显式二维坐标

每个 batch 槽位按序接收同一序列的连续帧。历史保存的是时序融合之前的 `F_curr`，不是递归积累后的最终 BEV。到新序列时，用当前帧复制四份填充历史；随后逐帧更新为最近四帧。训练按场景分组并拆分短序列，分组边界也会重置缓存。

五帧未对齐 BEV 直接沿通道拼接，让卷积有机会从不同时间的视觉地标和物体位置变化中学习运动。随后把归一化二维坐标拼到最终特征上，给每个格点明确的前后、左右位置标识。

| 时序与空间编码阶段 | 张量维度 |
|---|---|
| 当前 BEV / 历史缓存 | [B,80,128,128] / [B,320,128,128] |
| 五帧拼接 / 1×1 压缩 | [B,400,128,128] → [B,80,128,128] |
| CustomResNet 三个 stage | [B,160,64,64]、[B,320,32,32]、[B,640,16,16] |
| FPN_LSS 浅层与上采样深层拼接 | [B,800,64,64] |
| FPN_LSS 输出 | [B,256,128,128] |
| 拼接 x/y 坐标 | [B,258,128,128] |
| Conv3×3 + BN + ReLU + Conv1×1 | F_bev=[B,256,128,128] |

坐标为网格位置的线性归一化，不是以自车原点为中心的对称坐标。由于前向视野更长，物理 `x=0` 对应归一化 `x=-0.5`。这不会改变几何意义，但解释热图和采样位置时必须保留这一约定。

代码：[时序缓存与坐标卷积](../../mmdet3d/models/fbbev/detectors/bev_planner_fb_mmp.py)、[CustomResNet](../../mmdet3d/models/backbones/resnet.py)、[FPN_LSS](../../mmdet3d/models/necks/lss_fpn.py)。

## 三 规划后端 用候选轨迹组织视觉读取

### 3.1 32 条锚点把规划变成多种驾驶假设的迭代修正

32 条锚点由训练集 23,930 个完整未来样本聚类得到，聚类空间是六个累计位置组成的 12 维向量。在线保存其相邻位移 `anchors_32_disp=[32,6,2]`。初始化时，累计轨迹经过 MLP 编码，与每个提案独立的可学习 embedding 相加：

```text
Q0 = MLP(flatten(cumsum(anchors_32_disp))) + ProposalEmbedding
Q0: [B,32,256]
disp0: [B,32,6,2]
```

两层精修器的回归末层均零初始化，因此网络起步时的轨迹就是聚类锚点，不会被随机回归偏置立即打散。不同锚点与独立 embedding 提供初始模式差异，伪 GT 匹配推动额外模式覆盖；提案自注意力提供交流能力，但本身不保证所有模式互异。

### 3.2 每层解码器沿当前轨迹采九个点

每条提案先把位移累加成六个未来位置，再由 `headings()` 计算平滑航向。每个路点使用纵向 `[-1.5,0,+2.0] m`、横向 `[-1.5,0,+1.5] m` 的 3×3 模板，旋转到当前航向后在 BEV 上取样。

每层每个样本共进行 `32×6×9=1,728` 个采样位置的读取。这样，视觉读取被绑定到每条候选轨迹及其邻域；规划损失通过这些局部读数和卷积感受野影响 BEV。它并不直接把离线障碍物标签写进对应格点，也不能保证最终精修后的每个碰撞位置恰好被模板采中。

```mermaid
flowchart TD
    IN["ProposalLayer.forward(bev, q, disp)<br/>q [B,32,256]；disp [B,32,6,2]"]
    TRAJ["disp.cumsum(2) → headings(traj)<br/>轨迹 [B,32,6,2]；航向 [B,32,6]"]
    TEMPLATE["旋转 9 点模板并加到轨迹位置<br/>采样坐标 [B,32,6,9,2]"]
    SAMPLE["sample_bev() → bev_grid() → F.grid_sample()<br/>局部特征 [B,32,6,9,256]"]
    POINT["point(): Linear 256→64<br/>[B,32,6,9,64]"]
    STEP["flatten 9×64 → step(): Linear 576→128<br/>LayerNorm + ReLU<br/>[B,32,6,128]"]
    PATH["flatten 6×128 → path(): Linear 768→256<br/>LayerNorm + ReLU<br/>e [B,32,256]"]
    GATE["qnorm(q) 与 enorm(e)<br/>gate(): Linear 512→256 + sigmoid<br/>q = q + gate × enorm(e)"]
    ATTENTION["attn_norm() → MultiheadAttention(256,8)<br/>提案间自注意力 + 残差"]
    FFN["ffn_norm() → FFN 256→1024→256<br/>残差更新 q"]
    REG["reg(): MLP 256→256→12<br/>reshape [B,32,6,2]<br/>disp_new = disp + delta_disp"]
    OUT["返回 q_new, disp_new<br/>第二层重复读取并精修；保存各层 cumsum 轨迹"]

    IN --> TRAJ --> TEMPLATE --> SAMPLE --> POINT --> STEP --> PATH --> GATE
    IN -. "原提案 query" .-> GATE
    GATE --> ATTENTION --> FFN --> REG --> OUT
```

航向函数在每步位移小于 0.25 m 时使用 smoothstep 逐渐保持前一航向，初始航向为 x 正方向。代码先规避 `atan2(0,0)`，再平滑角度差；它稳定的是车身朝向和局部模板，不是额外的速度、加速度或曲率损失。

门控融合前，query 与局部视觉摘要分别做 LayerNorm。门值由二者拼接后经 Linear 和 sigmoid 得到，再把视觉摘要作为残差写回 query。接下来的八头注意力在 32 个提案之间交换信息，FFN 完成非线性更新，最后预测六步位移残差。两层之间没有把轨迹 detach，因此后一层的采样位置也能向前一层精修回传梯度。

代码：[ProposalLayer 与规划头](../../mmdet3d/models/fbbev/planner_head/drive_jepa_planner.py)、[航向与 BEV 采样函数](../../mmdet3d/models/fbbev/planner_head/mmp_geometry.py)。

### 3.3 安全判断和导航意图在输出端分工

两层提案解码器完全不接收 Command。最终 query 先生成两个安全 logits，分别对应 NC 与 DAC；随后才在模仿选择分支引入 Command embedding。训练时以每样本 40% 的概率把导航指令替换为第四个可学习 embedding，即 NULL_CMD。

| 输出或条件 | 张量维度 | 职责 |
|---|---|---|
| 各层 disp / traj | 每层 [B,32,6,2] | 分别为逐步位移和累计位置 |
| safety_logits | [B,32,2] | 每条提案的 NC、DAC 预测 |
| Command | [B]，值为 0/1/2 | 左、右、直行；训练内部可替换为 3 |
| Command embedding | [B,256]，广播为 [B,32,256] | 仅供模仿选择分支 |
| im_logits / score | [B,32] / [B,32] | 意图选择及与安全概率合成后的总分 |
| selected | [B,6,2] | 最终选中的一条累计轨迹 |

推理选轨的实际公式为：

```text
score_k = log_softmax(z_im)_k
          + log(sigmoid(z_NC,k) + 1e-6)
          + log(sigmoid(z_DAC,k) + 1e-6)

k* = argmax_k score_k
selected = traj_last[k*]
```

模型在 eval 模式下关闭 Command dropout，选轨不进行跨帧轨迹 warp。这里的“单次确定性选轨”仍以带四帧视觉历史的 BEV 为输入，并非只看一张当前图像。安全概率参与排序，而不是在推理时拿真实地图、未来框做硬约束过滤。

当前离线数据管线通过 GT 最后一个未来点的横向位置生成 Command：`y≥2 m` 为左转，`y≤−2 m` 为右转，其余为直行。测试管线还加载点云以生成深度评测标签。因此准确的输入边界是：**网络前向只用视觉、静态几何与 Command；现有离线评测依赖 GT 派生 Command 和点云标签。**

## 四 离线缓存 把真实几何变成规划级监督

### 4.1 四类缓存服务于不同训练职责

离线预处理只使用训练 split。它把复杂的 nuScenes 地图查询、车辆身份追踪与候选轨迹筛选提前完成，训练 worker 根据 token 读取缓存。状态和真实位姿在这里用于定义目标，不拼接到网络输入。

| 缓存 | 保存维度 | 训练用途 |
|---|---|---|
| 32 锚点与 2,048 轨迹词表 | [32,6,2]、[2048,6,2] | 锚点初始化；词表仅供离线候选筛选 |
| 真实未来车辆 OBB | [28130,32,6,5]，有效 mask [28130,32,6] | 每框为 [x,y,length,width,yaw]，供碰撞计算 |
| 道路 SDF | [28130,288,288]，磁盘 float16 | 0.25 m 网格的真实 drivable-area 距离场，读取时转 float32 |
| 伪 GT 与样本权重 | [28130,6,6,2]；mask [28130,6]；权重 [28130] | 最多六条额外轨迹、有效性、困难帧权重及地图有效标志 |

车辆缓存从当前帧已有的 `vehicle.*` 标注中按距离选择最近的最多 32 个实例，再沿同一 instance 的后续标注提取未来六步真实位置、尺寸和 yaw。它不是未来全场景所有障碍物的完整表示：行人不在该车辆集合内，当前未出现的车辆也不会自动加入。

道路缓存直接栅格化真实 `drivable_area` 多边形及其孔洞，使用 `EDT(inside)−EDT(outside)` 得到米制有符号距离：路内为正、路外为负。空图通过有效标志排除，未使用旧向量地图管线的占位线。

### 4.2 伪 GT 负责给专家轨迹之外的模式提供去向

对每个完整未来样本，从 2,048 条训练轨迹词表中筛选额外目标，不按 Command 分组或过滤。筛选条件同时约束：

- **责任碰撞与道路合规**：四圆对未来 OBB 检查碰撞，四圆读取道路 SDF；当前生成函数要求道路覆盖完整。
- **动力学可达**：逐步加速度在 [-6,4] m/s² 内，转向变化与速度构成的横向加速度近似量不超过 4.5 m/s²。
- **车道顺行**：与最近车道中心线朝向差不超过 60°；低位移步骤采用放宽规则。
- **合理进度**：专家累计距离大于 2 m 时，候选距离位于专家的 0.4–1.3 倍；否则候选不超过 3 m。
- **额外性与多样性**：与专家的逐点欧氏距离均值至少 1 m；优先保留接近专家、几何余量较好的候选，再按逐点欧氏距离均值 1.5 m 做 NMS，最多六条。

离线筛选调用 `safety_geometry(..., exempt_stopped=True)`，保留预测速度低于 0.5 m/s 的低速免责；**在线训练与多提案安全评测显式设置为 False**。因此伪 GT 代表按离线规则筛选出的额外目标，在线连续碰撞损失仍会约束这些轨迹在低速时的前方和侧方碰撞。

原始全量缓存有 83.5371% 的帧包含额外伪 GT，平均 3.85670 条/帧。道路有效域修正后，对既有缓存扫描并失效了 387 条矩形越界轨迹，涉及 193 帧，当前保留 **108,102 条，折合 3.84294 条/帧**。83.5371% 属于修正前统计，不能直接当作过滤后的覆盖率。此次没有重新生成 SDF/OBB 或重聚类。

代码：[缓存生成与筛选](../../env/preprocess/build_nuscenes_mmp_cache.py)、[既有伪 GT 边界扫描](../../env/preprocess/check_mmp_pseudo_bounds.py)。证据：[缓存门禁](../../work_dirs/fb_mmp/gates/gate3.json)、[边界过滤结果](../../work_dirs/fb_mmp/fixcheck/pseudo_bounds.json)。

### 4.3 困难帧加权让非惯性驾驶获得更强反馈

离线使用当前真实速度与角速度做恒速恒角速度外推，计算相对专家轨迹的有效未来平均位置误差 e_kin。训练集 75% 分位数为 `1.4454009118 m`：

```text
w_i = 3.0，若 e_kin >= 1.4454009118 m
w_i = 1.0，其余样本
```

刹停、起步、急转等偏离惯性外推的样本更容易获得三倍权重。这里是按误差阈值加权，不是人工事件分类。所有规划损失都乘这个权重，深度损失不乘；batch 最后按样本数平均，不除以权重之和，因此困难样本较多时，规划项的整体量级也会提高。

## 五 训练目标 用多提案几何反馈塑造 BEV

### 5.1 七项损失怎样汇合

```mermaid
flowchart TD
    TRAIN["env.train_mmp.main()<br/>network(return_loss=True, **data)"]
    FORWARD["BEVPlannerFBMMP.forward_train()<br/>extract_img_bev_feat() → planner_head.forward()"]
    LOSS["DriveJepaStylePlannerHead.loss()"]
    MASK["prefix_valid()<br/>未来 mask 取有效前缀"]
    WTA["逐层位置 L1 → detach argmin<br/>专家 WTA 位移与位置回归"]
    MATCH["排除各层专家 WTA 模式<br/>linear_sum_assignment()<br/>其余 31 模式匹配最多 6 条伪 GT"]
    IMCLS["最后一层 WTA 索引<br/>cross_entropy(im_logits)"]
    GEO["safety_geometry(last_traj, exempt_stopped=False)<br/>body_circles() → OBB 距离 / SDF 采样"]
    GEOL["全 32 模式连续几何惩罚<br/>coll 与 road"]
    SAFECLS["NC / DAC 二值标签 detach<br/>按有效性计算安全 BCE"]
    PLAN["六项规划损失 × 各自权重<br/>再乘 sample_weight，按 batch 平均"]
    DEPTH["CM_DepthNet.get_depth_loss()<br/>get_downsampled_gt_depth() → BCE × 0.5"]
    TOTAL["total = depth + plan<br/>backward() → clip_grad_norm_(35)<br/>AdamW.step() → EMA"]

    TRAIN --> FORWARD
    FORWARD --> LOSS --> MASK
    MASK --> WTA --> PLAN
    MASK --> MATCH --> PLAN
    MASK --> IMCLS --> PLAN
    MASK --> GEO
    GEO --> GEOL --> PLAN
    GEO --> SAFECLS --> PLAN
    FORWARD --> DEPTH
    PLAN --> TOTAL
    DEPTH --> TOTAL
```

| 损失项 | 权重 | 作用位置与具体机制 |
|---|---:|---|
| L_depth | 0.5 | 相机深度分布 BCE，只统计有有效稀疏深度标签的块 |
| L_im_reg | 5.0 | 两层各自选专家 WTA；位移 L1 + 0.5×累计位置 L1；层权重 0.5/1.0 |
| L_im_cls | 1.0 | 最后一层专家 WTA 索引监督 im_logits；不是用最终综合 score 的 argmax 作为标签 |
| L_distill | 1.5 | 两层均做匈牙利匹配，层权重 0.5/1.0；排除各层专家 WTA 后匹配额外伪 GT |
| L_coll | 2.0 | 仅最终层、全部 32 模式；四圆对未来 OBB 的平方 hinge |
| L_road | 1.0 | 仅最终层、全部 32 模式；四圆采样有效道路 SDF 后计算平方 hinge |
| L_safety_cls | 1.0 | 最终层全部模式的 NC/DAC BCE，按各自有效性过滤 |

模仿位置误差与位移误差均按 `2×有效步数` 归一化。匈牙利匹配在 detach 后的代价矩阵上选择对应关系，匹配完成后仍对选中的原始代价反传；每个样本按实际匹配条数取均值。伪 GT 缺失时该样本蒸馏项为零，不强行生成目标。

所有规划项只使用连续有效未来前缀。若某一步缺失，后续累计位置也不再作为有效监督。碰撞和道路惩罚先在每条提案的有效几何元素上取均值，再对 32 条提案平均；安全 BCE 按有效的模式与通道元素取均值。

### 5.2 碰撞损失用四圆保留可微的车身边界

自车长度 L=4.084 m、宽度 W=1.85 m，用四个半径 r=1.0565 m 的圆覆盖矩形轮廓。四个圆相对车身中心的纵向位置为 `[-3L/8,-L/8,L/8,3L/8]`。轨迹参考点到车身中心沿预测航向偏移 1.485793 m，与当前原生 CR/CCR 的参考点约定保持一致。

`body_circles()` 生成 `[B,K,T,4,2]` 圆心。对每个未来 OBB，把圆心变换到该框的局部坐标，计算矩形有符号距离，再减去自车圆半径得到 clearance。损失及分类阈值为：

```text
collision_penalty = relu(0.2 m - clearance)²
NC = 所有有效且未免责接触的 clearance 均 >= 0.1 m
```

| 几何量 | 当前维度 |
|---|---|
| 提案轨迹 / 平滑航向 | [B,32,6,2] / [B,32,6] |
| 自车四圆圆心 | [B,32,6,4,2] |
| 周围车辆 OBB / 有效 mask | [B,32,6,5] / [B,32,6]，这里第二维为车辆 A |
| 圆心相对 OBB 的局部位置 | [B,K,A,T,4,2]，当前为 [B,32,32,6,4,2] |
| clearance / 责任有效 mask | [B,K,A,T,4] |
| 每模式 NC、DAC、有效标志 | 各为 [B,32] |
| 每样本 coll、road | 各为 [B] |

在线碰撞仅保留后追尾免责：最近接触点位于自车后方、对方中心在车尾之后，并且相对纵向位置呈接近趋势时，该接触被排除。低速与静止不再自动免责，前方或侧方车辆重叠仍产生惩罚和避障梯度。

这里的“连续”指对位置、朝向和距离构造分段可微损失；代码仍在六个离散未来时刻计算，未实现时间连续的 swept-volume 碰撞检查。责任 mask 与阈值标签本身不反传梯度。

### 5.3 道路损失区分越出道路和越出已知地图

道路 SDF 缓存覆盖 `[-20,52)×[-36,36) m`。允许采样的格心内部矩形为：

```text
x ∈ [-19.875, 51.875]
y ∈ [-35.875, 35.875]
圆心到原点距离 <= 50 - r
```

每个圆还必须满足未来有效、地图有效。上述条件共同构成 `rmask=[B,K,T,4]`，阻止 SDF 矩形外的边缘复制值参与监督。实现仍调用 `padding_mode='border'`，但范围外值随后被掩码排除。

```text
road_penalty = relu(r + 0.2 m - SDF(circle_center))²
road_violation = 任一有效圆心的 SDF < r
road_complete = 所有有效未来步的四个圆心均落在上述已知域
```

**在已知地图内越出道路，负 SDF 继续提供惩罚；越出缓存或圆形有效域，则把该处当作未知。** 未知位置的 road loss 与梯度为零，不声称存在地图外的连续恢复力。

DAC 分类同时处理完整性：全覆盖且无违规，监督正标签；已知区域已发现违规，即使其他位置未知，也监督负标签；覆盖不完整且没有已知违规，则跳过 DAC BCE。评测的安全比例同样要求 NC、DAC 和 DAC 有效性同时成立，未知覆盖不会被算成安全提案。

代码：[在线几何与有效性](../../mmdet3d/models/fbbev/planner_head/mmp_geometry.py)、[损失汇总](../../mmdet3d/models/fbbev/planner_head/drive_jepa_planner.py)。

## 六 与原版 BEV-Planner 的核心差异

| 维度 | 既有 bev_planner.py / bev_planner_ego_query.py | 当前 bev_planner_fb_mmp.py |
|---|---|---|
| 运动输入 | 原无状态配置仍含跨曝光相机位姿；ego_query 额外使用 9 维状态 | 静态安装外参，无 Ego Status；历史不做位姿对齐、不输入帧龄 |
| 图像与空间几何 | 原像素中心约定；对称 ±51.2 m，0.8 m/格 | Pillow 修正与块中心射线；前移 64×64 m 视野，0.5 m/格 |
| 视图转换 | 前向 LSS | 前向 LSS + 深度感知反向柱体采样 |
| 深度训练 | 既有基线关闭深度监督 | 深度 BCE 权重锁定 0.5 |
| 时序与位置 | 既有历史融合与无显式坐标的规划特征 | 当前＋四帧 detached 历史，400→80；最终追加 x/y 坐标卷积 |
| 规划读取 | 单 query 对 16,384 格做全局 cross-attention，输出三指令轨迹 | 32 条锚点，两层沿轨迹九点局部读取和残差精修 |
| Command | 进入原规划 query 的条件化过程 | 只进入模仿选轨头，训练期 40% NULL_CMD |
| 训练目标 | 主要为专家轨迹位移 L1 | 专家 WTA、伪 GT 匹配、在线安全几何、安全分类与困难帧加权 |
| 语义监督头 | 未启用相应 BEV 语义头 | 同样不启用；未来框和地图只在规划监督中提供约束 |
| 科学验收 | 旧模型主指标与输入消融 | 深度、主指标＋进度＋切片、多提案质量、Blind＋归因、冻结探针 |

当前实现借鉴的是提案驱动的多模态规划组织方式。名称中的 Drive-JEPA 风格不表示复现其完整系统；此配置没有额外的 JEPA 潜空间预测目标，也没有新增 teacher/student 表征训练路径。

## 七 训练配置与科学验收闭环

### 7.1 固定训练预算与停止条件

| 项目 | 当前执行定义 |
|---|---|
| 数据 | nuScenes train 700 场景、28,130 帧；val 150 场景、6,019 帧 |
| 主指标样本 | val 中具有完整 3 s 未来的 5,119 帧 |
| 正式训练 | 四卡×每卡 8，无梯度累积；seed=0；FP32/TF32 |
| 预算 | 28,130 // 32 = 879 updates/名义 epoch；12 epoch，共 10,548 updates |
| 初始化 | 仅加载同一 nuImages backbone 的 318 项；其余模块新初始化 |
| 优化器 | AdamW；backbone LR=1e-5，其余 LR=1e-4；weight decay=0.01 |
| 学习率 | 500 步线性 warmup，起始为 1/3；cosine 衰减至约 0.001 倍 |
| 梯度 | 全局 L2 norm 裁剪至 35；缺失梯度或非有限值停止 |
| EMA | 从初始化连续更新，decay=0.9990×(1−exp(−(10560+step)/2000)) |
| checkpoint | 每 879 步保存 raw 与 EMA，最终选择 iter_10548_ema.pth |

12 epoch 是既定迭代预算的名称。训练使用无限场景分组采样器，不代表每个名义 epoch 都严格无重复遍历全部帧。每卡的时序槽位保持组内顺序，以维持历史语义。

从第 3,516 步开始，每次比较最近两个 100-step 窗口：若后一个窗口的碰撞损失下降，同时该窗口预测累计距离之和低于 GT 的 60%，立即停止。这是训练过程中的停车退化监控；完整验证还会检查移动和静止子集。失败后自动流程停止，不自动恢复训练或重置 EMA。

代码：[训练入口](../../env/train_mmp.py)。

### 7.2 四层递进验收

**第一层，检查深度几何是否立住。** 在完整验证集上，对预测深度分布取 118 桶期望值，与 16×16 块内最近有效稀疏深度比较，汇总 MAE、RMSE、AbsRel 和有效块计数。这里报告的是该块级协议下的深度误差。

**第二层，把驾驶表现和行驶进度绑定。** 在 5,119 个完整未来样本上报告 1/2/3 s 及平均 L2、原生 CR/CCR、PDMS3 proxy。同步计算总预测距离/总 GT 距离，按 GT 三秒累计距离是否大于 2 m 划分移动和静止子集；移动组报告距离比分布，静止组报告预测累计距离和终点位移。多模态质量报告 minADE、minFDE、32 提案安全比例与道路覆盖完整比例。

四个固定危险切片允许重叠，汇总时同时保存交集计数：

| 切片 | 当前代码中的定义 |
|---|---|
| 高非惯性误差 | e_kin ≥ train q75，即 1.4454009118 m |
| 转弯 | GT 三秒终点 abs(y) ≥ 2 m |
| 跟车或减速 | 初速 >2 m/s，且满足以下任一条件：最后两步平均速度比初速低至少 2 m/s；或前方 x∈[0,30]、abs(y)≤3.5 m 有车辆，且该平均速度比初速低至少 0.5 m/s |
| 接近道路边缘 | 有效地图中，任一 GT 车身中心在规定已知域内且 SDF≤2.5 m |

PDMS3 是本仓库未校准的三秒开环 proxy，不等于官方 PDMS。32 提案安全比例使用当前在线规则，即低速不免责、未知道路不计安全，分母固定为每帧 32 条。原生 CR/CCR 与训练几何损失采用各自定义，二者不能互换。

**第三层，用配对干预检验视觉依赖。** `normal`、归一化后全零的 `image_zero`、跨场景的 `image_shuffle` 分别维护独立历史；`bev_blind` 将最终 F_bev 清零后直接送入规划头。四组保持目标帧的 Command 与标定一致，shuffle 的来源按 token 固定。归因在既定 24 帧上计算每个未来 x/y 输出对 F_bev 的 Input×Grad 通道 L2 幅值，再跨六个路点平均；保留原始幅值和固定色标，并比较 Top-5% 格点删除与五次随机 5% 删除的轨迹变化。128×128 网格的 5% 向上取整为 820 个格点。

这些干预能够检查模型对视觉特征的依赖。零图与 shuffle 分支同时改变历史画面，最终 BEV 也包含历史信息，因此不能单靠它们把依赖全部归因于当前一帧。

**第四层，冻结主干，只训练一个最小语义读出器。** `bev_linear_probe.py` 对 Final EMA 和同结构未训练初始化各训练一组探针：主模型始终 `eval()`、`requires_grad=False`，特征提取使用 `no_grad()`，只优化 `Conv2d(256,2,1)` 的 514 个参数。两组探针同 seed 初始化，Adam LR=1e-3，完整训练集遍历两 epoch，再在 6,019 帧验证集上累计交并比。

| 探针阶段 | 维度或定义 |
|---|---|
| 冻结输入特征 | [8,256,128,128] |
| 1×1 卷积 logits | [8,2,128,128] |
| 监督标签 | [8,2,128,128]，车辆占据、可行驶区域两个独立二值通道 |
| 车辆标签 | 当前帧全部原始 vehicle.* OBB 的地面投影，按 BEV 格心判断占据 |
| 道路标签 | 现有真实 SDF 在 0.5 m BEV 格心双线性采样后判断 >0 |
| 有效性 | [8,2]，屏蔽补齐槽位；道路通道额外屏蔽无地图样本 |
| 损失与指标 | masked BCE；logit>0 判正，汇总 vehicle IoU 与 drivable IoU |

探针使用八个连续场景槽位，训练、验证开始时重置历史；每轮断言全部目标帧恰好计入一次。训练后再次检查主模型参数和 buffer 未被更新。它测量的是语义能否从最终 BEV 被线性读出，不等于主模型已经获得闭环驾驶能力；初始对照也保留 nuImages 预训练信息。

代码：[配对推理与深度统计](../../env/evaluation/mmp_inference.py)、[评分与切片](../../env/evaluation/mmp_score.py)、[归因与删除对照](../../env/evaluation/mmp_attribution.py)、[冻结线性探针](../../env/evaluation/bev_linear_probe.py)。

### 7.3 自动验收函数调用

```mermaid
flowchart TD
    RUN["run_mmp_step5.main()"]
    TRAIN["env/train_mmp.py main()<br/>四卡训练 10,548 updates"]
    CP["检查 iter_10548_ema.pth"]
    INFER["mmp_inference.main() × 4<br/>按场景分片，四组配对轨迹与深度统计"]
    SCORE["mmp_score.main() × 4<br/>原生指标、进度、切片、提案安全"]
    AGG["mmp_score.main(--aggregate)<br/>检查 6,019 / 5,119 帧完整性"]
    ATTR["mmp_attribution.main()<br/>24 帧归因与删除对照"]
    TARGET["bev_linear_probe.make_targets()<br/>当前车辆标注 + 既有 SDF"]
    FINAL["bev_linear_probe.main(model=final)<br/>冻结 Final EMA，仅训探针两 epoch"]
    INITIAL["bev_linear_probe.main(model=initial)<br/>冻结同初始化，仅训探针两 epoch"]
    REPORT["mmp_report.main()<br/>核对产物并汇总实测结果"]
    DONE["pipeline_status: complete"]
    FAIL["任一阶段错误 → pipeline_status: failed<br/>停止推进，不自动重训"]

    RUN --> TRAIN --> CP --> INFER --> SCORE --> AGG
    AGG --> ATTR
    AGG --> TARGET
    ATTR --> FINAL
    ATTR --> INITIAL
    TARGET --> FINAL
    TARGET --> INITIAL
    FINAL --> REPORT
    INITIAL --> REPORT
    REPORT --> DONE
    RUN -. "统一异常处理" .-> FAIL
```

这条调用链已写入代码。归因与探针标签准备并行完成后，Final/Initial 两组探针并行执行。自动汇总器写入既有实验报告的 Step 5 结果段；本设计详解单独说明架构和协议，不将流程存在视为验收成功。

## 八 已有证据与结论边界

### 8.1 为什么进行这组改造

旧基线 Phase 0 已在固定场景中隔离出相机几何运动通道：静止与高速两帧在零图下的 BEV L2 差为 1,839.336；固定 LSS 外参后降至 124.921，再同时固定 camera MLP 外参后变为 0。真实四样本、24 相机的增强审计发现约 0.7–1.25 px 像素中心偏差；独立 Pillow 坐标斜坡测试中，修正矩阵残差小于 0.00777 px。这些是当前静态标定与像素几何设计的直接依据。

旧单头无状态模型在两次初始化 train-mode 测量中，backbone 规划梯度 L2 为 0.08130 / 0.12021；新模型初版门禁第 100 步测得 3.436255。数值说明所测运行中的规划梯度量级不同，但 batch、训练阶段、损失组成均不同，不能把约 30–40 倍的比值当作单一模块改善或语义涌现的受控因果证据。

证据：[旧管线运动通道诊断](BEVPLANNER_ABLATION.md)、[Phase 0 深度审计](../../work_dirs/phase0/depth_audit.json)、[几何与 Pillow 单测](../../work_dirs/phase0/loss_tests.json)。

### 8.2 门禁与定点修复验证

| 检查 | 已保存结果 | 证据范围 |
|---|---|---|
| 门禁 1 | scene-0797 的 3805/3831 两帧，零图 BEV、选轨、全部提案、得分最大差均为 0 | 初始化模型、相同 Command 的指定场景检查 |
| 门禁 2 | 格心 (30.25,5.25) 的 LSS 峰值 [74,92]；格心采样 1，边界采样 0.25 | 解析几何与格址检查，反投影上采样测试隔离学习卷积 |
| 门禁 3 | 23,930 个完整未来样本聚类；28,130 帧缓存完成；五张叠图检查通过 | 原始缓存结果，后续边界过滤另计 |
| 门禁 4 | 单卡 8 样本×2 步，梯度存在且有限；峰值 allocated 21,367.34 MiB | 初版短步工程验证 |
| 门禁 5 | 四卡×8，共 100 步，无 OOM、梯度有限；第 11–99 步均值 0.588708 s | 初版压测，depth 当时为 0.2 |
| 修复后几何单测 | CPU/PPU 均通过；未知道路 loss/梯度为 0；静止前方/侧方碰撞 loss 约 0.421613/0.226131，避障梯度方向正确；纯后追尾免责 | 验证道路掩码与在线责任规则 |
| 修复后整网检查 | 单卡 8 样本×2 步通过，梯度有限；depth=0.5；峰值 allocated 20,019.99 MiB | 未重跑五门禁或权重校准，不代表正式指标 |

门禁 5 在 depth=0.2 时测得共享视觉梯度比 R=0.0403173；按固定规则将深度权重一次调整为 0.5 并锁定，没有再次测量并证明 R 已落入目标区间。安全规则修正后保持该权重，避免重新选择超参。

证据：[五门禁](../../work_dirs/fb_mmp/gates/)、[修复后几何](../../work_dirs/fb_mmp/fixcheck/geometry.json)、[修复后整网两步](../../work_dirs/fb_mmp/fixcheck/network/result.json)、[正式训练快照](../../work_dirs/fb_mmp/step5_fixed/provenance/snapshot.json)。

### 8.3 正式结果的适用范围

修复前训练在第 3,780 步主动停止，不用于正式验收；修复后从同一 nuImages 初始化重新训练，输出目录为 `work_dirs/fb_mmp/step5_fixed/train`，验收目录为 `eval_results/fb_mmp/step5_fixed`。训练快照 commit 为 `5d35e8ac89c1123fc2c432f02491158365551de1`，完整服务器源码 tar SHA256 为 `b55963230e68256a2be082da66a95106c91a001c614d3cc65dd665e0bfb8c414`。当前评分代码另包含 `d53d4c8` 的标签管线修正。

已有记录确认修复后训练启动，但尚无本报告核实的完整 Final EMA、四合一验收或探针结果。正式结论需要同时呈现几何误差、驾驶指标与进度、视觉干预反应以及两组冻结探针 IoU，且保留单种子、日志回放、GT 派生 Command 和有限几何缓存覆盖的边界。
