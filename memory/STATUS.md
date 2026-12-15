# DirectE2E 当前状态

最后更新：2026-12-15。训练和视觉推理使用项目服务器及原厂 PPU。单阶段 EPDMS 用 CPU 评测。

## NAVSIM V5-C 场景隐空间与地面高度门控

配置 `configs/e2e/navsim_v5c_latent.json`，证据根目录 `work_dirs/e2e/navsim_v5c_latent/`。
V5-B 完整缓存只读，无新增提取。缓存核验记录 SHA256 为
`d671baea910d904bcede5b820069d34003c5eb80fd1cf3ae1938f40e5df2a503`。
本地与服务器 V5-B 绑定的 38 个文件均与部署清单匹配。V4 第 8 轮 EMA 的 227 个参数张量、
6 个缓冲区逐项一致，双学习率 A/B 各 101/205 个参数张量。

服务器 CPU 28/28 通过。非零读出切换命令时 64 条候选与三项安全 logits 完全一致，
模仿 logits 最大变化 0.018172。30 m 路面查询在壳深 30、26、15、10、80 m 时
g_hit 依次为 1、0.905955、0.249352、0.084658、1.99e−7。15 m 的 p_occ 与 g_occ
为 0.791391 和 0.594056，10 m 的 g_occ 为 0.842256。立体障碍层随机查询与 V5-B
外观及状态逐元素一致。物理 4–7 共 128 个真实 val 样本，初始权重和非零读出两次
对照，32 帧与 8 帧的选中索引、位姿、候选、两组 logits 和总分均零差。验证峰值 5.561 GiB/卡。
在线教师依赖、18,179 帧验证对照和 12,146 帧测试索引通过只读核对，见
`units.json`、`val_probe.json`、`eval_inputs.json`。

Stage 2 已跑满 100 步，16/17 通过。物理 4–7，4×8 DDP，每卡 800 个不同样本，
3,200 个训练索引逐卡逐步与 V5-B 门禁一致。共 10,609,308 个可训练参数。双 TF32、确定性、
设备节点及 UUID 复核通过，采样前后向重复位级一致，未发现 NaN/Inf。单卡峰值 allocated
6.780 GiB、reserved 7.066 GiB。四卡循环各耗时 142.755、142.277、142.278、142.276 秒，
含启动和判定的门禁墙钟 238.60 秒。与 V5-B 第 10 轮并行，不作独占吞吐估算。
第 20–100 步裁剪前 A/B 梯度比最小、中位、最大 0.206353、0.316518、0.502824，越界 0 步。
100 步编码器、采样器、五处全局注意力、双教师投影的梯度范数最小值依次为
18.454、42.515、7.544、43.779。末步盲驾最大单轴差依次为 4.538、5.020、9.638、7.711 m，
最大平面距离 5.371、5.808、9.736、7.711 m。

| 原始损失 | 1–20 | 21–40 | 41–60 | 61–80 | 81–100 | 首末变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rec | 35.908984 | 24.438001 | 19.443231 | 17.041712 | 16.494837 | −54.06% |
| road | 0.189461 | 0.212950 | 0.215054 | 0.207456 | 0.153677 | −18.89% |
| veh | 0.161369 | 0.212483 | 0.216292 | 0.217982 | 0.191431 | +18.63% |
| smooth | 0.790442 | 0.818763 | 0.304185 | 0.272422 | 0.233180 | −70.50% |
| scorer | 7.103275 | 7.066386 | 6.331177 | 5.874007 | 5.547521 | −21.90% |

五项均未出现连续三次环比上升超过 2%。加权总损失首末窗口 50.283634 → 29.249860。
唯一失败项是 veh 末窗超过首窗 ×1.05 的上限 0.169438。末窗环比回落 12.18%，
低于同批 V5-B 末窗 0.198628，仍未达到自身首末门槛。未调整模型、阈值或样本顺序。
服务器复算判定、67 项 release 绑定与 17 项 TensorBoard 逐步标量均一致。
`gate/summary.json` 的 SHA256 为 `2be481707e630e7c6556dba57e4d532934a85c7cd0a8f6a3bed3306c015aa440`。
用户审计后特批 `261a725` 的 `veh_stable`，允许 Stage 3。冷启动是用户给出的解释，
尚未单独验证因果。原始门禁仍为 `passed=false`，保留退出码和所有证据。
V5-B 已退出。V5-C 启动时以 `waiver.json` 绑定门禁与部署版本，`full` 从 V4 重新初始化，
12 轮后串行执行最佳轮 navtest 和 64 候选 Oracle。进程、锁、设备与事件文件见工作目录
的 `pipeline.pid`、`stage`、`devices.log`、`train/rank_*.json` 和 `train/tb/`。
尚无 V5-C 的 EP、DAC、DDC 或 PDMS 成绩。

## NAVSIM V5-B 视角壳查询

配置 `configs/e2e/navsim_v5b_shell.json`，证据在 `work_dirs/e2e/navsim_v5b_shell/`。
服务器两份教师及 V4 第 8 轮 checkpoint 哈希匹配。原始 1,192 个日志对照 SQLite 与 manifests_v3，
103,288 帧当前时刻 lidar2ego 全为单位矩阵，826,304 组相机路径、内外参与畸变一致。
每帧七项数组共 5,645,600 字节，全量净载荷 543.075 GiB。DINOv3 每卡 32 张一起编码，
Depth Pro 2-S 独立单图，原图底部补 8 行，末块编码特征取自重组和 DPT 之前的 68×120×384。
PPU 上 TF32 稠密矩阵乘法曾使常数图偏差达 2.44e−4，已改成按固定交集矩阵非零项整数面积加权后归一化。

按用户最新要求只做 PyTorch。最终 CPU 回归 23/23 通过，38 个绑定文件与本地一致。
一帧真实输入在线与落盘七项零差，热启规划输出逐元素一致。非零随机控制和几何读出下，
切换命令时 64 条候选和三项安全 logits 零差，模仿 logits 最大差 0.026532。
先前扩展到真实帧的 ONNX 候选最大误差 1.349e−4，未通过原阈值，已从当前交付和门禁范围移除。
旧版 V4 验证表一帧用于 64 候选评分接口检查，选中项与独立官方入口七项最大差 2.68e−8。
该检查不代表 V5-B 的规划成绩。

门禁缓存四卡完成。3,200 个不同训练样本共 16.825 GiB 净载荷，逐帧 SHA256 与回读通过。
最大分片生成时间 462.91 秒，含进程启动和复核的实际墙钟约 489 秒。每卡峰值 2.573 GiB，
常数图面积投影误差为 0，逐卡抽取首批首帧在线与落盘七项零差。有效数均值 2,376.11，
范围 1,874–3,291。另以 40 帧重算 97,226 个有效坐标，掩码零差，量化前回投最大误差
1.36e−12 px，FP16 单轴最大误差 0.06189 m。单帧 4,608 个查询点两高度与独立 NumPy
计算相比，三态及可见性、外观聚合最大误差 1.22e−6、7.84e−6。证据为
`cache/gate_train.json`、`geometry_recheck.json`、`shell_recheck.json`。

Stage 2 门禁通过。物理 PPU 4–7 各 800 个不同样本，4×8 DDP 完成 100 步，训练循环耗时
55.65 秒。每卡峰值 allocated 5.319 GiB，未出现 NaN、Inf 或越界。TF32 两项开启，
确定性采样前后向逐卡重复位级一致。V4 第 8 轮 EMA 载入 227 个参数张量与 6 个缓冲区。
A、B 组各 38、205 个参数张量，第 20–100 步裁剪前梯度比最小、中位、最大值为
0.14650、0.32894、0.56704，越界 0 步。100 步内采样器、全局交叉注意力、双教师投影
梯度范数最小值分别为 43.685、8.631、33.348。末步屏蔽全局掩码和深度壳后，
物理 4–7 的选中轨迹最大绝对坐标差分别为 8.896、9.338、13.762、5.459 m。

| 原始损失 | 步 1–20 | 21–40 | 41–60 | 61–80 | 81–100 | 首末变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rec | 25.78498 | 21.72808 | 18.92884 | 16.71753 | 16.36766 | −36.52% |
| road | 0.22641 | 0.24201 | 0.22530 | 0.22253 | 0.18868 | −16.66% |
| veh | 0.20904 | 0.22323 | 0.21704 | 0.21305 | 0.19863 | −4.98% |
| smooth | 0.98526 | 0.60503 | 0.27279 | 0.20983 | 0.17673 | −82.06% |
| scorer | 8.33689 | 7.94276 | 6.95467 | 6.09558 | 5.64767 | −32.26% |

各项均无连续三次环比上涨超过 2%。加权总损失首末窗口 43.23671 → 29.89960。
服务器 `require_gate` 只读复核通过，TensorBoard 的 16 项逐步标量与
`gate/iterations.jsonl` 一致。`gate/summary.json` 的 SHA256 为
`df0d24a02c2756455584c6142b19d60d3f950ee56b8d28008db62be106188d8d`。
门禁仅验证训练链路与视觉依赖。门禁快照 `4df356e`，Stage 3 调度与 I/O 提交 `0e91e01`。
`stage3.json` 绑定两个版本和 38 项来源，门禁记录和原始 3,200 帧不变。CPU 针对性回归 7/7，
新写入途径与门禁 NPZ 字节一致，V4 验证对照和 navtest 元数据分别核对 18,179 和 12,146 帧。

在 256 帧门禁样本上，直接增大验证批量会改变选轨。物理 4 的热启样本最大坐标差 6.701 m。
单独为验证复制 EMA，13 处线性投影保留 8 帧矩阵形状后，每卡 32、64 帧在原始热启和非零读出
两套权重下重复三次，选中索引、轨迹、全部候选和 logits、总分均与 8 帧零差。选择每卡 64 帧，
最慢卡处理 64 帧的中位时间由 0.2911 秒降至 0.2356 秒。证据为 `val_probe.json`。

新缓存压测 160 帧，预热后计时 23.18 秒，含初始化、逐进程回放及退出共 84.86 秒。
以下为 `cache/benchmark.json` 的实测值，内核忙碌率按同一物理卡的活动区间并集取四卡平均。
显存为该档活跃进程的 allocated 峰值之和。所有档位共用已预热的 16 个生产进程。

| 每卡进程 | 帧数 | 四卡帧/秒 | CPU 核 | 内核忙碌率 | 单卡显存 GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 6.106 | 5.52 | 55.54% | 2.573 |
| 2 | 32 | 7.982 | 9.91 | 69.13% | 5.146 |
| 3 | 48 | 8.636 | 13.99 | 73.93% | 7.719 |
| 4 | 64 | 8.944 | 17.87 | 75.78% | 10.291 |

Stage 3 已补齐缓存。服务器 `cache/verified.json` 核验 103,288 帧，含复用的 3,200 帧门禁
和 160 帧压测，NPZ 合计 583,303,486,800 字节。全量构建与核验均退出 0。
按用户要求于北京时间 22:55:55 结束训练，末条日志为第 10 轮累计第 25,080 步。
已完成 9 轮验证，末次 PDMS 0.865385，最佳为第 7 轮 0.867149。
服务器保留第 7 轮 `best.ckpt` 和第 9 轮 `last.ckpt`，未启动验收。

## NAVSIM V5-A 八摄

2026-12-15 实现 `930a615`，配置 `configs/e2e/navsim_v5a_ego3d.json`。
当前帧八摄严格按 F0、L0、L1、L2、R0、R1、R2、B0。旧错误六摄的本地及服务器运行产物、
门禁和 TensorBoard 索引已删除。服务器与本地证据根目录 `work_dirs/e2e/navsim_v5a_ego3d/eight_cam/`。
冻结 DINOv3 ViT-S/16 与 Depth Pro 2-S。100 帧随机 train 样本每帧 3,584 格，
有效数 2,041–3,005，均值 2,429.06。94 帧含 80–150 m 的 1,450 个点，前三向为 81 帧、721 个。
最大反投影回投误差 9.66e−13 px，落盘单轴量化误差最大 0.06235 m。回投自洽不证明远处车辆测距准确。

从 V4 第 8 轮 EMA 严格载入保留参数，沿用 64 锚、三层精修、双块评分和五项规划损失。
五处交叉注意力将 8 个头分别对应 8 个路点，位置截断梯度，Q/K 每头 14/12/6 通道。
局部九点从 BEV 双线性采样改为在原查询位置以四个有效近邻按平面距离平方加 0.01 的倒数插值，
无最大半径或高度差限制。生成器保留连续插值梯度。两个版本的评分入口均对末层位姿断梯度。
服务器复核 V4 与 V5-A 绑定清单分别 35/35 和 20/20 匹配，共有 11 项哈希相同。
V5-A 初始化从 V4 逐张量继承 227 个参数张量和 6 个缓冲区，另有 4 个新投影参数张量。
最佳 EMA 中 227 个继承参数张量均已改变，6 个缓冲区不变。单帧缓存、受控自车状态下，
同模式切换命令时最佳 EMA 候选与安全 logits 零差。10 项 CPU 回归通过，含标准域
ONNX opset 18 固定输入规划图检查，未验目标端运行时。

物理 4–7 逐 rank UUID 及节点核验通过。seed 0、4×8、FP32，100 个真实 train 缓存样本重复打乱，
100 步 DDP 门禁退出 0。175 个模块无旧视觉编码器，全程有限，四卡峰值均为 3.004819 GiB。
第 20–100 步视觉投影及五处 cross 参数的合并梯度范数除其余规划参数梯度范数，
最小/中位/最大为 0.116006/0.201278/0.398166。第 100 步各卡掩蔽前后选中轨迹最大位置差
3.764–7.760 m。14 项 TensorBoard 训练标量各有 100 点。证据 `gate/{summary.json,iterations.jsonl,modules.json,tb/}`。
该门禁验证通路和优化稳定性，未验证泛化或 PDMS 收益。

全量八摄缓存已退出 0。train 85,109 帧、val 18,179 帧，逐行索引、token 唯一性及正有效数已核对，
每帧有效数均值分别 2,426.76 和 2,534.34。4 个训练 rank 实测物理节点和 UUID 仅对应 4–7。
训练核心与配置为 `930a615`。每轮全 val 评 EMA，第 9 轮略高于第 8 轮，未触发单轮例外，
也未连续三次下降。服务器 `train/completed.json` 确认 12 轮、31,920 步，按轮数上限结束。
最佳第 7 轮 EMA（18,620 步）保存在服务器 `train/best.ckpt`，SHA256
`ce9e61b68dd4331c8c443906005de952f57bf0c5dc045f2cf7111026d4e12302`。
用户指定的[第 7 轮与 V4 验证对照](../reports/NAVSIM_DIRECTE2E_EXPERIMENTS.md#122-第-7-轮与-v4-验证最佳轮的逐帧对比)
全量 18,179 帧配对，PDMS 0.872031 对 0.894606，差 −2.258 个百分点，95% 区间 [−2.696,−1.818]。
净增 324 个零分帧，5 至 <10 m/s 占其中 203 个。≥12 m/s 与前车 >70 m 分差区间均跨零。
完整 val 同 token 复核 V4 PDMS 0.894606，
10 条官方抽查最大误差 2.46e−8。高速 294 帧，远距前车 142 帧（自车正前、横向中心绝对值 ≤2 m
走廊内最近车辆中心 x >70 m）。已验证早停计数边界，见 `val_audit.json`。

训练和测试验收均退出 0。已核对最佳权重与测试身份，取回完成记录、验证曲线及
[navtest 汇总](../eval_results/e2e/navsim_v5a_ego3d/eight_cam/navtest/summary.json)。
同 12,146 帧、136 个日志，V5-A 第 7 轮对 V4 第 8 轮默认选轨，v1.1 PDMS
0.879548 对 0.900395，差 −2.085 个百分点，按日志配对 95% 区间 [−2.910,−1.274]。
v2 单阶段 EPDMS 0.869055 对 0.893201，差 −2.415 个百分点，区间 [−3.275,−1.609]。
测试集 ≥12 m/s 的 307 帧两项差值区间均低于零，前车 >70 m 的 105 帧均跨零。
V5-A 移除前车及邻道框内有效 token 的命中帧分别为 4,306 和 6,376，PDMS 差区间均跨零。
验证仅保留选中轨迹，无法直接按 V4 同口径拆解候选上限和错选。此次代码核查未重跑正式评测。

## nuScenes 上的 V4 迁移

`configs/e2e/nuscenes_v4_kinematic.json` 以 NAVSIM V4 第 8 轮 EMA 直接推理，
保留 64 候选、4 秒生成与默认选轨，按 nuScenes 传感器位移评前 3 秒。
32 帧 NAVSIM 复核候选坐标、航向和选轨零差。nuScenes val 6,019 帧全部推理，
完整 5,119 帧上 Avg L2 0.603702 m，原生平均 CR / CCR 为 0.266979% / 0.716286%。
因 Avg L2 ≥0.4 m，按用户指示用 `configs/e2e/nuscenes_v4_finetune.json` 微调 3 轮。
物理 4–7，两步预检与正式前两步六项损失及梯度范数一致。23,930 帧训练、2,244 步及 EMA 更新完成，
末轮 EMA 复测 6,019 帧。完整帧的 1/2/3 秒 L2 为 0.176744 / 0.351679 / 0.610180 m，
**Avg L2 0.379534 m**，相对直推降低 37.13%。原生平均 CR / CCR 为 0.156281% / 0.332096%。
场景配对重采样 95% 区间中 L2 与 CCR 的变化均低于零，CR 的变化区间含零。
两次推理、训练和原生评分均退出 0。取回两组四分片、逐帧评分和训练日志，L2 与选轨已独立复核。
服务器末轮权重为 `work_dirs/e2e/nuscenes_v4_kinematic/train/epoch_3.pth`，SHA256
`c10b146102319f75eab10713a97cca8d9ac884863fa99212ceb16c4818ec773d`。
本地对照 `eval_results/e2e/nuscenes_v4_kinematic/paired.json`。
见 [评测与边界](../reports/NAVSIM_DIRECTE2E_EXPERIMENTS.md#11-navsim-v4-迁移到-nuscenes-的开环评测)
和 [复跑说明](../env/README.md#nuscenes-上的-navsim-v4-迁移)。

续训已于 2026-12-14 早停。恢复第 3 轮 raw、AdamW 和 EMA，新增 2,244 步，累计 4,488 步。
补测第 1、2 轮后，按同一训练子集校准 BN、默认选轨和完整 5,119 帧统计，
第 1–6 轮 Avg L2 依次为 0.387603、0.381673、**0.379534**、0.382806、0.384224、0.385465 m。
最低仍为原第 3 轮 EMA。后续三轮训练损失下降、验证误差回升，按场景配对的差值区间均含零。
新增各轮只复算开环轨迹误差，未重算 CR/CCR。服务器工作目录下 `continued/completed.json`
记录停止原因，`early/` 是前两轮校准副本。[逐轮数据](../eval_results/e2e/nuscenes_v4_kinematic/continued/curve.json)。

## 交互验证推理与回放

[NAVSIM 页面](http://127.0.0.1:18761/?dataset=NAVSIM) 已接入完整训练的 V2-A、Base、Depth、
Depth + Listwise v1、V3-A 和 V4，原 nuScenes 五个配置及四条记录保留。
支持 navtrain val 单日志或全部 214 个日志（18,179 帧）。已核对 145,432 个相机路径引用、
57 份 checkpoint 的 113 个权重选项及其训练元数据。可切换 EMA/raw 与历史轮次。
Listwise 使用第 5 轮 EMA 和原 Depth 第 8 轮冻结候选。V3-A 与 V4 的验证最佳轮均为第 8 轮。
V2-A、Base 和 Depth 的质量头与模仿头均复用生成器末层 query。第三层沿第二层轨迹每个路点采样 12 个 BEV 特征，
再融合全局 BEV 注意力和自车状态；所得 query 同时驱动末次轨迹修正和两个评分头。V2-A 预测五项质量，Base 和 Depth 多一项顺行合规。
Depth + Listwise v1 固定 Depth 生成器和 BEV，只训练读取末层位姿与 BEV 的独立评分器。
V3-A 与 V4 的独立评分器重新读取时序 BEV，按候选位姿预测道路、碰撞和前瞻三项安全分，
评分损失通过 BEV 更新共享视觉编码，输入的末层位姿在评分入口截断梯度。
V3-A 三层精修逐步位移与航向。V4 三层精修加速度与归一化曲率，初始锚点和每层均从实测纵向速度积分，
8 步位姿供评分与最终输出，20 步位姿供训练时道路势能和道路合规标签。
上述各版的导航指令均只进入模仿分支。

日志 0038 有六个版本的 8 帧回放，另有 V4 第 12 轮 EMA。每帧显示八相机、地图、目标、
4 秒专家和模型轨迹、64 条候选、伪 GT、分项概率及固定选轨的两轴 BEV 归因。
这 8 帧上，V3-A 第 8 轮、V4 第 8 和 12 轮的候选坐标、航向、选轨及选中分项概率均与原验证数据一致，
Listwise 选轨 8/8 一致。日志 0118 另测 V3-A 第 1 轮 raw 的短批、归因补算和离线 HTML。
本地与服务器各 9 项回归通过。浏览器逐条检查 7 份记录，共解码 448 个相机画面，
切换模型、历史记录、逐帧播放、缩放及调试 JSON 的双轴逐格最大值均通过。
验收只跑了小样本，未从页面重跑全量推理或官方评分。
核对记录在 `work_dirs/val_replay/navsim_compat/` 的 `metadata.json`、`val_logs.json`、
`verified_batch.json`、`verified_v4_epoch8.json` 及本机 `browser.json`、`offline.json`。
服务与导出命令见 [env](../env/README.md#验证集推理与交互回放)。

## NAVSIM v2 双阶段 navhard_two_stage

四组冻结 Ep8 EMA 均已完成，结果见 [双阶段报告](../eval_results/e2e/navsim_navhard_two_stage/REPORT.md)。
本地与服务器同路径 `eval_results/e2e/navsim_navhard_two_stage/` 的 `summary.json`、`summary.csv`、
`paired_bootstrap.csv`、`stage2_offsets.csv`、逐帧与逐链 CSV、轨迹和核验记录已同步并复算。
官方 v2.2 三包共 38,537,174,373 字节，已验 SHA256。解压图像、独立 metric cache 和分块保留在服务器该目录。
共 76 份日志、225 对原始帧和 2,731 对合成帧，9,000 张原始及 109,240 张合成图像。四帧八相机、
256×704、历史 BEV 对齐、当前速度和加速度及命令沿用 navtest 管线。物理卡 4–7 经 device_guard 校验，
FP32、确定性 TF32、无 AMP。V4 和 V3-A 取默认 w_prog=0、w_im=0.10，V2-A 与 Base 取 expected_pdms。
未重训或根据测试选参。NAVSIM `0a380a9` 使用 `run_pdm_score.py` 配 `train_test_split=navhard_two_stage`，
两阶段均用反应式 IDM。32 帧 Smoke 的 Agent 和提交评分入口最大绝对差 2.22e-16。四组各 5,912/5,912
有效，CPU 官方评分、权重与公式复算最大差 2.78e-16。服务器 `logs/pipeline.exit` 为 0。
在本机结果目录执行 `python3 -BS verify_release.py` 可独立复核。

| 模型 | 双阶段 EPDMS | Stage 1 | Stage 2 | 双帧场景零分 | V4 减对照总分差及按日志 95% 区间（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4 | 0.420220 | 0.805346 | 0.518659 | 11/225 | — |
| V3-A | 0.380378 | 0.777628 | 0.485834 | 18/225 | +3.984 [+0.379, +7.494] |
| V2-A | 0.375958 | 0.779603 | 0.487552 | 16/225 | +4.426 [+0.381, +8.419] |
| Base | 0.333476 | 0.735319 | 0.474980 | 29/225 | +8.674 [+4.914, +12.523] |

5,000 次按完整场景或日志的配对 bootstrap 均支持 V4 总分更高。相对 V2-A、V3-A，单阶段 EPDMS
差的日志区间均含零。预先固定同时间后轴横向偏移绝对值 ≥0.5 m 的 3,633 个合成输入等权诊断。
V4 对 V3-A 的 DAC、NC、LK 分别为 +2.037、+1.005、+0.083 个百分点，前两项日志区间高于零，
LK 区间含零。官方加权 Stage 2 的 LK 差为 −3.569 个百分点，其中后继权重变化贡献 −3.933。
V4 在官方 Stage 2 的进度和扩展舒适度均值低于三组对照。完整模型的差异无法单独归因于 DKM 或 76 m SDF。

## NAVSIM v2 单阶段 navtest EPDMS

复用完整训练后已锁定的 EMA 轨迹与候选，在 `0a380a9` 的非反应式回放下评分。136 个日志、每组
12,146 帧全部有效，10,040 对相邻帧计入 EC。七组中 V4 第 8 轮 EPDMS 最高，0.893201，
零分 392 帧（3.23%）。和 V3-A 默认相比高 1.444 个百分点，按日志配对的 95% 区间
[+0.858, +2.030]。411 帧从零分恢复，159 帧新增零分。DAC 提至 0.983698，EC 降至 0.824402。
≥10 m/s 的 968 帧 EPDMS 0.932294，5 至 <10 m/s 仍占 248/392 个零分帧。
见 [七组对照](../reports/NAVSIM_DIRECTE2E_EXPERIMENTS.md#103-第-8-轮的单阶段-epdms)。

此前六组为 Base 0.881227、Depth 0.878879、Depth + Listwise
0.832796、V3-A 默认 0.878763、V3-A 验证集调权 0.879013。历史 V2-A 的零拟合选轨为 0.883603。
Listwise 比同候选 Depth 低 4.608 分，按日志配对的 95% 区间为 [−5.483, −3.685]，EC 从 0.855478
降到 0.465239。其余五组两两比较的区间均含 0。未重训或更换默认选轨。

逐帧公式复算最大误差 1.11×10⁻¹⁶，跨分片相邻帧的官方 Agent 抽查通过。缓存、评分和抽查退出码均为 0。
本地和服务器的 `eval_results/e2e/navsim_epdms_navtest/` 已对齐，汇总为 `summary.csv`、`summary.json`。
见 [实验报告第 9 节](../reports/NAVSIM_DIRECTE2E_EXPERIMENTS.md#9-完整训练模型的-navsim-v2-单阶段-epdms)。

## NAVSIM Exp V4

端侧静态核查：NAVSIM 8 相机、nuScenes 6 相机，均以 256×704 编码当前与三帧历史，评测入口逐样本重算四帧视觉 BEV。
两路视觉投影为 NativeLSS 的动态索引与 `index_add`，以及深度加权反投影的 `grid_sample` 和 `gather`。
历史对齐和规划头沿轨采样也用 `grid_sample`。V4 推理不调用 MMCV MSDeformableAttention，深度网络关闭 DCN。
76 m 道路 SDF 和未来框用于训练监督，推理评分读取时序 BEV 与候选轨迹。RK2 在初始化及三层精修后各执行一次固定 40 步。
本地记录未见目标端 batch=1 或与 BEVFormer-Tiny 同硬件、同精度的延迟数据。

2026-12-14 完成 NAVSIM v1.1 navtest。仅按 val 默认 PDMS 选定第 8 轮 EMA，对照第 12 轮 EMA。
两轮各 32 帧预检全部候选逐坐标一致，仅物理 4–7，各导出 12,146 帧、136 个日志，默认选轨。
第 8 / 12 轮 PDMS 0.900395 / 0.898386，ADE 0.710814 / 0.715315 m，零分 333 / 366 帧。
按日志配对 5,000 次，第 8 轮比第 12 轮高 0.201 个百分点，95% 区间 [−0.007,+0.431]。
比 V3-A 默认高 1.882 个百分点，区间 [+1.308,+2.456]，ADE 增加 0.0741 m。高速 968 帧
PDMS 0.932424 / 0.930609。两轮完整选轨评分和逐帧 CSV 已取回核验，见
`eval_results/e2e/navsim_v4_kinematic/navtest/{pdms_summary.json,pdms.csv,epoch_*/top1.csv}`。
仅第 8 轮复用 v1.1 默认轨迹完成 v2 单阶段 EPDMS。32 个 CPU 工作进程，四对跨分片官方抽查
最大差为 0。逐帧复算最大误差 1.11×10⁻¹⁶，退出码 0，取回 12 份文件哈希一致。
结果位于 `eval_results/e2e/navsim_v4_kinematic/navtest/epdms_epoch_8/`，`summary.csv` 含七组，
`summary.json` 含六个配对区间，`diagnostics.json` 是本地逐帧诊断。全候选测试轨迹保留服务器，
未运行测试集调权或第 12 轮 EPDMS。

`configs/e2e/navsim_v4_kinematic.json` 门禁 A 全通过。服务器 `work_dirs/navsim/road_sdf_v4_76m/`
按 v2a 行号存 404 个 256 行分片（尾片不足），103,288 帧有效，逐片 SHA256 校验通过。真轨 20 步有
252 帧净余量 <−0.25 m（0.244%），0 帧出域，vx <−0.1 m/s 共 6 帧。64 个旧静态错配帧上，
4,096 条候选的八步静态漏检 474→40，误报 27→312。该定向抽样不代表全量比例。
仅 train 85,109 帧聚类 63 个控制中心并加刹停锚，SHA256
`67f325ecb41557d9f1a1eb95b886cccca39238b863280b60a454302a9aad2e18`。
全量 val 未训练锚点 minADE 从静态 0.818282 降到 0.592383 m，高速从 1.032702 降到 0.530750 m。
分层 500 帧、每帧 64 条的 41 状态位置误差中位数 2.483150→0.225753 m，逐轨最大横向差中位数
0.235731→0.171868 m。证据 `work_dirs/e2e/navsim_v4_kinematic/gate_a/summary.json`。

V4 门禁 B 的 16 项单测全过。与 `gate_b_initial/` 的 35 文件源码快照相比，仅两项单测改变。
512 个训练初速 × 64 锚，速度 >1 m/s 的 1,083,872 个有效步中，RK2 中点残差最大 3.5763e−6 rad，
步末弦切角与半步转角绝对值之差最大 3.6580e−6 rad。命令配对在 eval 无梯度和 train 确定性带梯度下
三层 40/20/8 步轨迹及三项安全 logits 均为零差，模仿头均有变化。64 候选置换最大误差 3.8147e−6，
生成器和 Scorer 到 BEV 的梯度范数为 0.153992 和 0.147725，Scorer 到轨迹和控制无梯度。
真实样本反传、道路与他车势能方向、六项权重线性验证通过。证据见 `gate_b/units.json`。

门禁 B 四卡 100 步通过，未调整任何权重。第 50–100 步加权梯度相对 rec 的比值为 road 0.263383、
veh 0.307467、smooth 0.002610。按 depth/rec/road/veh/smooth/scorer 顺序，末 20 步原始损失均值
相对首 20 步变化 −3.11%、−6.47%、+2.99%、+2.23%、−1.06%、−5.14%，均无连续三次环比增长 >2%。
物理 4–7，峰值 allocated/reserved 28,495/29,612 MiB，100 步无 OOM 或非有限值。证据见
`gate_b/summary.json` 和 `gate_b/iterations.jsonl`。

正式训练从头启动，四个 rank 仅物理 4–7。前 100 步六项损失、总损失及裁剪前梯度范数与门禁逐步一致。
2026-12-14 04:04 CST 完成 12 轮、31,920 步训练与 EMA 更新。第 6、8、10、12 轮各 18,179 帧，
复用训练内导出的 64 条候选，默认 val PDMS 依次为 0.891718、0.894606、0.894588、0.893089。
按未舍入分数选定第 8 轮，ADE 0.743898 m，Oracle 0.976995，候选零分率 5.3547%，候选 DAC=0
为 3.6184%，选中零分 506 帧（2.7834%）。比 V3-A 默认提高 1.2305 个百分点，214 个日志配对
5,000 次重采样的 95% 区间为 [+0.8133,+1.6603]，ADE 增加 0.0803 m。高速 1,293 帧默认
PDMS 0.863633，零分 110 帧。按日志五折仅隔离调权，整体和高速折外 PDMS 0.897812、0.868872，
五折选 (w_prog,w_im)=(0.15,0.03) 三次、(0.25,0.03) 两次。证据在
`eval_results/e2e/navsim_v4_kinematic/{official_summary.json,oof.npz,val_by_epoch.json,val_paired.json}`。

前四轮只读取回五组 TensorBoard 事件和验证摘要，本地 CPU 对比。各组每 20 步采样共 532 点，
选轨 ADE 和 minADE 与对应 JSON 在 float32 下相等。V4 和 V3-A 仅第 2、4 轮有验证，
均与各自权重元数据匹配，val 清单相同。18,179 帧上 V4 选轨 ADE 0.949461→0.802003 m，
minADE 0.350582→0.326452 m。同期 V3-A 第 4 轮分别为 0.709790 和 0.273070 m。
绘图入口 `env/e2e/plot_navsim_tb.py`，参数 `--data work_dirs/e2e/navsim_tb_comparison --out figure/e2e/navsim_tb_comparison`。
此项 TensorBoard 对照只读取既有日志。

[重新审视端到端规划器（Planner）：它到底在怎么用信息？](../reports/PLANNER_INFORMATION_AUDIT.md)
是用户指定的新外部评审稿，原物理规划汇报保留。7 张配图用 `python -m env.e2e.plot_planner_information`
从原归因、全候选审计和回放数据重绘，复算对齐 `summary.json`。nuScenes 干预、选轨公式尺度、TTC
替换计数、同组 Oracle 分项、两例跟踪偏移、旧权重及图件哈希补在 `planner_information.json`。
未新增训练或正式评测。可独立分发的 HTML 和 Markdown 图文包在 `temp/PLANNER_INFORMATION_AUDIT.{html,zip}`。
CPU 用门禁 A 同一批 500 帧补充回放 V3-A 第 8 轮 EMA 的全部 64 条候选，逐状态位置误差 p50/p99
为 0.730628/3.916714 m，V4 未训练控制锚点为 0.225753/1.766456 m，不能推断 V4 训练后选轨收益。
V3-A 默认 val 选轨 770/18,179 帧零分，贡献 Oracle 总分差的 41.42%，高速 149/1,293 帧贡献 74.52%。
navtest 默认/适配选轨各 591/620 帧零分，相对 V2-A 默认 ADE 下降 18.77%/13.85%。
复算、门禁与溯源见 `eval_results/e2e/physical_planning_brief/{val.npz,summary.json,planner_information.json,evidence.json,v4_training.json}`，图件和生成脚本
分别在 `figure/e2e/physical_planning_brief/`、`env/e2e/{physical_brief_data,plot_physical_brief}.py`。

## NAVSIM Exp V3-A

已完成用户指定的唯一一次 navtest。锁定 epoch 8 EMA，物理 4–7 预检 32 帧 val 逐坐标一致。全量 12,146 帧、136 logs、777,344 条候选同次导出。默认 (0,0.10) 和 val 适配 (0.15,0.05) 的官方 PDMS 分别为 0.881572636 和 0.883434138，ADE 为 0.636701 和 0.675286 m。两档各自独立复算对全候选表七项最大差 2.98023e−8。适配减默认 +0.1862 个百分点，5,000 次配对 log bootstrap 95% 区间 [−0.0135,+0.3755]，两档对四个历史对照的区间均跨零。候选零分率 14.0597%，候选 DAC=0 为 10.3724%，Oracle 0.984228。结果与候选已取回 `eval_results/e2e/navsim_v3_potential/navtest/`，汇总见 delivery.json。未据测试结果调参或更换权重。

`configs/e2e/navsim_v3_potential.json` 无检测或分割头，保留当前帧深度监督。四帧八相机经 R50、FPN 和深度网络逐帧编码，
前向与反向投影相加，历史三帧 BEV 对齐当前帧后融合。生成器和评分器均读取自车速度、加速度与同一份时序 BEV。
评分器对末层 64 条候选的位姿截断梯度，将轨迹编码、沿轨每步 9 点采样编码和自车编码相加，
再过两个全局 BEV 交叉注意力、候选自注意力与 FFN 组成的交互块。安全头拼接交互输出与局部采样编码，
导航指令仅经门控进入模仿头。道路 SDF 和未来框用于生成势能与逐轨安全标签，前瞻分别为 0.5 s（上限 6 m）和 0.8 s。
V3-A 与 V4 对三层输出的全部 64 候选计算道路、避撞和平滑损失，按 0.2/0.4/1 归一加权。
V2-A 系列已对末层全部候选使用固定 0.2 m 余量的平方碰撞惩罚；其评分梯度经过候选解码器回到 BEV。
道路净距取圆心 SDF 减车身圆半径，避撞净距取圆心到同一时刻未来旋转框的有符号距离减半径，
按每辆车取最危险的圆并对有效车辆求和，另加 0.5 倍前瞻探针势能。专家净距只修正生成势能的安全余量和零点。
三项安全分均做二分类，V3-A 只对碰撞与前瞻增加帧内成对排序损失，V4 还对道路做成对排序。
推理用预测分数和运动学惩罚选轨。服务器 v2a/cache 及 SQLite、manifests_v3 对齐通过，
train 85,109 帧 / 978 logs，val 18,179 帧 / 214 logs。全量真轨出现净余量 <−0.25 m 的道路、
碰撞和 0.5 s 前瞻分别 53、26、55 帧，并集 134/103,288（0.1297%）。检查日志 `work_dirs/e2e/navsim_v3_potential/data_audit.json`。
按分支 B 设权重 0.5/1/15/25/0.15/1。保留 gate/ 和 gate_v2/。固定前向六项梯度线性测试通过，
无双乘。前两次原始 smooth 均值变为 0.5270 倍，rec 变为 2.0954 倍，乘平滑权重变化 0.25 倍后比值变为 0.06288 倍。
`work_dirs/e2e/navsim_v3_potential/gate_v3/` 下 11 项单测全过，包括 128 条实际预测的 174 个道路与 204 个碰撞违规点的方向复核。
合成单测中，评分损失对候选位姿和末层位移权重无梯度，对 BEV 的梯度范数为 0.119657。
物理 4–7、4×8、seed 0、确定性 TF32、无 AMP，100 步放行。第 50–100 步各项对 BEV 的加权梯度范数均值除以重建均值，
road/veh/smooth/scorer 为 0.277894/0.312079/0.254024/2.845340，scorer 含安全与模仿。六项 loss 均通过，road +1.9873%，接近 +2% 上限。
峰值 allocated 28501.64 MiB、reserved 29622 MiB。逐步日志独立复算通过。快照 SHA256
`70d527b5489e36f04ff3f681e1132f7a0fa0bf680253cc67ce0ec0832b9ecc30`。
正式训练完成 12 epoch、31,920 次更新，预定全量 val 流程于 2026-12-13 05:24 完成。18,179 帧上 epoch 6/8/10/12 默认 PDMS 分别为 0.872843/0.882302/0.882133/0.879704。选中 epoch 8 EMA，ADE=0.663585 m，Oracle PDMS=0.978699。相对 navsim_depth.json 默认 val PDMS=0.869410 提高 1.289 个百分点，联合改动不支持单项归因。服务器 epoch 8 checkpoint SHA256=`8ae335622c53f97b34da3184aa414b34d095dc98666a7bbb5f2ed992ee2ff10d`。

纯 CPU 配对复核 214 logs、1,163,456 条候选。候选 PDMS/DAC/NC/TTC 零分率分别为 13.589341%/10.967755%/3.175195%/9.002145%。默认零分 770 帧中 660 帧仍有 >0.9 的候选，仅 14 帧全零。五折均选 (w_prog,w_im)=(0.15,0.05)，未触发扩搜。OOF PDMS=0.886294，≥10 m/s 从默认 0.836584 升到 0.842583，3 折升、2 折降。NC=1 帧内 AUROC 从 depth 的 0.806898 升至 0.812230，高速从 0.763907 降至 0.743936。原始汇总已取回，CPU 复核见本地 `eval_results/e2e/navsim_v3_potential/val_diagnostics.json`。

道路审计仅使用 val。CPU 原 SDF 重放全部候选，标签翻转 0。y_road=1 且 DAC=0 共 115,425 条，依次按无地图、圆心出域、8 步官方四角出界、8 步合规分为 0 / 330 / 12,106 / 102,989。最后一组中 1,176 条开环插值已出界，101,813 条（全部错配的 88.21%）仅跟踪后出界。默认 DAC_only 585 帧含 441 帧错配，四桶为 0 / 21 / 262 / 302，其中 9 帧插值、293 帧仅跟踪。静态 12,106 条中 8,611 条在原始制图矢量层上四圆和四角都合规。数值及逐条记录见 `eval_results/e2e/navsim_v3_potential/road_dac_gap_{audit.json,rows.npz}`。无缓存修改，V3-B 未实施。
详见 [V3-A 报告](../reports/NAVSIM_V3_POTENTIAL.md)。

## NAVSIM depth Listwise Scorer v2：已按用户指令停止

2026-12-12用户授权三项联合改造：NC/DAC/TTC局部BEV跳连、NC帧内pair loss权重.5、
统一S增加TTC屏障.5并将IMI改.05。新Scorer共3,862,566参数，其余训练变量沿用v1；
Stage1候选/标签只读复用，冻结depth epoch8 EMA，不新增候选/标签/BEV缓存，不触碰navtest。
全部v2代码、配置、权重、TB位于`work_dirs/e2e/navsim_depth_listwise_scorer_v2/`；
门控证据位于`eval_results/e2e/navsim_depth_listwise_scorer_v2/`。

Step1已通过：9项CPU行为单测、真实8-token与物理4–7四卡100步；754项底座state（267个BN buffer）
及同进程候选零漂移、grad None。canonical xy max/p99=1.436/0.584mm，yaw max=.000510rad。
50–100步全局梯度范数均值sub/rank/im/weighted_pair=1.008984/1.979928/.704637/.634940；
rank/sub=1.962298、weighted_pair/sub=.629286。四项loss首20→末20均值均下降，无OOM/非有限值/设备越界。
14 项放行审计通过后自动启动的训练已按用户指令停止，最后一条更新为 epoch 2 / step 3963。
启动器、四个训练 rank 与数据进程已退出，原始训练日志和 checkpoint 保留，不继续 v2。
门控报告 `eval_results/e2e/navsim_depth_listwise_scorer_v2/STEP1_REPORT.md`。

v1仅val诊断已完成：精确复现epoch5 PDMS=.8817768649936503（差0、选轨变化0）；
NC帧内AUC旧→新=.806898→.733091，TTC=.784780→.824734；NC退化333帧中A=59.16%，
TTC退化899帧中B=86.65%。48点5-fold按log OOF PDMS=.890353317；固定(1,.5,.05)样本内=.890919879。
高速OOF未显示稳定改善；这些指标不能证明Self-Attention是NC退步的单一原因，亦未证明BEV表征天花板。
完整只读证据在`eval_results/e2e/navsim_depth_listwise_scorer/val_diagnostics/`，v1资产未更改。

## NAVSIM depth Listwise Scorer v1 最终交付

Stage 1–3均已完成，正式训练/终评实现快照`7b38d93`。8 epoch共21272次更新，完整val各18179帧；
仅按val EMA PDMS选中Scorer epoch5/update13295，val PDMS=0.881776865。生成器仍为原depth epoch8 EMA。
单次navtest覆盖12146帧/136logs；官方top-1 PDMS=0.887720770943，七项分数对canonical all64最大差2.98008e-8。
原生depth=0.881682497、DDC=0/IMI=.03=0.883501027、base=0.884120183（base为另一生成器）。
相对depth原生+0.603827个百分点，95% log-bootstrap CI=[−0.180708,+1.371654]个百分点，跨零，尚未证实稳定提升。
Oracle−Selected断层由10.2968分降至9.6930分，仅回收5.8642%；EP改善但NC/TTC下降，选中ADE由0.8512升至2.1477m，高速段退化。
本轮未改变生产原生默认配置，未做额外调参、追加训练或第二次navtest择优。

独立交付审计通过：8轮val的token/索引/七项均值重算误差0，train/val/navtest token及log零交集；
best EMA与epoch5 EMA逐张量相等，SHA与测试前锁定记录一致，保存S的argmax与选轨完全相同。
四卡训练前后底座state SHA完全相同，物理节点仅4–7；最终官方评分使用的选中轨与原canonical张量bit-exact。
最终审计与数值：`eval_results/e2e/navsim_depth_listwise_scorer/navtest/{delivery_audit,delivery}.json`；
报告`reports/NAVSIM_DEPTH_LISTWISE_SCORER.md`；权重`work_dirs/e2e/navsim_depth_listwise_scorer/stage3_train/best_ema.pth`（加载ema键）。
checkpoint SHA256=`e5b085e92103d10b43234b552c277952e016d2b521e5f662e5087a315770a431`。
全流水线于2026-12-12 00:22:27–09:52:08 CST完成，约9h29m41s，pipeline_status=complete；训练+逐轮val含启动约9h19m04s。
TensorBoard在同一stage3_train/tb/；训练每epoch85088/85109帧（固定global32丢弃最后不完整batch，逐epoch重排），val不漏尾不重复。

Stage 2：3,665,958参数；CPU11项、真实8-token及4卡global32的100-iter全部通过，loss权重1:1:1未改。
50–100步sub/rank/im梯度范数均值0.952180/1.603015/0.750351，rank/sub=1.683521，三loss下降。
底座754项state含267个BN buffer最大差0、grad None、候选同进程零漂移；对canonical的xy max/p99=1.436/0.584mm、yaw max=.000510rad。
Stage 2全量val双基线PDMS=0.869410195 / 0.870544202，确定性TF32、tau_gt=tau_s=.1、sigma=.5m、五子头[NC,DAC,EP,TTC,Comfort]。

Stage 1：train85109/val18179缓存100%覆盖；Oracle PDMS=0.991108695/0.977780887，native=0.914634329/0.869410195。
模型无关`work_dirs/navsim/metric_cache_navtrain/`含102219新文件+1069旧只读索引引用，标准CSV/token_index覆盖103288帧。
metric载荷33.7508GiB，raw/all64分别0.6750/0.8723GiB；Stage 1用时4h00m50s，810分片及清单内metric身份审计通过。
manifest identity=`ceeb11fe74275f90477aa8bba5e53fffc1169a6a770264652c0b45e8e5bb8dfa`；旧资产保持原位。

## BEV-Planner

既有两个基线均已完成12 epoch / 10,548步训练并保存final raw/EMA。
独立评测使用相同nuScenes val：150场景、6,019帧，其中5,119帧具有完整3s未来。

| 当前config | final EMA Val loss | Avg L2 (m) | CR (%) | CCR (%) |
|---|---:|---:|---:|---:|
| `bev_planner.py` | 0.306327 | 0.567842 | 0.618610 | 4.343296 |
| `bev_planner_ego_query.py` | 0.21723 | 0.32299 | 0.47535 | 3.11910 |

- `bev_planner.py`：当前配置对应既有无状态基线，正式run为
  `work_dirs/bevplanner/bevplanner_ppu4_bs32_seed0_20261203_1908`。
  训练于2026-12-04 00:31:09 CST完成，exit0。iter7032主机OOM后从6153
  恢复，采用indexed infos并从raw重置EMA；历史BEV/RNG未完整恢复。
  final EMA仅作为原管线开环消融的历史对照；Phase 0已实证其相机几何运动捷径。修复后12个raw epoch全量验证已完成，
  全部帧Val loss最低为epoch10（0.30728），未重训。
- `bev_planner_ego_query.py`：run为
  `work_dirs/bevplanner_b/ppu4_bs32_seed0_20261204_2118`，从nuImages视觉初始化，
  planner/optimizer/EMA新建；4×8、4 workers/rank、seed0、FP32/TF32。
  2026-12-05 00:34 CST完成训练迭代；内置末尾验证因MMCV/Torch
  `_use_replicated_tensor_module`不兼容失败，训练attempt exit1。
  随后的独立final EMA全量评测exit0。模型/配置源码哈希与训练一致。
- 两模型的有效结果均已按token、场景、完整未来mask核验；CPU逐帧复算L2
  与原生结果最大差分别4.23e-7m、3.84e-7m，碰撞标记计数与汇总一致。
  单种子、基线恢复时EMA重置等条件限制归因，不能将差异单独归因融合位置。
- PPU batch1两处广播matmul错误已改为显式bmm；batch8的非连续输出已加
  contiguous。真实几何CPU/PPU、batch1/8复核通过。被错误推理污染的旧结果
  和曲线已在本地与服务器删除，仅保留有效结果和固定输入诊断证据。
- 修复后raw/EMA、各175组统计和12个raw epoch结果位于
  `eval_results/bevplanner/ppu4_bs32_seed0_20261203_1908/geometry_fixed_20261204/`；
  `bev_planner_ego_query.py`结果位于
  `eval_results/bevplanner_b/ppu4_bs32_seed0_20261204_2118/final_ema/`，均已取回。
  nuScenes-PDMS3仅是未校准的3s开环proxy，不等于官方PDMS。

Blind Test 的 `image_black`、归一化后 `image_zero`、跨场景 `image_shuffle` 已使用两份
final EMA 分别完成相同 6,019 帧 val；baseline 的局部/全局轨迹及原生指标逐帧完全一致。
`bev_planner.py` 的 clean/black/zero/shuffle L2 为 0.567842/2.091794/0.606762/0.601077 m；
`bev_planner_ego_query.py` 为 0.322985/0.369041/0.325108/0.325257 m。黑图不能称“零输入”，
其退化不能单独证明视觉场景依赖；完整表和边界见报告。无状态配置 BEV Blind 的 L2 从 0.56784 增至 3.79938 m，
Ego Query 配置 Ego Blind 从 0.32299 增至 6.53031 m。Input × Grad 在配对的
24 帧、22 个场景上完成；审计修复后保存 40 张相对/固定幅值图及一张跨模型对比图。
x/y Pearson 为 0.987903/0.972602，Ego Query 原始 Ego/BEV 平方能量比均值 x/y 为
2.6166e7/3.1513e6；不以相对热图推断纵横分工或强视觉依赖。
轨迹移除了多余 LiDAR sensor 平移；静止例 pred/GT 起点距离均为 0.001187 m，
四例独立刚体变换残差 ≤6.85e-13 m。运动例的 0.166–0.265 m 源自约 35–37 ms 时间戳
位姿差，保留真实坐标，不能宣称所有例子绝对起点距离均 <0.05 m。
正常推理、各项输入修改的数据来源与传入位置、历史控制、指标、删除对照和证据边界，
统一详见用户要求独立编写的[消融实验报告](../reports/BEVPLANNER_ABLATION.md)。
该报告依据现有实现及已保存结果整理，不代表新增训练或评测。
### 旧基线 Phase 0 与新模型门禁

当前两份nuScenes配置保留历史融合，关闭真实自车运动对齐；实测历史grid相对单位网格
最大差5.96e-8、越界格数0。但相机预处理将不同曝光时刻ego位姿变换到CAM_FRONT时刻，
rot/trans同时进入camera MLP与LSS，形成隐藏运动输入。
`scene-0797`连续33帧零图预测与旧Blind Test最大差0；0.081/11.443m/s两帧BEV
L2差1839.336，冻结LSS后124.921，同时冻结LSS+MLP后BEV和预测逐元素完全相同。
旧0.606762m并非恒定输入成绩；主要运动通道在本场景已隔离。数值和解释原位写入消融报告。

两final raw Adam step均10548；无状态首次走到7032，回滚6153后走4395，额外879步
不属于final路径。两EMA counter虽都21108，无状态EMA从raw6153重置，训练不完全对称。
R50直接加载COCO→nuImages 2D权重，不是仅ImageNet或3D/深度预训练；LSS118桶、0.5m。
规划头最终128×128直接展平、1层8头cross-attn，无显式位置编码和融合前双路归一化。

4个训练样本/24相机深度有效像素比例平均1.5137%；独立float64投影差<0.03px，
但当前resize取整/像素中心/flip矩阵相对Pillow存在约0.7–1.25px偏差。
独立坐标斜坡测试的修正矩阵残差<0.00777px；旧基线保留原管线，新独立管线已接入该修正。
两个配置各两次train-mode完整反向均有限；depth权重1.0在共享视觉模块的梯度是原规划项
28.5–53倍（无九维状态）和6.07–10.81倍（ego-query），
不能声称已协调。每配置另有初始化与final EMA各两次eval-mode反向对照，无优化器更新。
独立多圆/道路SDF/WTA原型已通过CPU/PPU的合成方向与mask测试及CPU有限差分，
空地图/占位patch/50m外/无效未来梯度严格0；未接入真实地图、未来框或新头。

用户已授权以新独立配置 `bev_planner_fb_mmp.py` 实施Step 1–4，连续通过五个门禁后汇总确认。
旧Phase 0-only contract已清理。新独立配置/管线、FB-BEV、32提案头、离线缓存与训练入口已写入。
门禁1在服务器实测通过：3805/3831最终BEV、选轨、全部提案、得分最大差全为0。
用户已修正门禁2点为格心(30.25,5.25)：LSS峰值[74,92]，格心采样1，边界采样0.25；
Backward四柱投影逆变换残差1.91e-6m，64→128基脉冲上采样含[74,92]的4格并列峰值0.5625，
该点采样等于峰值。门禁2隔离学习卷积验证几何，不声称随机卷积保留单点峰值。
全train聚类使用23930个完整未来样本，32/2048两组均已完成。28130帧地图/未来OBB/伪GT缓存完成，
门禁3通过：额外伪GT帧比例83.5371%，平均3.85670条/帧，tau_kin=1.4454009118m，空地图0%。
五图已取回并查看，责任碰撞/道路/车道方向脚本断言通过。
门禁4单卡8样本×2步通过：梯度全部存在且有限，共享R=0.0243385/0.0163754，峰值allocated=21367.34MiB。
门禁5四卡×8完整100步通过，所有训练参数梯度有限，无OOM。第11–99步平均0.588708s，
峰值allocated=21658.47MiB、reserved=23230MiB。第100步共享R=0.0403173（backbone0.0415136/neck0.0282694）。
按固定规则已将depth从0.2单次调为0.5并锁定，两端配置哈希一致；未追加校准，不声称校准后R已在目标区间。
后10步训练选轨进度比0.908545；早期偏静止，道路loss曾达88.8546，后续回落，完整趋势见改造报告。
五门禁JSON/短步日志/五张叠图/100步曲线均已取回；全量缓存位于服务器work_dirs/fb_mmp/cache/。
用户要求定点修复后重新开训：旧正式训练在第3780步被干净停止，原日志/checkpoint保留，不用于验收。
在线道路已同时屏蔽SDF矩形双线性内部范围与50m圆外，覆盖不全且已知区域无违规的提案不参与DAC BCE；
在线碰撞取消低速/静止免责，离线筛选显式exempt_stopped=True。现有伪GT只扫描并失效387条（193帧），
保留108102条；扫描核心耗时0.214s，未重生成训练SDF/OBB。CPU/PPU几何定点单测通过，越界road和梯度严格0；
前方/侧方静止碰撞损失0.421613/0.226131，避障梯度方向正确，纯后追尾免责。
整网2-step通过，所有梯度有限，depth仍锁定0.5，峰值allocated=20019.99MiB；不重跑门禁1–5或梯度校准。
**修复后Step 5已全部完成并核查**：4个rank均连续10548步，final raw/EMA已保存；没有触发硬止损、没有恢复或重置EMA。
训练约1h43m29s，训练及完整自动验收总计2h59m46s（服务器落盘时间）；最大allocated 20582.50MiB。
中后期100步窗口进度比最低0.8525，末100步0.8944；loss与梯度范数日志有限。
训练输出work_dirs/fb_mmp/step5_fixed/train；评测输出eval_results/fb_mmp/step5_fixed；pipeline_status为complete，相关进程已退出。
训练commit=5d35e8ac89c1123fc2c432f02491158365551de1，评分适配commit=d53d4c8。
源码tar SHA256=b55963230e68256a2be082da66a95106c91a001c614d3cc65dd665e0bfb8c414；
Final EMA SHA256=931c710993792903de2bd2afcfd15eb9c3a4e91638362f548b361e5a07d219ef。

完整6019帧/150场景配对推理、5119完整未来评分通过；归因24帧/22场景及Final/Initial两组冻结探针均完成。
正常L2=1.969420m、CR=2.142346%、CCR=1.178616%、PDMS3 proxy=84.754107%，总距离比0.923234。
image_zero/image_shuffle/bev_blind的L2=6.339605/4.720215/6.175537m，表明实际视觉依赖；不能直接推断密集语义能力。
32提案minADE/minFDE=0.381540/0.502087m，安全比例83.3720%；实际选轨3s ADE=2.802285m，存在明显选轨误差差距。
深度MAE/RMSE/AbsRel=2.665185m/5.326599m/0.211452；22533059个有效块级深度位置（16×16块最近稀疏点，非原分辨率像素计数）。
冻结探针Final车辆/道路IoU=0.1019%/27.6751%，初始化对照0%/28.2105%；固定协议下未显示明显语义涌现收益。
原始轨迹复算L2最大差3.04e-6m，评分汇总、token完整性、源代码和权重身份核验通过。
用户本次明确要求新报告，独立结果见[完整训练与验收报告](../reports/BEVPLANNER_FB_MMP_RESULTS.md)。
全部评测数值、4个rank训练日志及图件已取回本地；主模型checkpoint与源码tar保留服务器。此次仅核查和写报告，未新增训练或消融。
验证场景 [scene-0916 六相机与 BEV 回放](../figure/fb_mmp/replay/scene-0916.html) 覆盖 41 帧、19.9 s。
逐 token 核对原验证结果中的专家有效路点、32 候选、正常选轨与 246 个相机记录；浏览器离线逐帧解码通过。
地图及全类目标来自原始标注，验证伪 GT 使用训练词表在该场景离线筛选。[场景数值](../eval_results/fb_mmp/step5_fixed/replay/scene-0916.json)。
交互验证推理已接入以上三个 nuScenes config，页面按配置列出对应权重，默认最终 EMA/raw，历史步数可展开。
三模型 final EMA 各自首场景 40 帧选轨与已核验正式结果逐坐标一致。通过页面以 FB-MMP final EMA
重新完成完整验证集正常推理，150 场景、6,019 个 token 与索引逐一匹配；全部选轨及 32 条候选相对原推理最大坐标差均为 0 m。
FB-MMP final EMA 在 scene-0003 首帧的 32 条候选里，有 26 条的 3 s 终点位于自车后方超过 1 m，最远 x 为 −23.194 m。选中第 9 条的终点 x 为 −0.000792 m，专家为 +0.129857 m。回放导出的 192 个候选路点与原始预测逐坐标一致，负向候选已存在于规划头最终输出。
回放从第 1 帧开始，六相机与放大 BEV 支持按场景逐帧查看。服务和本机连接见 [env](../env/README.md)，[本次覆盖记录](../eval_results/val_replay/6cdb3e97ffaf4b02a9a017544827958a/coverage.json)。
回放支持独立隐藏自车、切换选轨 x/y 原始归因以及复制当前帧已勾选图层的 JSON。双轴共用同一色标，逐格取 max。
验证推理在同一次规划前向上保存每帧选轨以及 BEV 的 x/y 归因，场景落盘后浏览器直接预读。三配置各在 scene-0003 的 40 帧对照过原任务，轨迹和候选逐坐标一致。新旧原始归因的最大绝对差为 FB-MMP 1.87e-9 以内、两份单轨迹配置均为 0。
两个既有 FB-MMP final EMA 回放任务均已补齐 150 场景、6,019 帧的两轴归因。全量核对权重、token、预测、候选和有限网格值通过。浏览器实测打开场景时读取一次已保存的归因，随后切轴、逐帧和调试导出均使用本地数据。[覆盖记录](../work_dirs/val_replay/inline_validation_v1/coverage.json)。
FB-MMP 验证帧 4504 两轴归因相对原 NPZ 的最大绝对差为 9.32e-10 以内。
在 scene-0916 第 19 帧实测在线剪贴板与离线回放的 16,384 个合成值一致，核对了单轴/双轴图层、BEV 网格位置及自车开关。[回放实图](../figure/fb_mmp/replay/attribution-overlay.png)。
证据[work_dirs/phase0](../work_dirs/phase0/)，图件[figure/phase0_depth](../figure/phase0_depth/)。

完整配置、训练历史、指标与证据边界统一见[基线实验](../reports/BEVPLANNER_BASELINE.md)，
算子因果证据见[推理几何修复](../reports/BEVPLANNER_DIAGNOSIS.md)，研究方向见[ROADMAP](ROADMAP.md)。
跨模型的配对换图、异步几何冻结、伪 GT 与选轨归因见[图文阶段报告](../reports/VISUAL_PLANNING_BRIEF.md)。
报告按建仓与基线、Ego/导航依赖、LSS 动态信息、x/y 归因、两点问题分析、模型与监督改造、重训结果的顺序展开。方法和结果均直接写入，包含五张实测图、损失表及模型前向和沿轨采样归因的两幅 Mermaid 示意。
报告复用了既有权重与逐帧结果。回放中的 `scene-0013 / 118`、`scene-0016 / 236、239` 分别仅余 0.5、1.5、0 秒专家未来；
完整三秒转弯和直行选速反例可分别查看 `scene-0632 / 3018` 与 `scene-0271 / 1402`。

## 环境与nuScenes

- 当前服务器本次只读核对：系统有 66 个逻辑 CPU、64 个在线，cgroup 配额 64 核；内存及 cgroup 上限 750 GiB。共 8 个 PPU 节点；允许使用物理 4–7，已分别确认均为 PPU-ZW810E、每卡 98,304 MiB 显存。未经用户明确说明禁止对物理 0–3 操作，运行在前四卡的线程或任务也不干预；详情见 [SERVER](SERVER.md) 和 [DECISIONS](DECISIONS.md)。

- 2026-12-08 重上线后用户已执行项目恢复脚本，OSS 普通文件大小对比差异 0、64 链接匹配，
  FB-MMP final EMA 与 NAVSIM step1000 哈希匹配。NAVSIM 131/131 原包大小与清单一致，
  索引 quick_check=ok、103288 样本。用户授权后已恢复交互 `.bashrc` 和个人 SDK，原厂 Torch
  识别 8 张 PPU-ZW810E，最小反向正确；项目内兼容依赖重建 exit0，PPU preflight、MMCV NMS、
  BEVPoolv2 前反向、baseline 模型构建及 nuScenes 样本/map 检查通过。baseline final EMA 单帧输出与
  FB-MMP 同帧选轨及32提案相对原同 token 轨迹最大坐标差均0，FB-MMP 两轴归因有限；
  NAVSIM train/val 样本、step1000 EMA 严格加载及单样本前向通过。
  这些是恢复 smoke，非正式指标复现；详细见 [SERVER](SERVER.md)。
- 本地`/home/jiayu/1_Projects/DirectE2E`；远端`/ada/yjy/DirectE2E`；
  SSH key已验证。实例入口见[SERVER](SERVER.md)。
- 既有实验为4×PPU-ZW810E，98,304MiB/卡；新实例已识别8张PPU-ZW810E；厂商Python3.12.7、
  Torch `2.9.0+ali.10.ppu2.1.0.cu130`，SDK `/ada/yjy/ppu-sdk`。
  项目独立uv venv复用system site packages，没有替换厂商Torch。
- NumPy1.26.4、MMCV1.6.1、MMDet2.26.0、MMSeg0.29.1、
  nuScenes-devkit1.1.11、YAPF0.40.1；项目mmdet3d1.0.0rc4来自官方工程。
  BEVPoolv2设备前向/梯度与模型构建已通过；详见[环境说明](../env/README.md)。
- 共享nuScenes raw/map/CAN只读链接；原生infos 28,130train/6,019val，
  val完整未来5,119，700/150 scenes与官方split一致；train实际2,800 groups。
  R50 nuImages初始化318/318 backbone entries严格加载通过。
- 全train/val标签独立重算最大误差7.67e-6m/4.98e-6m，未来mask匹配；
  val原pickle与indexed记录逐条核对通过。未穷举核对所有sweep文件。

## NAVSIM 数据、训练与官方评分

- 服务器 `/dataset/yjy/navsim` 已具备 131/131 校验包和全部解包标记。四地地图已恢复，
  下载任务遗留的地图失败项以 `map_recovery/exit_status.json` 及真实 metric cache 为准。
- 官方 v1.1 navtrain 共 1,192 logs、103,288 个 token，四帧历史折合 152,495 个不同观测帧、
  1,219,960 个相机路径。navtest 共 136 logs、12,146 个 token 和 142,976 个相机路径。
  全部输入路径存在，历史帧的 lidar2ego 均为单位变换。全量核对文件名，
  实际解码和后轴标签对照在 smoke 样本上执行。[数据审计](../work_dirs/navsim_model_validation/)
- `configs/navsim/bev_planner.json`、`env/navsim/` 与 `mmdet3d/models/navsim_planner.py`
  提供四帧八相机训练和官方评分。项目的 NAVSIM overlay 与 nuScenes 的 Python 路径独立。
  从 Ego Query final EMA 实测严格加载 529 个共享 state_dict 条目，单样本两步反向、
  同一场景重复前向与历史敏感性验证通过。单卡训练保存、EMA 验证和 epoch 边界恢复
  已通过。在两条独立运行路径上，第 4 次更新的验证损失均为 4.3952595；
  EMA 参数最大绝对差 6.68e-7，BN running variance 最大绝对差 3.94（该张量最大值 4718）。
  [保存与恢复记录](../work_dirs/navsim_pipeline_validation/train/metrics.jsonl)。
  batch 1/2 的真实八相机四帧 LSS 所有采样点与独立 float64 参考的最大坐标误差
  均为 1.45e-5 m。[几何核查](../work_dirs/navsim_pipeline_validation/geometry.json)
  官方 navtest 单 token PDM 缓存与 EMA 评分通过，CSV 有效 1/1，score 0；
  权重来自仅 6/4 个训练/验证样本的 smoke。该结果只代表官方评测链路畅通，不代表模型性能。
  [PDM smoke](../eval_results/navsim/smoke_0f206a62842b59b2_wxtj9iq0/verified.json)
- 服务器完整 `work_dirs/navsim/navtrain.sqlite` 按官方日志分为 85,109 个训练样本、
  18,179 个验证样本，SQLite 完整性核验通过。[索引记录](../work_dirs/navsim/index.json)
  四卡以该索引取 64 个训练、32 个验证样本，按正式配置 4 卡 × 2 样本 × 4 次累积
  完成两次更新、EMA 验证和 checkpoint 保存；双卡另核对 17 个验证样本无重复汇总。
  [四卡运行记录](../work_dirs/navsim_pipeline_validation/ddp4/metrics.jsonl)
- Checkpoint 已绑定 resolved visual config 与 SHA256；真实保存/Agent 加载通过，
  mean/std/input_size/grid_config 漂移、缺失 hash 及实际源配置变化均拒绝。
  训练与官方 Agent 特征逐元素相同，轨迹最大差 0。
  [配置绑定验收](../work_dirs/audit_fixes/checkpoint_smoke/agent_verification.json)。
- TF32 前向对照：4 个真实样本、三次重复，最大位置误差 0.000215054 m，
  相对 L2 最高 0.000310414，重复差 0；配置显式开启 matmul/cudnn TF32。
  随后同精度完整完成 200-update 四卡压测，loss/梯度全有限，exit 0、无 OOM。
  [精度记录](../work_dirs/audit_fixes/precision/precision.json)。
- 早期先开展轻量闭环：
  复用已审计的 200-update 证据，构建全量 metric cache，按耗时门槛执行 1,000-update 短训，
  再执行固定子集官方 PDM 抽测。模型与 nuScenes 保持不变。

### NAVSIM 开跑前压测验收

问题是正式四卡训练是否稳定、输入等待是否限制吞吐。固定官方完整索引（85,109 train / 18,179 val）、
源 Ego Query final EMA、seed=0、8 epoch LR 日程、4×2 batch、累积 4 次（global BS=32），
只调整输入缓存/并发。先做 FP32/TF32 前向、checkpoint/Agent 与输入一致性，再做四卡短窗定位
和完整 200 optimizer updates；非有限 loss/梯度、输入不一致、设备错误或 OOM 时停止。

| 配置与范围 | data_time (s/update) | iter_time (s/update) | samples/s |
|---|---:|---:|---:|
| workers=3、prefetch=1、LRU=48；31-update 定位运行的第 11–31 步 | 1.658842 | 3.348061 | 9.5578 |
| **workers=4、prefetch=2、LRU=512；完整 200-update 的第 11–200 步** | **0.570595** | **2.344554** | **13.6487** |

定位运行因输入等待偏高主动停止，不能当作完成的 200-update 测试。最终运行覆盖 6,400 个训练
样本呈现（完整索引随机采样的前 200 次更新），无数值异常、无 OOM，进程 exit 0，未生成训练 checkpoint。
迭代时间取各 rank 最大值并在 optimizer update 边界同步设备；data_time 是四个 microbatch 的
host DataLoader 等待之和，可与上一 microbatch 的反向重叠，不能直接等同设备空闲占比。
最终稳定窗口 iter_time 中位数 2.4683 s，范围 1.7924–2.7175 s。

定位运行第 11–31 步每卡 33 次采样，PPU 0/1/2/3 利用率均值为
55.94% / 70.42% / 53.45% / 69.64%，峰值设备内存 24,547 / 24,547 / 25,998 / 25,998 MiB。
最终压测 PPU 0/1/2/3 利用率均值为 **88.05% / 88.00% / 92.17% / 86.46%**，
来自厂商 nvidia-smi 每 2 秒采样，按第 11–200 次更新时间戳筛选，每卡 222 次。
各卡峰值设备内存为 24,678 / 24,678 / 26,128 / 26,128 MiB（每卡容量 98,304 MiB）。

按 21,280 次更新外推，训练 **13.86 h**；20 个验证 batch（全四卡共
160 样本，11.431 s）外推八次完整 val 为 **2.89 h**，
预计合计 **16.75 h**。单 epoch 训练 **1.73 h**，含验证 **2.09 h**，
均超过用户的 1.5 h 门槛，因此轻量闭环固定 1,000 updates。
这是当前 PPU/存储条件下的估计，不含 checkpoint I/O；
验证使用短窗且含启动开销，不能当作完整 epoch 实测。

缓存按尺寸/内参/畸变精确值复用，未改变任何 remap 或归一化运算；8 个真实样本、256 张图的
映射、内参与全部训练/Agent 特征逐元素相同。随机 512 个 index 样本中只有 5 组内参/畸变，
不支持将改善单独归因于 LRU 扩容；并发/预取、缓存温度及短窗长度共同影响前后比较。
两次训练相同前 31 次更新的 rank0 loss/grad norm 最大差为 7.96e-05/0.00265，
不把底层并行训练当作 bitwise 复现；预处理张量一致性是另行直接核验的结论。

[完整压测汇总](../work_dirs/audit_fixes/navsim_benchmark_200/benchmark.json)
· [逐步日志](../work_dirs/audit_fixes/navsim_benchmark_200/metrics.jsonl)
· [利用率原始数据](../work_dirs/audit_fixes/navsim_benchmark_200/utilization.csv)
· [I/O 前后对照](../work_dirs/audit_fixes/io_comparison.json)
· [预处理逐元素验证](../work_dirs/audit_fixes/rectification_parity.json)。

### NAVSIM 轻量闭环验收

2026-12-07 核对本地与服务器旧压测源码哈希、模型、正式配置和旧运行证据一致；
在现有底座仅新增 update 受限训练、官方全量缓存的并行 worker 与覆盖汇总、每 log 中部 token
抽测、轨迹审计和 Agent 哈希回归单测。不改模型或原预处理。真实训练 checkpoint 旧哈希核验
已通过；新增 `env/tests/test_navsim_visual_hash.py` 正/负两分支的单测在服务器 exit 0。
`work_dirs/navsim/light_acceptance/hash_test.log`。

固定完整索引、seed0、4×2×4、源 Ego Query final EMA、原 8 epoch LR 日程和 TF32 开关，
只限制 1,000 次 optimizer update；每 100 步记录全 rank 训练平均 loss 和梯度范数，
非有限 loss/梯度、设备错误、OOM 或覆盖失败时退出，不继续 PDM。
停止后完整 EMA val（18,179 样本），同一个 checkpoint 包含 raw、EMA，
partial_epoch 标记且拒绝 epoch 边界恢复。评测固定每个官方 log 中部一个 token，共 136；
以官方评分 CSV 及轨迹审计验证有限性、尺度、覆盖和均值。
缓存使用官方 CPU process pool，先单 token 验证，正式 8 workers；
与 GPU 短训独立运行，节省等待时间。仅在两者均成功后进行子集评分。

服务器运行入口 `work_dirs/navsim/light_acceptance/run.sh`。短训、单 token cache probe、
全量 cache 均 exit 0。短训真实完成 1,000 optimizer updates / 32,000 样本呈现，
训练耗时 2,072.48s，完整 val 与保存耗时 1,024.26s，总计 3,096.75s。
10 个 100-update 全 rank 窗口 loss 从 5.54438 降至 0.71541；总体 train loss=1.86003，
终点 EMA val loss=5.80896、ADE=10.17697m、FDE=18.80477m（18,179 样本），
未计算中途 val，不把单点描述为趋势。每步有限性检查通过，独立核验两组各 558 个 state_dict 条目
全部有限、Adam step 全部为 1,000。Checkpoint SHA256=
043d3623bd460b4478412360ec0957684a73a09200a54fdc686192ce10efddf8，
位于服务器 `work_dirs/navsim/light_acceptance/train/step_1000.pth`。
[训练验收](../work_dirs/navsim/light_acceptance/train/verified.json)。
本次 EMA 另以 cuDNN TF32 固定开启、仅比较 matmul TF32 两态，4 个真实样本三次重复，
最大 XY 差 0.000351667m、航向差 0.000133246rad、相对 L2 0.000423818、重复差 0，
所有输出有限，继续启用已审计精度。
[隔离对照](../work_dirs/navsim/light_acceptance/tf32_matmul_isolated.json)。

全量官方 cache（8 workers）已验证 12,146/12,146，缺失/失败/额外均为 0，
耗时 4,570.28s；服务器 `work_dirs/navsim/metric_cache/navtest`，独立于模型，可复用。
[缓存验收](../work_dirs/navsim/metric_cache/navtest/verified.json)。
固定 136-token [清单](../work_dirs/navsim/light_acceptance/tokens_preselected.json) 已预选并保存，
与最终评分清单逐字节相同（SHA256 99bd0fa42e8a51148bc06430ddfb8a75612766d1279eb7b9d2f50b0f128108c8）。
**官方 PDM 及整个 pipeline 均 exit 0，轻量闭环工程验收完成。** 抽测耗时 225.07s，
136/136 有效，平均 PDMS 0.509529；NC 0.860294，DAC 0.860294，EP 0.287577，
TTC 0.845588，Comfort 0.816176，Driving Direction Compliance 0.981618。
CSV token 覆盖及全部子项均值独立重算通过，EMA 评测 checkpoint 哈希与训练审计一致。
136×8×3 轨迹全部有限，最大位移 3.81489m、终点位移均值 2.54779m、最大步速 1.72827m/s，
无坐标尺度爆炸；EP 较低，说明短训 EMA 进度尚不充分，不能将工程通过当作模型性能达标。
[评分验收](../eval_results/navsim/light_acceptance/navtest_balanced_subset_txwyas2x/verified.json)；
[官方 CSV](../eval_results/navsim/light_acceptance/navtest_balanced_subset_txwyas2x/2026.12.07.10.06.01.csv)。
短训、精度、缓存元数据、评分及 token/轨迹均已取回本地；大 checkpoint 和全量 cache 保留服务器。
该轻量闭环没有执行完整 8 epoch 或全量 PDM；后续 V2-A 运行见下节。
具体命令见 [env](../env/README.md)。

### NAVSIM V2-A 后台正式训练

2026-12-08 三门禁完成后，用户明确授权将 w_seg 改为 10.0，提交快照后后台连续训练 8 epoch。
训练已完成；用户随后要求推理并计算 PDMS 及其分项。
现有 SummaryWriter/TensorBoard 2.20.0 可用，未安装依赖或改动厂商 Torch/NumPy。
rank 0 每 20 步写完整有效 batch/DDP 汇总训练指标，验证每 epoch 写全量指标（含总路程比）。
CPU 四 rank 的 NaN/Inf/验证进度注入测试均通过，所有 rank 正常同步退出、stop_status 与
TensorBoard 故障事件持久化；Epoch 1 低进度不停止，Epoch 2 的 0.60 放行、0.59 熔断。
正式训练已用 nohup/setsid 脱离启动，launcher PID 94640；监控仅到第 100 update。
源码快照 commit=`cc9be593d8c9ae249ebc9651f139aca21e8d7685`，396 个运行源码文件与提交一致。
输出 `/ada/yjy/DirectE2E/work_dirs/navsim/v2a/full_train`，日志 `train.log`，TB `tb/`，
启动 PID 在 `launcher.pid`，完整源码归档/文件哈希与实验协议在同目录。
前 100 updates 核验已通过。服务器完成标记及末轮日志确认训练完成 8 epoch、21280 updates，
EMA 连续更新 21280 次；训练进程已退出。最终 checkpoint `epoch_8.pth` 同时含 raw、EMA 和优化器，
SHA256 为 `66870c592db31484b48548d52f72a90f674bc0fc394f8c0cf20c6adfb24c0c9e`。
末轮 EMA 在 18179 个 navtrain val 样本的 ADE/FDE=0.714404/1.701936 m、minADE=0.239410 m，
总路程比 0.990995；训练期辅助感知头在同验证集上 vehicle IoU=0.551641、drivable IoU=0.850354、
vehicle center recall=0.858789、vehicle speed error=1.055214 m/s（这些为辅助头实测，不是独立冻结线性探针，也不是官方 navtest PDMS）。
配对防捷径诊断与独立冻结 BEV 线性探针（`env/navsim/diagnose_v2a.py`）尚未执行。
按用户要求，以最终 EMA、官方 NAVSIM v1.1 navtest、既有官方 metric cache 和物理 4–7 卡
完成四分片评分（`legacy` 原始选轨公式）：12146/12146 token 有效，四分片 exit0，最长耗时 3200.43 秒，合并及核验通过。
PDMS=0.8736957934；NC=0.9867446073、DAC=0.9531533015、EP=0.8105298811、
TTC=0.9544706076、Comfort=0.9996706735、Driving Direction Compliance=0.9816400461。
该官方评分器的方向合规权重为 0；总分逐条复算最大差 0。逐 token 选轨与 raw 最终层所选候选
位置差为 0、航向最大差 2.39e-7 rad；所有 raw 记录数量和 token 覆盖通过。
对全部 12146×64 条已保存提案执行官方 PDMS 精确逐条评分（与官方 merged CSV 最大差 `3.96e-8`，表存服务器 `eval_results/navsim/v2a/final_ema_pdms_raw/all64_pdm_table.npz`）核查发现：
64 提案 Oracle 天花板为 PDMS=0.985953（NC=0.999918、DAC=0.999588、EP=0.967722、TTC=0.999259、Comfort=1.0）；
原 `legacy` 公式因 `log_softmax(z_im)` 尺度远大于安全/进度项（前 10 模仿候选内 std=0.533 vs 安全项 0.013–0.023），93.22% 帧直接退化为纯模仿 top-1（0.871909）；
同时全部 713 个 `EP<0.01` 帧均为 `DAC=0`（569）或 `NC<1`（155）触发官方清零，安全帧（NC=1 且 DAC=1，11412 帧）中位 EP 为 0.8853；此外 `z_safe` 普遍过度自信（尤其 DAC 温度高），且训练期 EP 目标在 `gt_dist` 处截断导致高于人类速度的提案被压平。
已先将 0.8737 评测及 raw 审计提交为 commit `0b682014c91e70006487d3dd4e54e067387dde88`，随后在不重训、不改 checkpoint/视觉哈希的前提下，在 `score_proposals(..., mode)` 中提供三种模式（`expected_pdms` 默认 / `calibrated_pdms` / `legacy`）：
- **主汇报锚点（零测试集拟合 `expected_pdms`，默认）**：按官方公式构造 `T=1.0` 期望 PDMS 对数加路线一致走廊（`0.01*log_im + 0.2*min(log_im+4, 0)`，无长度先验、无 `navtest` 调参），在全部 12,146 token 上达 **PDMS=0.8863**（+0.0126；NC=0.9898、DAC=0.9583、EP=0.8243、TTC=0.9630、Comfort=1.0000、DDC=0.9793）。
- **探索性上限对照（`calibrated_pdms`，commit `5bc6a80`）**：引入温度去饱和（`T_dac=2.5, w_dac=1.5`，其余 `T=1.5`）及 5 m 阈值进度先验（`0.25*log(max(length, 5.0))`），经 `env/navsim/rescore_pdms_raw.py` 调用官方 `pdm_score` 完整复算并取回本地（`eval_results/navsim/v2a/final_ema_pdms_calibrated/`）达 PDMS=0.8899923267（+0.016297；NC=0.9878972501、DAC=0.9628684341、EP=0.8337769807、TTC=0.9563642351、Comfort=0.9999176684、DDC=0.9755063395），按 136 log 分组 5 折全部正增益（+0.0136 至 +0.0203），严格折外嵌套网格选参 OOF PDMS=0.888018（仅单参数 `w_im=0.01` 为 0.8850）。因 `T_dac/w_dac/w_len` 探索参考过 `navtest` 136-log 表（而非严格在 `navtrain-val` 拟合），该分数仅作探索性参考，**对外主锚点固定为零拟合 `expected_pdms` = 0.8863**。
- **短板 1（DDC 监督缺口）**：压低 `w_im` 时唯独 DDC 相对纯模仿（0.9817）下滑至 0.9744–0.9793，因原 5 维 `z_safe` 无显式 DDC 顺行监督。
`legacy` 模式对 12146 帧选轨索引零偏差（最大分数差 `3.81e-6`）；受保护物理 PPU 4 在线 `DirectE2EAgent(scoring_mode='calibrated_pdms')` 对 `a03faf9254a55468` 端到端实测得 0.949462（原 legacy 为 0.0），与重算轨迹最大位姿差 `1.53e-4`（TF32 量级）。
上述完整 raw 诊断、校准边界与双数据集修复见 [NAVSIM_V2A_RAW_ANALYSIS.md](../reports/NAVSIM_V2A_RAW_ANALYSIS.md)。

### DirectE2E 纯规划独立基础配置与双数据集 DDC 修复（`configs/e2e/`）

按用户要求在既有仓库目录内完成 nuScenes 与 NAVSIM 纯规划适配（不新增根目录文件夹，不继承 `configs/bev_planner.py`，不放在 `configs/bev_next/`），严格遵循 DirectE2E 核心原则（**零目标检测、零语义分割辅助头与监督**），并针对上述 DDC 缺口与校准边界同步更新两套脚本：
- **nuScenes（`configs/e2e/nuscenes_base.json`）**：无 `w_det`/`w_seg`、`num_quality=6`、`scoring_mode='expected_pdms'`、`detach_history=true`、`per_device_batch_size=8`（4×8=32，`accum=1`）；模型与损失薄封装 `mmdet3d/models/nuscenes_e2e_planner.py`、`mmdet3d/models/fbbev/planner_head/nuscenes_e2e_losses.py` 直接复用已验证模块。`env/e2e/` 使用 `IndexedSerializedInfos`（mmap 零拷贝）与静态 `sensor2ego` 外参；`lane_dir` 采用非路口 `LANE` 专属 `3.5 m` 宽栅格化与像素级多方向冲突屏蔽（`dot < 0.7071` 置零），`ddc_loss` 沿真实轨迹运动切向 `headings(final)` 反传；同时修复停车 `EP` 蠕行偏差（`gt_dist < 2 m → ep=1`）、`EP` 改用 `BCEWithLogits` 与二值头 `0.02` 标签平滑、复用 `geo`/`ddc_out` 并跳过 TTC 冗余 SDF、合并 3 层匈牙利单次 CPU 同步。
  - 此前 5 维无检测/分割版本（commit `e3fd863`）已在服务器受保护物理 PPU 4–7 通过最小验证（`env.e2e.smoke_verify` 及 4 卡 DDP 2 步 `env.e2e.train_nuscenes`）。
- **NAVSIM（新增独立 `configs/e2e/navsim_base.json`，保留历史 `configs/navsim/bev_planner_v2a.json` 不改）**：`use_aux_heads: false`、`num_quality: 6`、`scoring_mode: "expected_pdms"`、`detach_history: true`、`per_device_batch_size: 4`；同步接入上述全部数学与算力修复，`env/navsim/build_v2a_cache.py` 新增 `--lane-dir-only` 支持在既有 103,288 帧缓存上增量补写 `lane_dir.npy` 避免全量重建，`v2a_data.py` 在无辅助头时跳过加载 `semantics`/`det_boxes`，并保持对 5 维历史 `epoch_8.pth` 的严格加载兼容。
- **NAVSIM 重训及评分（2026-12-09）**：`configs/e2e/navsim_base.json` 从 nuImages 初始化的 8 epoch 训练已完成，21,280 次更新、EMA 21,280 次，训练 commit `69c17b70ff282d1afa982614f94845134613f446`，最终验证覆盖 18,179 样本，ADE 0.876928、FDE 2.063991、进度比 0.995913。`work_dirs/e2e/navsim_base_train/epoch_8.pth` SHA256 `9626c18b652694bf38f2461e438b5ffc9d01bb8da608e833bbba70616d49eac8`。TensorBoard 两次训练日志均已写入，比较服务见 SERVER。Final EMA 的官方 navtest 单 token 预检通过；Final EMA 官方 navtest 4 分片评测已完成并合并，12146/12146 有效：PDMS 0.88412018、NC 0.98353367、DAC 0.96805533、EP 0.82345608、TTC 0.94631978、Comfort 1.0、DDC 0.97752346。四分片均 exit 0；三层各64候选、质量/模仿 logits、分数与选轨 raw 留在服务器 `eval_results/e2e/navsim_base_final_ema_pdms_raw/`。独立 CPU 审计全体 token 与选中轨迹及官方公式通过，最大航向误差 1.79e-7 rad；逐帧 CSV、汇总与审计已取回本地同路径。与旧 V2-A expected_pdms 0.8863 的对照存在模型及训练变化，不能单独归因辅助头。
- **NAVSIM DirectE2E Step 1 全量 64 提案诊断（2026-12-10）**：纯 CPU 运行 `env/navsim/eval_all64_pdms.py`（commit `fdfc363`）生成服务器 `eval_results/e2e/navsim_base_final_ema_pdms_raw/all64_pdm_table.npz` 与本地 `all64_diagnostic.json`（最大 CSV 误差 `5.96e-8`）。64 提案 Oracle 天花板达 **0.98457**（NC 0.99984、DAC 0.99951、EP 0.96440、TTC 0.99909、Comfort 1.0）；零拟合探索显示空间邻域共识（`nb_s0.5_a0.5`: 0.88521，TTC +0.69%）与降低 DDC 权重（`w_ddc=0.25`: 0.88549，DDC 不降）有效，零拟合理论组合 `zero_fit_combo_no_len` 达 **0.88612**（DAC 0.97011），而旧 V2-A 长度先验 `calibrated_pdms` 在本模型上回落至 0.87659。
  同一批 navtest 的 12,146 帧 × 64 条末层候选，逐条按官方 v1.1 PDMS 计零分。复算各自的候选表，带检测/分割监督的 V2-A 为 96,337/777,344（12.3931%），无检测/分割的 Base 为 128,600/777,344（16.5435%），Depth 为 125,588/777,344（16.1560%）。
- **NAVSIM DirectE2E Step 2 零泄露 `navtrain-val` 校准与重排器（2026-12-10）**：在物理 PPU 4–7（与 nuScenes 并行，峰值仅 1,618 MiB）完成 `env/navsim/dump_val_all64.py` 导出 18,179 `navtrain-val` 样本（`ep8_ema / ep8_raw / ep7_ema`），随后纯 CPU 运行 `env/navsim/fit_val_calibrator.py`（5 折按 214 log 分组，零 `navtest` 调参）：Method A（`unbiased_ls + ddc_soft_guard_0.1 + rel2.5 + w_dac=1.3`）经官方 `pdm_score()` 12,146 样本全量复算达 **0.88480**（+0.00068，DAC 0.96929、EP 0.82373、TTC 0.94673、DDC 0.97711，证据取回 `eval_results/e2e/navsim_base_exp2_verified/`）；46 维 MLP 重排器过拟合 proxy（val 0.9266 → navtest 0.88389）；同锚点集成（`ep8_raw/ep7_ema`）在 val 仅 +0.00033 未达阈值。持续实验记录见 [NAVSIM_DIRECTE2E_EXPERIMENTS.md](../reports/NAVSIM_DIRECTE2E_EXPERIMENTS.md)。
- **nuScenes DirectE2E 6 维重训完成（2026-12-10，已修复 EMA/BN 失配）**：此前 `work_dirs/e2e/nuscenes_base_train`（commit `fdfc363`）在第 2 轮末因 EMA 验证 `progress_ratio=0.376449` 触发 `<0.60` 自动止损；对照诊断实证原始 `model` 健康，根因是无预热固定 `ema_decay=0.999` 叠加直接拷贝 `model` BN 缓冲导致非主干 BN 最高 ~700× 方差失配。已在 `env/e2e/train_nuscenes.py` 完成四项修复并在 `work_dirs/e2e/nuscenes_base_train_v2` 完成干净 12 epoch / 10,548 步连续训练（`completed.json` 已落盘）。Final EMA（`epoch_12.pth`，SHA256 `de19bf656c2e50895078a1e554a0686ae47b4dcd8ac65c9cb30a70b750071a6e`）全量验证（6,019 token / 5,119 完整 3s）：原生 BEV-Planner 协议 Avg L2=`0.627686 m`（1/2/3s `0.300642/0.588085/0.994332 m`）、CR=`0.364655%`、CCR=`0.664192%`；训练内几何口径 3s CR=`1.230709%`、DAC=`97.694862%`、DDC=`99.081904%`、minADE=`0.230367 m`、总路程比=`1.033706`；不同碰撞口径不混用。产物已取回 `eval_results/e2e/nuscenes_base_v2_final_ema/`。另完成 `epoch_10.pth` EMA（SHA256 `e2b0aba78e69b59b72361c96ef35240c7bcb6eb00f0c65cea72d92fd1db961f7`）全量评测（`eval_results/e2e/nuscenes_base_v2_ep10_ema/`）：原生 Avg L2=`0.588453 m`（1/2/3s `0.2911/0.5519/0.9223 m`）、CR=`0.371166%`、CCR=`0.722797%`，训练几何 3s CR=`1.250%`、DAC=`97.812%`、minADE=`0.2291 m`、路程比=`1.0209`。
- **双数据集零重训深度诊断、尾帧前缀审计与 `val_replay` 适配（2026-12-10）**：
  - **统一零拟合选轨验证（`env/e2e/eval_unified_scoring.py`，`eval_results/e2e/unified_scoring_audit.json`）**：nuScenes 上默认 `expected_pdms` 相对同权重纯模仿 top-1（`0.5291 m`）多出的 `+0.0986 m` L2 中，66.7% 来自 695 帧静止帧蠕行（GT `0.03 m` → 选轨 `2.60 m`，53.5% > 1m）。`w_ddc=0.25` 在双数据集全指标正向（nuScenes `0.6226 m` / NAVSIM `0.88549`）；零拟合 `unified_zero_fit`（反平滑+`w_ddc=0.25`+邻域共识+相对走廊+静止EP中性）将 nuScenes 静止均长压回 `0.48 m`、Avg L2 降至 `0.5552 m`（原生 CR `0.417%` / CCR `0.651%`、几何 CR `1.13%` / DAC `97.85%`），NAVSIM 保持 `0.88385`（NC `0.9842` / TTC `0.9486`）。生产默认选轨暂保持 `expected_pdms`。
  - **nuScenes 场景尾帧截断审计与前缀部分打分（`env/e2e/eval_nuscenes_prefix_tail.py`，`eval_results/e2e/nuscenes_prefix_tail_audit.json`）**：nuScenes `train` 含 3,500 帧（12.44%）1–5 步截断尾帧（均速 `4.97 m/s`，直行命令从 `69.9%` 畸变至 `95.9%`，98 帧行驶车误触发静止 EP）+ 700 帧 0 步空尾帧；NAVSIM 为 0% 截断。推理端模型未学会在尾帧乱刹车（150 帧空尾均速 `5.47 m/s`、预测 3s 均长 `16.70 m`；750 帧截断尾帧前缀 L2 1s/2s=`0.2909/0.5796 m`、前缀 CR=`0.000%`、DAC=`99.20%`、DDC=`100.00%`；5,869 全非空帧可用时距均 L2=`0.5894 m`、原生可用时距 CR/CCR=`0.318%/0.647%`，因含短时距尾帧不与 5,119 完整口径混比）。另核查 nuScenes 训练缓存含 87 帧 `ego_sdf < 0`（最深 `-27.36 m`）致训练期 `road_loss` 多次暴雷至 `11–20`、`grad_norm` 飙至 `745.9`（NAVSIM 缓存为 0 帧）。
  - **双数据集配对 Blind Test（`eval_results/e2e/{nuscenes,navsim}_base_diagnostics/verified.json`、`eval_results/navsim/v2a/diagnostics_paired_depth/verified.json`）**：确认强视觉依赖、排除自车速度捷径。`nuscenes_base`（全 6,019 帧 / 5,119 完整）normal / image_shuffle / image_zero / ego_blind / bev_blind 几何碰撞 `1.23% / 10.20% / 30.26% / 1.43% / 28.83%`、DAC `97.69% / 78.32% / 62.19% / 98.12% / 76.19%`、Avg L2 `0.628 / 1.295 / 6.191 / 1.556 / 3.549 m`；`navsim_base`（1,000 分层 token）normal / image_shuffle / image_zero / ego_blind / bev_blind 碰撞 `2.5% / 23.3% / 23.5% / 4.9% / 25.3%`、DAC `98.16% / 57.62% / 51.40% / 96.80% / 70.70%`、ADE `0.920 / 2.986 / 2.715 / 4.505 / 4.829 m`（同 1,000 token 下含 det+seg 的 `bev_planner_v2a` normal 碰撞 `1.2%` / ego_blind `2.4%`）。
  - **双数据集深度分布与 LiDAR 深度审计**：零辅助头且 `loss_depth_weight=0` 导致深度网络在双数据集均塌缩为近均匀分布——`nuscenes_base`（602 帧 / 2,243,403 有效 LiDAR 块）熵 `4.487/4.771 nats`、`93.6/118` 有效桶、峰值 `4.68%`、期望深度 `31.90 m`、LiDAR `MAE=20.94 m` / `AbsRel=3.390`（车辆前景 `21.11 m`，对比有纯几何深度监督的 `bev_planner_fb_mmp` `MAE=2.67 m`）；`navsim_base`（200 帧）熵 `4.404 nats`、`86.2/118` 桶、峰值 `5.75%`、`31.63±3.84 m`，而含 det+seg 的 `bev_planner_v2a` 即使无显式深度监督也被隐式压尖至 `3.503 nats`、`42.8/118` 桶、峰值 `19.18%`、`21.32±8.41 m`。
  - **双数据集冻结 BEV 线性探针（514 参数 1×1、2 epoch、global BS=8、严格冻结）**：`nuscenes_base`（全 28,130 train / 6,019 val）`drivable_iou=37.69%`、`vehicle_iou=0.00%`；`navsim_base`（stride=8 10,639 train / 全 18,179 val）`drivable_iou=38.71%`、`vehicle_iou=0.00%`（`p>0.20` 仅 `0.0004%`）。结果已统一沉淀至 [NAVSIM_DIRECTE2E_EXPERIMENTS.md](../reports/NAVSIM_DIRECTE2E_EXPERIMENTS.md)。
  - **`val_replay` 已部署 nuScenes 无深度/深度版与 GTRS 全功能兼容（2026-12-11）**：`configs/e2e/nuscenes_base.json` 的“训练版本”可选原无深度 `nuscenes_base_train_v2` 与深度+尾帧过滤 `nuscenes_base_train_v3_depth_filter`（默认）；`configs/e2e/nuscenes_gtrs_scorer.json` 对应 `nuscenes_gtrs_scorer_train`。三个训练版本各自提供 12 epoch × EMA/raw 的24项权重，“显示历史权重”仅展开当前版本的各轮。DirectE2E 按每个训练目录已有 `resolved_config.json` 加载并严格校验 checkpoint 内配置，保留源 config 名供显示；不把当前深度配置套到旧权重，也不新增历史模型配置副本。已接通64候选、选中6维质量概率、六相机/地图/目标/伪GT回放、x/y归因、剪贴板JSON、独立归因补算和自包含离线HTML，保留原3模型及旧无深度全量任务 `d9d9a86e096542329193f0442e55975e`（150场景/6019帧）。训练版本路由另通过旧无深度 EMA/raw、深度 EMA、GTRS EMA 各40帧设备验收；5项回归及浏览器版本/epoch/EMA/raw提交参数检查通过，原无深度实际 depth weight=0、尾帧过滤=false。证据 `work_dirs/val_replay/training_versions/`，未新跑全量回放。
    新两模型的最终 EMA/raw 各通过 `scene-0003` 全40帧功能验收，实际单进程设备节点逐一为物理4/5/6/7；固定同一BEV的独立头选轨/全部候选/质量最大差均0，3帧/组手算Input×Grad最大差6.33e-8。重复视觉前向本身有微小波动（3帧隔离中BEV最大差0.002764），不能宣称跨前向逐位复现；补算固定原保存候选索引，分别设选轨5mm、全部候选5cm、质量概率0.002上限，超限拒写并记录实际误差与重新打分索引。最终四组补算选轨最大差1.023mm、候选3.970mm、质量0.000192，均通过；归因解释为固定离散索引后的轨迹坐标梯度，不代表GTRS打分器的选轨决策归因。两模型沿用相同固定色标0.0005715。
    四组浏览器验收共解码960个相机记录，播放、逐帧、尾帧无未来GT、全部图层、双轴逐格max及真实剪贴板通过，场景归因只请求一次；两份EMA离线HTML各240张图全部解码且与在线图层逐值一致，无网络请求。配置/权重/源码/标注/锚点绑定、错误EMA/raw归因、错误候选索引、非有限网格、部分覆盖与设备保护回归通过。证据 `work_dirs/val_replay/depth_gtrs_compat/`（最终数值在 `current/`），图件和离线回放在 `figure/e2e/val_replay_compat/`。本次是功能验收，未重新执行两个新模型的全量6019帧回放推理或正式指标评测。
- **NAVSIM v1 TOAD-on-`navsim_base` 推理评测及实现审计（2026-12-10）**：
  - **旧全量错误结果已删除**：`eval_results/e2e/navsim_base_toad_e2e/` 已于 2026-12-11 在本地与服务器删除，各 17 个文件；不保留其旧指标。已确认的三个错误为 self-attn K/V 使用错误层内张量、遗漏最终位移残差、运动学逆解首步加速度少乘 2。修复后有效基准及原因证据保留；清理清单位于 `work_dirs/e2e/navsim_depth_scorer/cleanup_local.json` 与 `cleanup_remote.json`。
  - **修复版实现**（`env/navsim/toad_e2e.py`，SHA256 `67eef8fa61cc50f826b889afa29d952a52f7839ccb83ed4c725d2d45e6ebf1c8`）：在 `forward_with_context` 用与原生逐行一致的融合函数重算每层真实 K/V；候选轨迹统一解释为 Layer 1 输出/最后一层输入空间，输出位姿 = 输入 disp + `layer.displacement(q_out)` 并取原生 heading 头；`proposals_to_controls` 改为 `bicycle_rollout` 的精确递推逆解（首步 `2(v_mid-v0)/dt`，后续沿用上一段末速度）。
  - **修复验证（136-token 平衡子集，物理 PPU 4）**：harness 与原生头输出逐元素一致（max 差 0）；`score_fn(native L1 poses)` 与原生分数最大差 `2.43e-4`、输出位姿最大差 `2.33e-4 m / 6.84e-4 rad`；合成匀加/减速往返最大位置误差 `9.54e-7 m`，首步加速度精确恢复；真实 native 输出往返 `ADE=0.1212 m / FDE=0.2659 m`（均值；残差来自轨迹方向与航向插值不自洽，属模型输出固有）。
  - **修复后仍为负收益，不跑全量**（`eval_results/e2e/navsim_base_toad_e2e_fixed_benchmark/benchmark_136/`）：同一 136 token 上 baseline PDMS `0.89958`、`bicycle_smooth` `0.86660`、`fixed_toad_ctrl_i5` `0.87116`（替换率 `52.9%`；NC `0.9926` 持平，DAC `0.9779→0.9485`、EP `0.8296→0.8025`、TTC `0.9559→0.9485`）。逐帧配对：72 个替换帧代理分平均 `+3.019`、真实 PDMS 平均 `-0.05370`（23 改善 / 29 恶化 / 20 持平），代理增益与 ΔPDMS 相关系数 `-0.260`；18 个基线已为 `1.0` 的帧被替换（17 个仍为 `1.0`、1 个跌至 `0`，平均 `-0.0556`）；5 帧跌至 0（代理增益 `4.7–21.8`），仅 1 帧从 0 恢复到 `0.9825`；64 个保留帧与基线逐位一致（Δ `3.3e-7`）。结论：打分器在原生 64 提案流形上已精确，但 CEM 仍能靠离流形轨迹刷高代理分并系统性降低真实 PDMS，属同源有偏打分器的 Reward Hacking 与结构性失配；后续精力应放在训练侧（深度监督、放开历史梯度、静止 EP/DDC 与数据清洗），不再投入 TOAD 推理侧。
- **深度监督与打分器实验**：
  - **nuScenes DirectE2E 深度监督 + 截断尾帧过滤重训**：`configs/e2e/nuscenes_base.json` 启用 `loss_depth_weight=0.5`（当前帧 6 相机 LiDAR 16×16 块级最小深度 BCE）与 `filter_incomplete_train=true`（训练集过滤至 23,930 完整 3s 帧，747 steps/epoch × 12 = 8,964 steps；验证集保持 6,019 全量）。`work_dirs/e2e/nuscenes_base_train_v3_depth_filter/` 的完成标记确认 12 epoch、8964 更新及连续 8964 EMA 更新。Final EMA checkpoint SHA256 `03650631d041fc746e629d6bc3f08d06cf78bffeff10c43ae51649faf3309b6d`；已完成 6019 帧独立推理和原生足迹计分，每帧只计可用的整秒时距。1/2/3 秒分别为 5719/5419/5119 帧，L2=0.284469/0.536797/0.904795 m，CR=0.034971/0.129175/0.527447%，CCR=0.157370/0.442886/0.918148%；各时距均值 L2=0.575354 m、CR=0.230531%、CCR=0.506135%。仅完整 5119 帧按三时距平均为 L2=0.574575 m、CR=0.234421%、CCR=0.501400%。不足 1 秒 300 帧不计入整秒指标；各时距样本集合不同，不能直接与完整帧口径混比。token、选轨、权重与 L2 独立复算通过；逐帧计分和汇总取回 `eval_results/e2e/nuscenes_v3_depth_filter_final_ema/`，原始推理 NPZ 保留服务器。训练内几何碰撞口径与原生 CR/CCR 不同。
    与 `bev_planner_fb_mmp.py` 的原生评分逐 token 核对，完整未来 5119 帧集合完全一致；后者三时距均值 L2/CR/CCR 为 1.969420 m/2.142346%/1.178616%。两模型结构、输入（新模型使用自车状态）、训练及监督均不同，且仅单种子，不能将差异归因于某一改变。
  - **nuScenes 深度版冻结 BEV 探针已完成（2026-12-11）**：`configs/e2e/nuscenes_base.json` 的上述最终 EMA（`03650631…`）沿用 Exp 7 的 514 参数 1×1、seed0、Adam 1e-3、global batch8、未加权 BCE、0.5 阈值；全 28,130 train × 2 epoch / 7,034 次更新、全 6,019 val，主模型冻结。Map / drivable IoU=**43.982927%**（原无深度版 37.689769%，+6.293158 个百分点），Veh IoU=**0%**（<15 m、15–30 m、≥30 m 均为0）。固定线性探针下道路读出提高、车辆未见提高；主训练同时改变深度监督与尾帧过滤，不能单独归因深度。原生四卡首步后停滞、单卡慢尝试均停止且无有效指标；最终在物理4–7使用同平均公式的 Gloo CPU 梯度通信，四卡两步参数一致，完整运行 exit0、冻结断言及514参数有限性通过，进程已退出。运行前加入的可选 GTRS 路由（本地提交 `8c2fcd9`）未被 base 启用，实际模型哈希与运行前 batch8 预检一致，有效 base 模块及 `_move` 的 AST 等价核查通过。53个结果/日志/探针权重/源码证据文件已取回并逐项 SHA256 核对，位于 `eval_results/e2e/nuscenes_v3_depth_filter_probe/`；原实验报告仅追加第7节，既有58,791字节前缀保持不变，校验见 `report_append_verified.json`。 同标签 CPU 补查：车辆正格子占比 train=2.535526%、val=2.304554%（val 2,272,643 个正格子），哈希与原探针一致。原评测未保存预测前景计数/概率/PR或阈值扫描，不能认定全部预测为背景，更不能把零 IoU 直接解释成无车辆信息；深度监督与车辆定位的因果关系尚未建立。证据 `label_balance.json`，报告仅追加解释边界，原有文字保留。
  - **NAVSIM DirectE2E 深度监督重训（commit `17f6b8f`）**：新增 `configs/e2e/navsim_depth.json`（与 `navsim_base.json` 仅差 `visual_config` 自指与 `loss_depth_weight=0.5`；另建文件以免改变 base 的 visual identity 哈希、破坏 `epoch_8.pth` 校验）。监督与 nuScenes 相同：当前帧（history −1）MergedPointCloud 经 identity lidar2ego 投影到 8 个已去畸变相机，16×16 块最小深度（1–60 m）BCE，仅训练集加载深度、验证不变；`TRAIN_PARTS` 新增 `depth`。样本检查：每相机有效块 79–99%，中位深度 ~9–10 m，cam_f0/l0/r0/b0 叠加图与车辆/路面/建筑对齐。单卡 two-step gate exit 0。正式 4×(4×2 accum)=32 的训练完成 8 epoch、21,280 更新及连续 21,280 EMA 更新；`work_dirs/e2e/navsim_depth_train/epoch_8.pth` SHA256 `1bd1c6420dda9a36cf94c813dfe6f05b4c8fd76569ff06272164ebc87186938c`。最终验证覆盖 18,179 样本，ADE=0.875916、FDE=2.067327、路程比=0.994862。Final EMA 官方 navtest 四分片评分完成，实际设备节点限于物理 PPU 4–7；12,146/12,146 有效，`expected_pdms` 为 0.881682，基线同 token 为 0.884120。NC/DAC/EP/TTC/DDC 分别为 0.985715/0.962045/0.820861/0.950189/0.978182，基线为 0.983534/0.968055/0.823456/0.946320/0.977523。独立评分公式误差 0，选轨坐标差 0、航向误差 ≤1.20e-7 rad；6 个取回文件 SHA256 与服务器一致，逐帧与配对结果在 `eval_results/e2e/navsim_depth_final_ema_pdms_raw/`，原始 64 候选留在服务器。本轮已补测配对深度精度及全量候选评分，见下一条；单种子对照仍不能外推普遍因果收益。
  - **NAVSIM 深度差异与三个 scorer 实验已完成（2026-12-11，不重训）**：214 个 navtrain-val log 的固定 1,069 帧、5,555,807 个有效 16×16 LiDAR 深度块，base/depth 期望深度 MAE=19.9861/2.0421 m，AbsRel=2.83232/0.14652；几何明显改善。全 navtest 相同 12,146 token，64 候选 Oracle PDMS=0.984568/0.984651，实际=0.884120/0.881682；深度-base 差 −0.002438 的 136-log bootstrap 95% 区间 [−0.008103,0.003322]。深度版选轨为零分的610帧中544帧仍有 >0.9 的候选；动态改善被出界增加抵消。
    三个主实验冻结同一深度版候选。IMI 与安全组合只用上述验证数据选参；Platt 按 log 五折 OOF 后全验证集 refit，超参数选择不是嵌套 OOF 的无偏估计。验证数据与训练、navtest 的 token 均不重叠，与 navtest log 不重叠。DrivoR 直接使用官方冻结权重，未在验证/测试集拟合。IMI 权重 0.01→0.03：官方 PDMS=0.881489；安全门控+校准=0.879598；官方 DrivoR NAVSIM-v1 train-only 85k scorer=0.829086。三者各 12,146/12,146 官方独立复算有效，候选坐标不变，最大候选表误差≤2.981e-8。仅调整权重的消融0.883501，区间跨零，不改默认。DrivoR 原生136-token对照0.904729，同批深度版0.904321、外部重排0.809176；支持跨模型候选失配，但不是论文全量复现。DrivoR原生评分复算差0、CPU/PPU scorer logits差1.11e-4，四rank节点仅4–7。
    所有正式运行 exit0，统一分割/权重/数值/设备/候选审计通过。跨进程 TF32 的8帧验证重放候选 xy 最大差3.17mm、选轨索引相同；DrivoR浮点近似7处极近tie保留实际PPU选择，不声称逐位跨平台复现。三个6.1 Terra high子代理只在正式推理评测阶段跟踪；其余由主代理执行。用户要求独立[新报告](../reports/NAVSIM_DEPTH_SCORER_EXPERIMENTS.md)，旧report哈希保持不变。原始数值、日志及图件已取回并校验107项SHA256，证据 `eval_results/e2e/navsim_depth_scorer/`、`work_dirs/e2e/navsim_depth_scorer/`，图件 `figure/e2e/navsim_depth_scorer/`。
  - **nuScenes DirectE2E 解耦 GTRS 式打分器（commit `8c2fcd9`，2026-12-11 启动）**：新配置 `configs/e2e/nuscenes_gtrs_scorer.json` = `nuscenes_base.json`（深度监督+截断过滤）+ `scorer` 段，base 不变。参照 NVlabs/GTRS `gtrs_dense`（HydraTrajHead / `hydra_kd_imi_agent_loss_dropout`）：生成器三层 64 提案及 reg/distill/coll/road/ddc 损失不变，移除其耦合质量/模仿头；新 `GTRSScorer`（`mmdet3d/models/fbbev/planner_head/gtrs_scorer_head.py`）对 detach 的轨迹做 MLP 编码 + 车身 9 点固定 BEV 采样 + 3 层对 16×16 BEV token 的交叉注意力（无候选间自注意力）+ 自车编码，6 个独立子指标头与带 command 门控的模仿头；BEV 不 detach。训练候选 = 64 生成 + 32 随机静态 anchor + 32 扰动生成（纵向 ×U(0.5,1.5)、横向 N(0,1.5 m) 线性斜坡），sub 沿用 0.02 平滑 6 维 BCE（全部 128 条）；z_im 改为 GTRS 软目标 softmax(−Σ‖Δxy‖²/0.5) 交叉熵；推理只对 64 生成打分（expected_pdms）。权重 5/1/1.5/2/1/0.5/1.5 不变（`gtrs_planning_losses`）。单卡梯度检查：仅打分器损失时生成器层梯度 0，BEV/深度网梯度非零；4 卡 DDP 2 步 smoke exit 0。正式 4×8 训练已完成 12 epoch/8,964 次更新，连续 EMA 更新 8,964 次，`work_dirs/e2e/nuscenes_gtrs_scorer_train/completed.json` 与 `epoch_12.pth` 已落盘。最终 EMA 训练内验证覆盖 6,019 帧、5,119 完整帧：Avg L2=0.712805 m、3s ADE=1.141106 m、minADE=0.243482 m、几何碰撞率=0.820473%（42帧）、DAC=98.632545%、DDC=99.208682%、路程比=1.026451；RAW Avg L2=0.715607 m。最低 EMA Avg L2 为 ep9 的0.674892 m，此后连续回升；该训练内口径不等于独立原生 CR/CCR 评测。
  - **nuScenes 三组 TensorBoard 对照已核查**：`nuscenes_base_train_v2`、`nuscenes_base_train_v3_depth_filter` 与上述 GTRS run 的15个日志/配置/事件文件已取回且与服务器 SHA256 一致，18,106个标量与 JSONL 逐项一致（float32舍入内），均完成12轮。统一训练内 EMA 最终 Avg L2=0.627994/0.574525/0.712805 m、minADE=0.230370/0.234091/0.243482 m、几何碰撞=1.230709/1.152569/0.820473%；v2/v3最低L2均在ep10。v3相对v2最终L2下降8.51%，但同时改变深度、训练尾帧及更新数，不能单因素归因；GTRS对v3减少17个几何碰撞帧，却增加24.07% Avg L2，选轨3s ADE与候选最优ADE之差由0.670627增至0.897623 m，支持优先排查选轨取舍。三组已记录步骤裁剪前梯度均>35；GTRS负候选比例不是选轨碰撞率，跨候选集合的loss不可直接比较。仅CPU读取日志与绘图，未新增训练/推理；证据 `work_dirs/e2e/tensorboard_comparison/`，图件 `figure/e2e/nuscenes_tb_comparison/`，统一报告第2.4节原位补充。
  - **nuScenes GTRS/v3 逐帧选轨诊断已完成（不重训）**：固定两份 ep12 EMA、原 `expected_pdms` 和 TF32；复用 v3，GTRS 在物理4–7经32帧预检后完成6019帧推理。同5119完整帧、两组各64候选的分数、六项几何标签及mask在CPU复算通过。Avg L2=0.574575→0.712792 m（+0.138217，150场景配对bootstrap 95%区间[0.096106,0.184054]）；GTRS有3791帧（74.06%，v3为65.87%）存在真实六项质量与ADE不更差、L2至少低0.1m的候选，证明按本协议有大量可避免错排。695静止帧选轨均长1.4296→3.4423m，贡献模型间L2净增量49.51%；最近专家候选在这批帧六项判据均通过，EP/DDC预测却偏低。只在离线将真实质量及不活跃DDC中性代入原公式后，两模型L2=0.441105/0.455735m，不是可部署成绩。**训练几何碰撞下降59→42帧，但原生3s CR反而27→38帧（0.527447%→0.742332%），消除12帧、新增23帧；原生三时距平均CR=0.234421%→0.299538%、CCR=0.501400%→0.553494%。不能概括为整体以L2换安全。** 有少数原生避让收益案例，但结论仅限固定单种子开环协议。40个数值/日志/图件已取回且SHA256核验一致；完整候选表、逐帧CSV、反事实与核验在 `eval_results/e2e/nuscenes_gtrs_vs_v3_selection/`，图在 `figure/e2e/nuscenes_gtrs_vs_v3_selection/`，报告第2.5节。权重、训练与生产选轨未改，原始推理NPZ留服务器。
`eval_results/navsim/v2a/final_ema_pdms_raw/` 保留官方逐 token CSV、轨迹、64 条候选的三层
位移/轨迹/航向、原始 logits 与选轨分数、schema、日志及验证结果。完整记录由服务器取回本地；
checkpoint 和官方 metric cache 保留服务器。较早只保存选轨的试运行已主动停止，部分数据保留服务器。
取回的 66 个文件与服务器 SHA256 清单逐项一致；服务器 checkpoint 实测含 786 项 raw、786 项 EMA
和 optimizer，epoch=8、step=ema_updates=21280。
单 token 预检中，相同卡保存 raw 前后选轨最大差 0.000446，属 TF32 实测量级；并行四卡的结果
使用同一训练 checkpoint 和配置，非逐位复现声明。该成绩为单次单种子开环 NAVSIM v1.1 评测。
四 rank PID 94706/94707/94708/94709 的 UUID 对应物理 4/5/6/7，实际设备节点只有后四卡。
loss/梯度均有限；rank 0 单一事件文件在 step20/40/60/80/100 包含全部规定训练 tags，
文件大小 88→815→1542→2269→2996→3723 字节，持续写入已核验。
前五个 20-update 窗口的平均 loss 为 49.9751/49.3691/46.8055/45.2887/44.2539，
平均裁剪前 grad_norm 为 171.7651/136.6421/132.2042/95.6837/101.9135，
按总路程汇总的 progress_ratio 为 1.26431/0.74169/0.35957/0.18940/0.25680。
第 100 步 loss=41.54076、grad_norm_pre_clip=88.54867、progress_ratio=0.31462。
这只是早期启动/日志验收，非最终质量结果；当前早期进度偏低，后续按脚本自动止损。
交接证据 `work_dirs/navsim/v2a/full_train/first100_verified.json` 已取回。
用户纠正设备分配后，已加入项目级物理节点保护；仅允许物理 4–7。受保护预检的逻辑
0–3 UUID 与后四卡 PCI 一一匹配，实际打开节点仅 4–7。旧设备作业已退出，不能以
新预检倒推旧作业归属；当前验收使用 `gate1_guarded`、`two_step_guarded` 和 `benchmark`。

独立 V2-A 配置/模型/缓存/训练/诊断入口已写入。纯视觉、原生 Torch 投影/采样、四帧对齐、
25% Temporal Dropout、训练期检测+分割、64 提案三层解码、40% Ego/Command Dropout、
五维安全质量与无状态选轨已接通。预测航向用于下一层采样与在线车身几何。
官方 Pacifica 长 5.176、宽 2.297、后轴到车心 1.461 m；四圆采用四等分车身外接圆，
旧 nuScenes 默认几何不变。nuImages backbone 严格初始化 318 项。

门禁 1 在保护下重跑 exit0：CPU/PPU 道路越界损失和梯度严格 0、未知 DAC 屏蔽，
静止前/侧碰撞损失大于 0；正常哈希放行、篡改拒载；Agent 不实例化辅助头且调用数 0，
重复单 token 逐元素相同，训练/Agent 预处理最大差 0。visual_config SHA256：
`6be4cd6b6290c520478fd7b5785d210e3522daeedad41315aa827b2c5e639ea6`。
(30,5) 落在 [iy=74,ix=92]，位于格边界，双线性采样为 1/4 峰值；
(30.25,5.25) 格心读完整峰值。反投影几何隔离学习卷积验证，不宣称随机卷积保持单点峰值。
受保护 DDP 两步所有训练梯度有限，峰值 allocated 26291.13 MiB。
训练两步后 TF32 最大差 0.0003812909，全部提案最大差 0.0000382662 m，有限且低于 1e-3，
matmul TF32 开启；初始化对照最大差 0.0005617738。
v1 哈希正负回归通过；navtest 缓存复核 12146/12146，缺失/失败/额外均为 0。

全量离线缓存已完成并逐帧审计：103288 帧（85109 train / 18179 val），1192 logs；
64/1024 词表仅用 train、seed0/n_init10。500745 条伪 GT，全量 NC/DAC、NMS、专家间距
检查通过；有伪 GT 帧比例 96.6695%，均值 4.84805，空地图 0%。tau_kin=3.4635326862 m，
21277 个训练样本权重 2.5，val 全为 1。2828328 个检测目标、20003587 个有效未来框步。
缓存 identity SHA256：`41b2814bc74173ab74f01655f9b8d27ecf53a2adb3108016a478e604a061be76`。
生成源码归档绑定原 identity；新增可选预测航向不改变离线默认几何。
五张图已取回 `figure/navsim_v2a/` 并逐张查看：3 个经地图验证的路口、2 个跟车样本，
语义/检测/速度/专家/合法伪 GT 叠图未见坐标错位，未来框独立复算最大误差 1.66e-6。
其中一个低进度跟车样本合法伪 GT 为 0，如实保留。审计位于 `work_dirs/navsim/v2a/gate2/`。

100-update 门禁 exit0：物理 4–7、4×2×4、6 workers/rank、prefetch2；全步骤 loss/梯度
有限，未缺梯度、未 OOM。稳态 17–99 步 data_time=0.0020728 s、iter_time=2.4313377 s；
全 100 步峰值 allocated=27056.19 MiB、reserved=27896 MiB，包含单次梯度校准开销。
21280 更新纯训练预计 14.3719 h；以 160 个 val 样本计时外推每轮全 val、加保存后约 15.9417 h。
该估计不含最终全 navtest PDM 与探针。管理工具返回 No devices，改用原生 Torch 三步
采样窗口内 kernel 活动时间：物理 4/5/6/7 分别 56.8420/57.6535/55.9984/59.0660%；
不是硬件管理口径的 SM occupancy。profiler 包含 CPU/GPU 同名标记，汇总只取 host 窗口，
原始 trace 留服务器并记录 SHA256；吞吐估计排除 profiler 开销。

门禁仅在第 100 步、完整有效 batch32 上校准一次，得到 w_det=0.9418537298、
w_seg=44.9385714452。用户本次明确覆盖正式训练 w_seg=10.0，w_det 不变；不重做校准。初始分割/规划梯度比仅 0.01714（BEV）/0.02890（backbone），
因此分割权重增幅明显。校准后加权 det:seg:plan 比值为 BEV 1.46731:0.77006:1，
backbone 0.68152:1.29860:1，全部落在 [0.5,2.5]；未网格搜索或重复测量校准。
未经权重加权的 det/seg/plan 梯度范数分别为 BEV 0.0476197/0.000523786/0.0305668、
backbone 6.00862/0.239959/8.30385。最终配置与 `benchmark/benchmark_verified.json` 已取回。

早期质量现象如实保留：末 10 步选轨进度比的逐 batch 算术均值 0.41149（首 10 步 1.33879）。
当时仅处于 1000-step warmup 前 100 步，尚非用户定义的中后期硬止损阶段；不能把稳定性门禁
当作最终性能通过。正式训练中后期 100-update 总路程窗口低于 GT 60% 仍立即停止。
8 epoch / 21280 更新已获后台启动授权；从 Epoch 2 末起另加 val 总路程比 <0.60 熔断。

## 文档与产物

[V4 周报](../reports/v4_weekly.md) 的四处配图已替换为 [PNG](../figure/e2e/v4_weekly/)，
生成入口为 `python -m env.e2e.plot_v4_weekly`。模型对照和分项图用既有 navtest 记录，
跟踪图用同批 500 帧验证回放，V3-A 已训练候选逐状态位置误差中位数为 0.730628 m。
势场示意节选 CHOMP 图 2 和 Wolf & Burdick 图 3、5，原文来源与校验值见脚本。
周报架构图沿用基线的生成、评分与选轨布局，V3-A、V4 共用逐层势场监督分支，生成器分别标明轨迹锚点精修与控制锚点积分。
周报正文采用用户提供的 12 月 14 日定稿，保留相对路径的图文包在 `temp/v4_weekly.zip`。

现有文档持续原位更新。`reports/`保留基线、推理修复、消融与工程改造报告；
简单改造报告保留Phase 0实测及本轮实现、门禁证据；用户指定独立设计与完整验收报告分别为BEVPLANNER_FB_MMP_DESIGN.md和BEVPLANNER_FB_MMP_RESULTS.md。
`figure/`保留本地训练与验证曲线及两个模型的 BEV 归因图，已忽略并取消Git跟踪（commit `df985bb`）。环境操作放`env/README.md`，运行维护放本文件，
原始/派生数据放忽略的`work_dirs/`和`eval_results/`；用户临时说明放忽略的
`temp/`。不再保留按提问、进度或日期追加的独立报告。
本地关键配置、训练/推理入口及规划头源码摘录见
`temp/repository_key_contents.md`（临时文件，不入Git；源码阅读不代表新的服务器运行核查）。

## Git 与实验入口

用户已确认源码提到根目录，单一 `main` 仓库，不按模型拆分。首提交
`61d4298bc5f8379241ffa4438b202906894b0da5` 的根 tree
`636adb86bd0d00ab340a95df6230a20fd9335cb5` 与官方
`01c28d6db56a178ee3a65bf017fe7996360ef026` 完全一致（481个文件），
标签 `upstream/bevplanner-01c28d6`。上移前首提交在本机
`refs/archive/prefixed-baseline`；原研究历史仍在 `.git/legacy/bevplanner.git`。
本地项目适配和`bev_planner_ego_query.py`实现已提交并推送到
`origin=git@github.com:jydev126/DirectE2E.git`，官方仓库保留为`upstream`。
服务器Git仍保留官方根基线与未提交适配；正式run的provenance按实际源码
内容记录哈希，不以两端Git HEAD相同为前提。

当前模型配置为`bev_planner.py`及直接继承它的`bev_planner_ego_query.py`。
四卡与resume中间配置已删除；indexed infos纳入基配置。配置保留global batch32，
卡数由显式`--gpus`选择；启动入口计算每卡batch。恢复用`--resume-from`，
不另建配置。用法与硬件环境边界见[env](../env/README.md)。

配置整理在服务器独立目录`work_dirs/config_consolidation/after/`验证通过：
两模型四卡展开后的73项配置与原有效配置一致（仅设备分配元数据改名）；
18项批量/缓存/EMA回归、1/2/4/8卡共8组dry-run及global batch8的dry-run通过。
两模型各自使用final EMA、相同两帧输入对照，旧新配置的预测、loss及原生指标
最大差均0。仅当前PPU栈做了真实推理；其他卡数是启动参数验证，不代表其他
硬件精度或训练复现。证据为该目录上层的`configuration.json`、`behavior.json`、
`tests.log`；未重训，历史实验产物不改写。

全仓11份Markdown及项目脚本已核查：删除过期Git状态、重复迁移叙述和五个
重复包装入口；旧配置/入口引用、失效本地文档链接、完全重复项目脚本均为0。
当前训练/恢复统一用`env/train.py`，评测用`env/evaluation/val_curve.py`。
上述改动已同步服务器正式项目：18个更新文件SHA256一致，7个废弃文件已删除；
同步核验见`work_dirs/config_consolidation/sync_verification.json`。

2026-12-04已完成根目录迁移及服务器同步；源码、数据、checkpoint、环境和
有效评测产物保持完整。迁移验证包括12项缓存/完整性/EMA回归、PPU preflight、
训练入口dry-run，以及现有raw/EMA两帧预测与原结果最大差0。
源码迁移与同步证据分别在`work_dirs/git_root_cli_20261204_195221/`、
`work_dirs/server_sync_20261204_200928/`；后者的`before/`保留迁移前文件。
运行授权与实验状态见上文；历史provenance不改写。
