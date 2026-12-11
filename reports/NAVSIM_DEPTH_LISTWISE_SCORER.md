# NAVSIM depth 冻结生成器 Listwise Scorer

## 问题、授权与控制变量

研究问题是：冻结`configs/e2e/navsim_depth.json`与epoch8 EMA的视觉/时序/64候选，仅用官方闭环标签和候选交互训练Scorer，能回收多少原有约10.3分的Oracle选轨断层。当前仅执行用户批准的Stage 1；Stage 2实现/100步门禁和Stage 3训练/终评均未授权。Stage 0已完成，既有快照`cebff14`，审计记忆`15e3603`。

固定checkpoint SHA256 `1bd1c6420dda9a36cf94c813dfe6f05b4c8fd76569ff06272164ebc87186938c`，加载`ema`，epoch8/step21280，完整`eval()`、参数禁止梯度、forward为`no_grad()`；输入仍为4帧8相机、256×704，沿原预处理。seed0，FP32、matmul/cudnn TF32开启，确定性算法开启、cudnn benchmark关闭，默认导出batch2，无增广。物理设备仅4–7，经现有预加载节点保护启动并保存实际设备节点；原厂Torch/SDK不变。实现快照`9e60aae`、确定性/身份校验修正`67df2c3`、用户新规则复核`a8933ae`。

## Stage 1 方法与隔离

SQLite实查train85109帧/978logs、val18179帧/214logs；官方token并集一致，与navtest在token/log上互斥。旧val_manifest只有1069帧，作为严格子集校验，不能替代完整val。新完整train/val统一导出、统一官方评分、统一分片；旧`val_depth_official.npz`仅作只读数值基准，不拼接旧候选与分数。

模型无关的缺失102219条官方metric cache写`work_dirs/navsim/metric_cache_navtrain/`，按官方log/scenario/token布局；旧1069条`work_dirs/e2e/navsim_depth_scorer/metric_cache_val/`只读索引引用。新cache绑定官方源码、split、索引、地图内容与raw log SHA，不绑定模型。depth候选/标签位于`work_dirs/e2e/navsim_depth_listwise_scorer/`，另绑定checkpoint、配置、预处理/模型/导出源码、数值模式与manifest。新验收结果位于`eval_results/e2e/navsim_depth_listwise_scorer/`。

直接调用`env/navsim/eval_all64_pdms.py::_score_token_all64`：PDM参考轨与64候选共同仿真，每候选分别与参考成对评分，保持EP归一化语义。7项缓存顺序固定`[NC,DAC,EP,TTC,Comfort,DDC,PDMS]`，Stage 2五子头/loss/log顺序直接取前5项。ADE为8步xy欧氏距离均值，单位m。每256token一个分片，`.part`写盘、fsync、原子rename及SHA sidecar；只有已验证完整分片可续用，损坏或身份漂移拒绝。

执行阶梯：CPU缓存测试→固定64-token smoke→最小train metric-cache探测→全量metric cache/冻结导出/官方评分→覆盖与数值审计。64token按旧val清单跨64个log确定性选取，不读指标作挑选。只有全部门控通过才运行全量。任一设备越界、身份/split错配、冻结漂移、非有限值、数值超限、缓存缺失或OOM均停止推进。

## 数值门控

- 同进程固定8token、同batch/精度，使用一次性线性probe做反向及optimizer.step，验证底座全state_dict（含BN running_mean/running_var/num_batches_tracked）bit-exact、grad None、全部eval；前后64候选xy与heading bit-exact。该probe仅检查Stage 1隔离，不代替Stage 2实际Scorer优化器单测。
- 跨进程64token候选对历史depth基准：max坐标差<5mm、p99<1mm。同一历史候选重新官方评分，全部子分与历史表差<1e-6。另逐token独立pdm_score复算新top-1并与新all64表核对<1e-6。
- 初始跨进程规则要求max wrapped yaw<0.005rad、重放原生top-1和64-Oracle均值差各<1e-4；两项初始规则实测未通过。按要求先在相同8token关闭TF32，并比较旧新预处理及前向入口，结果如下。
- 用户明确授权本次近tie/孤立尾点自动放行规则：确认无预处理/配置/权重差异，前述冻结/xy/同张量官方评分全部通过；固定旧selected索引top-1和64-Oracle均值差绝对值均<1e-4，原生argmax变化只限分差<1e-4的近tie；yaw p99<0.002rad、max<0.01rad且孤立、无系统偏移。全部成立直接启动Stage 1全量，任一失败暂停。
- `review_navsim_listwise_smoke.py`从同一候选/分数和原始失败门控复核，保留原始结果。对“孤立/无系统偏移”采用更严格的可核查条件：32768个位姿至多1个>=0.005rad，有符号mean/median绝对值均<1e-5rad。新规则不改变候选、权重、参考表或原生选轨公式。

## 当前实测状态

服务器3项CPU缓存测试通过，覆盖原子续跑/损坏/错split/列序/ADE/有限性。完整manifest为`manifests_v3/`（train85109、val18179、smoke64/64logs），identity为`ceeb11fe74275f90477aa8bba5e53fffc1169a6a770264652c0b45e8e5bb8dfa`；版本变更保留相同records和来源SHA链。

初始非确定性TF32同进程候选xy漂移1.03mm，普通FP32降至7.63e-6m，底座state_dict始终零漂移。开启确定性算法后，TF32和FP32各自的同进程候选xy、heading以及全state_dict均bit-exact零漂移。固定8token逐张量比较历史`NavtrainV2ADataset`与新`NavtrainDataset`：images、intrinsics、camera_to_ego、ego_to_current、ego_status、command、GT全相同；同一精度下历史inference_mode与新no_grad入口的候选、原生score也全相同。证据`fixed8_attribution.json`，仅覆盖固定8帧，不扩大成全量输入核验结论。

历史导出为4rank交错取样、每rank batch2；当前导出也是batch2，但按整分片分配，样本配对不同。同进程冻结测试单独用batch8。固定8帧同输入TF32与纯FP32本身存在最大xy差13.9166mm；因此纯FP32对历史TF32不构成更紧的重放基准。旧新前向一致、同张量官方评分一致支持数值执行差异归因；不能将所有差异单独归因于batch或某一个算子。

确定性TF32的64-token实测如下，正负号为新减历史：

| 项目 | 实测 | 当前门槛/结论 |
|---|---:|---|
| 同进程参数、BN、候选xy/heading差 | 0 | bit-exact，通过 |
| max / p99 xy差 | 3.978729 / 0.602094 mm | <5 / <1，通过 |
| 同张量官方全部子分最大误差 | 0 | <1e-6，通过 |
| 新top-1独立pdm_score与all64最大差 | 2.93479e-8 | <1e-6，通过 |
| 固定旧selected的top-1 PDMS均值差 | −8.24220e-7 | 绝对值<1e-4，通过 |
| 64-Oracle PDMS均值差 | −6.91041e-7 | 绝对值<1e-4，通过 |
| 原生top-1 PDMS均值差 | +0.000284630 | 1帧近tie翻转，按用户新规则记录归因 |
| yaw绝对差mean / p99 / max | 0.0000340077 / 0.000250161 / 0.007389784 rad | p99<0.002、max<0.01，通过 |
| yaw有符号mean / median | +2.06094e-8 / −2.37953e-7 rad | 未见系统偏移 |
| yaw>0.002 / >=0.005位姿数 | 16 / 1，合计32768 | 唯一极端尾点 |

唯一argmax变化token=`25a4c44bc08655ef`，候选38→41；历史两者原生分差2.11149e-5，新分差8.21203e-5，均<1e-4。对应闭环PDMS由0.900503635到0.918770254，单帧差0.0182666（0–1量纲）；除以64解释整体+0.000284630，固定旧索引的剩余漂移很小。未替换原生选轨，只将固定索引用于归因门控。

yaw尾点token=`b755e6de023a50d0`、候选38、第8步（4.0s，间隔0.5s）；自车速度1.082945m/s，候选末步位移旧0.731652m、新0.731695m。32768个位姿仅该点>=0.005rad。已有非确定性TF32对照的yaw mean/p99/max为0.0000336461/0.000244284/0.003894091rad，最大值缩小；确定性版本仍按新的尾点规则通过，不通过随机重试筛选结果。

64帧smoke的Oracle为0.983013243、原生top-1为0.883331530，仅为门控子集，不是train/val全量成绩。新放行证据`smoke_release_gate.json` SHA256=`80bba0152ba2a2e2cf64b04f5ad5f19a4e904f412bca18e917164cde4a53f311`；原失败`smoke_tf32_deterministic_gate.json`及普通TF32/纯FP32对照均保留为数值归因。

16-token官方metric probe全部成功，52.7015s/8workers，7,975,528字节；新16条与旧1069条metric SHA均核查通过。全量Stage 1于2026-12-11 17:42 CST自动放行启动，驱动PID1670782：32-worker官方metric cache与4rank、batch2冻结导出并行，之后24-worker官方all64评分和覆盖审计。来源/命令见`full_run.json`、`run_stage1_full.sh`；日志在新工作根`logs/`。Stage 2未启动。

64-token导出27.2287s实际只有rank0写单分片，2.35046token/s；四卡理想外推103288帧约3.05h，不能称四卡实测。metric probe跨16个log、每log仅1帧，冷启动线性外推102219帧为8workers约93.53h、16workers约46.76h、32workers约23.38h；整log处理可摊薄加载开销，尚不能据此给可靠ETA，需用全量首批完整log校正。metric字节外推约47.45GiB，另加候选/标签；旧10–16h预算已不作当前预测。

全量17:51 CST早期校正：四rank完成6144帧/447.12s，约13.74token/s，完整导出外推2.09h；模型无关cache已有8611条（含原probe16），从启动累计536.87s计算约16.01新token/s，外推1.77h。完成160个log、7452帧的任务摘要，另有已提交但所属log尚未结束的文件；计数来自原子文件/sidecar，不等于最终全量SHA验收。64token官方评分16.3292s/8workers，24workers理想外推约2.44h。当前两分支并行后再评分，整体暂估5–7h，须随长log和评分实测更新。

当前全量仍运行，train/val最终覆盖、64-Oracle、全部7项子分分布和ADE分布尚未生成。本节随实际审计原位更新；完成后停在Stage 1门控。

## 锁定的Stage 2提案（未实施）

冻结底座，独立约3.666M参数Scorer；8步车身9点局部BEV采样、16×16全局cross-attn、两层候选self-attn，安全子头command-agnostic，仅模仿头允许command及0.4 dropout。5子头统一`[NC,DAC,EP,TTC,Comfort]`；DDC计分权重0、不加残差logit。训练与推理共享同一S（官方NC×DAC×(5EP+5TTC+2C)/12的对数结构，加0.01 log_softmax(z_im)）。

L_sub使用无平滑BCEWithLogits（保留连续EP/NC中间值）；L_rank固定`KL(softmax(PDMS_gt/0.1) || softmax(S/0.1))`；L_im使用`softmax(-ADE²/(2*(0.5m)²))`软目标。sigma可在Stage 1完整ADE审计后复核；此次不训练或选参。秒级仅指已有选轨索引后的查表聚合，不包括完整视觉前向。base来自另一生成器，只可同token/log配对，不能声称与depth严格同候选集。
