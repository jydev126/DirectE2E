# NAVSIM depth 冻结生成器 Listwise Scorer

## 问题、授权与控制变量

研究问题是：冻结`configs/e2e/navsim_depth.json`与epoch8 EMA的视觉/时序/64候选，仅用官方闭环标签和候选交互训练Scorer，能回收多少原有约10.3分的Oracle选轨断层。Stage 1全量已完成，现停在阶段交付门控；Stage 2实现/100步门禁和Stage 3训练/终评均未授权。Stage 0已完成，既有快照`cebff14`，审计记忆`15e3603`。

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

## 冻结与历史重放核验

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

## Stage 1 全量结果

已核验服务器退出码0与完成标记。2026-12-11 17:42:18开始，21:43:08结束（CST），总墙钟约**4小时00分50秒**。Stage 2未启动。

| split | 有效帧/目标帧 | logs | 64-Oracle PDMS | 原生top-1 PDMS | 选轨差距（百分点） |
|---|---:|---:|---:|---:|---:|
| train | 85109/85109 | 978 | 0.991108695 | 0.914634329 | 7.64744 |
| val | 18179/18179 | 214 | 0.977780887 | 0.869410195 | 10.83707 |

共103288帧、6610432条候选，train/val分别333/72个统一分片；每份raw分片都有对应all64评分分片。全部有限、重复token为0、train/val的token和log互斥。新建模型无关metric cache为85109条train+17110条val，共102219条；另只读引用旧1069条val，合计完整覆盖。

完整val仍存在10.84个百分点的Oracle–原生选轨差距，为后续Scorer验证提供了余量；这是同一候选集的上限差距，不是已实现的Scorer收益。这里是navtrain-val全量，不能与navtest或旧1069帧val的均值直接当作同样本配对比较。原生top-1沿用旧`expected_pdms`（含原DDC选轨项），官方PDMS及七项真值保持原语义。

按每帧原生选轨与Oracle选轨取出的子分均值如下；Oracle并不按各子分分别选不同候选：

| split / 选轨 | NC | DAC | EP | TTC | Comfort | DDC |
|---|---:|---:|---:|---:|---:|---:|
| train / native | 0.992486 | 0.975772 | 0.862980 | 0.966772 | 0.999941 | 0.982869 |
| train / Oracle | 0.999941 | 0.999812 | 0.979406 | 0.999530 | 0.999988 | 0.973469 |
| val / native | 0.986935 | 0.955938 | 0.794728 | 0.954948 | 0.999835 | 0.966142 |
| val / Oracle | 0.999725 | 0.999010 | 0.949326 | 0.998790 | 0.999945 | 0.931487 |

全部候选官方子分分布（train计5446976条，val计1163456条；原始分位数与输入/输出SHA清单见各split审计JSON）：

| split | 子分 | mean | std | p05 | p50 | p95 | 零值比例 | 一值比例 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| train | NC | 0.937028 | 0.237702 | 0.000000 | 1.000000 | 1.000000 | 5.7963% | 93.2020% |
| train | DAC | 0.926808 | 0.260451 | 0.000000 | 1.000000 | 1.000000 | 7.3192% | 92.6808% |
| train | EP | 0.739509 | 0.326640 | 0.000000 | 0.856016 | 1.000000 | 12.6223% | 33.9134% |
| train | TTC | 0.850569 | 0.356513 | 0.000000 | 1.000000 | 1.000000 | 14.9431% | 85.0569% |
| train | Comfort | 0.993010 | 0.083314 | 1.000000 | 1.000000 | 1.000000 | 0.6990% | 99.3010% |
| train | DDC | 0.971127 | 0.140906 | 1.000000 | 1.000000 | 1.000000 | 1.2503% | 95.4757% |
| train | PDMS | 0.783780 | 0.324518 | 0.000000 | 0.920325 | 1.000000 | 12.6214% | 29.2375% |
| val | NC | 0.946125 | 0.222369 | 0.000000 | 1.000000 | 1.000000 | 5.0826% | 94.3076% |
| val | DAC | 0.885192 | 0.318790 | 0.000000 | 1.000000 | 1.000000 | 11.4808% | 88.5192% |
| val | EP | 0.660953 | 0.336719 | 0.000000 | 0.754358 | 1.000000 | 15.9789% | 20.8126% |
| val | TTC | 0.878331 | 0.326904 | 0.000000 | 1.000000 | 1.000000 | 12.1669% | 87.8331% |
| val | Comfort | 0.994283 | 0.075397 | 1.000000 | 1.000000 | 1.000000 | 0.5717% | 99.4283% |
| val | DDC | 0.946928 | 0.190061 | 0.500000 | 1.000000 | 1.000000 | 2.4808% | 91.8665% |
| val | PDMS | 0.739378 | 0.343145 | 0.000000 | 0.883823 | 1.000000 | 15.9710% | 17.6258% |

| split | 候选ADE mean/p50/p95 (m) | 最优ADE mean/p50/p95 (m) |
|---|---|---|
| train | 1.9282/1.6316/4.5392 | 0.1879/0.1656/0.3845 |
| val | 2.2083/1.8079/5.3704 | 0.2469/0.2088/0.5223 |

ADE分布仅作缓存审计：默认sigma=0.5m保持锁定，未据val统计自动调参，也不据此宣称该核宽最优。

证据：[train审计](../eval_results/e2e/navsim_depth_listwise_scorer/train_audit.json)、[val审计](../eval_results/e2e/navsim_depth_listwise_scorer/val_audit.json)。全量两split使用同一identity=`ceeb11fe74275f90477aa8bba5e53fffc1169a6a770264652c0b45e8e5bb8dfa`。
全量缓存阶段已完成；停在Stage 1门控，等待用户明确批准后方可进入Stage 2。

## 全量资源与交付资产

| 阶段 | train (s) | val (s) | 合计 (h) |
|---|---:|---:|---:|
| 官方metric cache，32 workers | 5322.30 | 954.51 | 1.7436 |
| 四卡冻结导出，取各split最慢rank | 6348.95 | 1147.55 | 2.0824 |
| 官方all64评分，24 workers | 5230.89 | 1028.36 | 1.7387 |

metric构建与导出并行，之后评分与全量SHA审计串行；表中函数计时不应简单相加为墙钟。完整流水线为4小时00分50秒，不含此前smoke/开发。单卡峰值allocated为1048.83MiB；metric构建单worker峰值RSS为1169.20MiB（不是所有worker同时峰值的实测总和）。

metric载荷总计33.7508GiB，其中新102219条为33.5171GiB、只读旧1069条为0.2337GiB。raw候选分片共724751934字节（0.6750GiB），对应all64分片共936677798字节（0.8723GiB，含候选副本和官方子分），另有manifest/索引/日志。

模型无关根`work_dirs/navsim/metric_cache_navtrain/`已补齐`metadata/metric_cache.csv`与`token_index.json`。官方`MetricCacheLoader`读取的103288个token及路径与审计清单完全相同；新train、新val、旧val各一条实际反序列化通过。旧1069条仍是原目录绝对路径引用，移动/覆盖数0。`token_index.json`只含数据集identity、split、log、path、SHA，不绑定backbone或checkpoint。索引SHA为`2b1ccbde50491e878e558d47b14a9247ccc27408fe3c42a6395b70f83f102e33`，官方CSV SHA为`e22a1e57cc90fa1c89c85fa6cebd6ac0beb72de2033d51c31cf67a2bc7689fb0`。

原全量审计逐个检查103288份metric载荷SHA。本轮交付复核810个raw/all64文件SHA、旧1069份metric SHA，以及新102219份缓存的存在性与identity/SHA sidecar；输入源码、manifest和八份rank完成记录一致，实际设备节点仅4–7、冻结底座grad全部None。核验范围为manifest所列资产；额外的全树残留扫描在慢速PFS上提前终止，`orphan_part_files=null`，不声称目录没有其它文件。完整索引内资产的覆盖与校验均已通过。

[最终交付清单](../eval_results/e2e/navsim_depth_listwise_scorer/stage1_delivery.json)绑定全部审计、manifest、运行记录、分片和标准索引来源；[官方索引登记](../work_dirs/navsim/metric_cache_navtrain/registration.json)记录Loader验证。候选/标签/metric大文件保留服务器；本地已取回完整train/val审计、输入manifest、门控、身份与登记记录。

## 锁定的Stage 2提案（未实施）

冻结底座，独立约3.666M参数Scorer；8步车身9点局部BEV采样、16×16全局cross-attn、两层候选self-attn，安全子头command-agnostic，仅模仿头允许command及0.4 dropout。5子头统一`[NC,DAC,EP,TTC,Comfort]`；DDC计分权重0、不加残差logit。训练与推理共享同一S（官方NC×DAC×(5EP+5TTC+2C)/12的对数结构，加0.01 log_softmax(z_im)）。

L_sub使用无平滑BCEWithLogits（保留连续EP/NC中间值）；L_rank固定`KL(softmax(PDMS_gt/0.1) || softmax(S/0.1))`；L_im使用`softmax(-ADE²/(2*(0.5m)²))`软目标。sigma可在Stage 1完整ADE审计后复核；此次不训练或选参。秒级仅指已有选轨索引后的查表聚合，不包括完整视觉前向。base来自另一生成器，只可同token/log配对，不能声称与depth严格同候选集。
