# NAVSIM depth 冻结生成器 Listwise Scorer

## 问题、授权与控制变量

研究问题是：冻结navsim_depth epoch8 EMA视觉/时序/64候选，仅训练官方闭环监督的3.666M Listwise Scorer，能回收多少选轨断层。Stage 1–3均已完成；Stage 2全部门控通过后按用户授权自动训练8epoch，并仅按全量val EMA选出epoch 5，执行一次全量navtest。最终PDMS=0.887720770，比depth原生高0.6038个百分点，回收Oracle断层的5.86%；95% log-bootstrap差值区间为[-0.1807, +1.3717]个百分点，跨零，尚未证实稳定提升。EP改善伴随NC/TTC下降；本轮只取得有限均值收益，未解决大部分选轨断层。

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

16-token官方metric probe全部成功，52.7015s/8workers，7,975,528字节；新16条与旧1069条metric SHA均核查通过。全量Stage 1于2026-12-11 17:42 CST自动放行启动，驱动PID1670782：32-worker官方metric cache与4rank、batch2冻结导出并行，之后24-worker官方all64评分和覆盖审计。来源/命令见`full_run.json`、`run_stage1_full.sh`；日志在新工作根`logs/`。

## Stage 1 全量结果

已核验服务器退出码0与完成标记。2026-12-11 17:42:18开始，21:43:08结束（CST），总墙钟约**4小时00分50秒**。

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

证据：[train审计](../../eval_results/e2e/navsim_depth_listwise_scorer/train_audit.json)、[val审计](../../eval_results/e2e/navsim_depth_listwise_scorer/val_audit.json)。全量两split使用同一identity=`ceeb11fe74275f90477aa8bba5e53fffc1169a6a770264652c0b45e8e5bb8dfa`。
全量缓存阶段已完成并获用户验收；Stage 2按最新授权开始实施。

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

[最终交付清单](../../eval_results/e2e/navsim_depth_listwise_scorer/stage1_delivery.json)绑定全部审计、manifest、运行记录、分片和标准索引来源；[官方索引登记](../../work_dirs/navsim/metric_cache_navtrain/registration.json)记录Loader验证。候选/标签/metric大文件保留服务器；本地已取回完整train/val审计、输入manifest、门控、身份与登记记录。

## Stage 2实现与门控（已通过）

冻结底座，独立约3.666M参数Scorer；8步车身9点局部BEV采样、16×16全局cross-attn、两层候选self-attn，安全子头command-agnostic，仅模仿头允许command及0.4 dropout。5子头统一`[NC,DAC,EP,TTC,Comfort]`；DDC计分权重0、不加残差logit。训练与推理共享同一S（官方NC×DAC×(5EP+5TTC+2C)/12的对数结构，加0.01 log_softmax(z_im)）。

L_sub使用无平滑BCEWithLogits（保留连续EP/NC中间值）；L_rank固定`KL(softmax(PDMS_gt/0.1) || softmax(S/0.1))`；L_im使用`softmax(-ADE²/(2*(0.5m)²))`软目标。三项权重保持1:1:1。秒级仅指已有选轨索引后的查表聚合，不包括完整视觉前向。base来自另一生成器，只可同token/log配对，不能声称与depth严格同候选集。

实际实例化参数量3,665,958，逐模块与设计一致。11项CPU单测通过（含原3项缓存测试）；真实固定8-token冻结/对齐和4卡100-iter均通过。第一次真实入口在载入阶段发现新读取器漏用原评分分片的raw_sha256绑定，已修复并新增回归测试；原Stage 1资产未改动。

训练只计算冻结BEV并使用canonical候选与官方标签；梯度诊断用同步权重的独立Scorer副本，避免autograd.grad干扰DDP reducer。三项梯度先跨rank取全局batch均值向量，再求范数，不能用各rank范数平均代替。100步记录每步三loss、三梯度范数、总范数和诊断额外耗时；耗时报告剥离诊断前后两种口径。

### 冻结、数值与100步实测

固定8个smoke token，真实Scorer三loss反向和AdamW更新前后，冻结底座754项state（含267个BN buffer）最大绝对差0，所有冻结参数grad=None、模块eval；候选xy/yaw bit-exact，最大差0。新Scorer全部94个参数张量梯度有限且范数非零，优化器仅含Scorer参数。在线batch8相对Stage 1 batch2 canonical的xy max/p99=0.001436234/0.000583649m，yaw mean/p99/max=0.0000309853/0.000214720/0.000510275rad，全部通过本阶段门槛。

物理4–7、global32（4×8）、确定性TF32、无AMP，100步正常结束。四rank冻结state SHA更新前后一致（501979ef…），无OOM、NaN/Inf及设备越界。峰值allocated=3.2101GiB/卡，reserved=4.7754GiB/卡。warmup保持500步，门控结束lr=2e-5，不为门控缩短warmup。

| loss | 首20步均值 | 末20步均值 | 第50–100步梯度范数均值 |
|---|---:|---:|---:|
| L_sub | 0.659275 | 0.384542 | 0.952180 |
| L_rank | 0.442289 | 0.288321 | 1.603015 |
| L_im | 4.158835 | 4.091228 | 0.750351 |

三项均下降，无需依赖“收敛容忍”判据放行；第50–100步总梯度范数（clip前）均值1.963701。rank/sub范数均值比=**1.683521**，逐步比值均值=1.709261、范围[1.048791,3.192746]；权重继续1:1:1，未调参。

首10步不计稳态：跨rank最大step耗时mean/P50/P95=1.327664/1.378883/2.000983s；扣除逐loss梯度诊断的对应均值=1.275395s，即25.0903帧/s。全量正式耗时见Stage 3实测表。训练按seed0每epoch重排，每epoch 2659次update，drop最后不完整global batch（使用85088/85109帧）；val不填充、不漏尾、不重复。

完整val双基线与计时均完成，18,179帧/214 logs，无重复/遗漏。100步EMA的val PDMS=0.642766491仅为warmup诊断（尚未完成500步warmup），不作为8epoch性能结论。门控图如下，原始逐步记录与门控JSON均在stage2_gate目录。

![Stage 2 loss与梯度诊断](../../figure/e2e/navsim_depth_listwise_scorer/stage2_gate.png)

### 完整val双基线及自动放行

| 选轨 | PDMS | NC | DAC | EP | TTC | Comfort |
|---|---:|---:|---:|---:|---:|---:|
| native 原公式 | 0.869410195 | 0.986935475 | 0.955938170 | 0.794728268 | 0.954948017 | 0.999834974 |
| native DDC=0, IMI=.03 | 0.870544202 | 0.987513065 | 0.956323230 | 0.794680886 | 0.957643435 | 0.999889983 |

原公式基线严格使用Stage 1 canonical selected；第二基线补算冻结旧头logits（确定性TF32、batch8），保留旧公式epsilon=1e-6和corridor=.2，再对原canonical轨迹查表。其闭环分数对应实际所选原张量。补算原公式有34帧索引变化，PDMS均值0.869489766，对canonical原生均值差+0.000079571；保留作数值诊断，不替换参照线。完整logits/索引在val_baselines.npz。

Stage 2双基线整轮val墙钟607.58s，纯查表每rank累计仅0.086–0.099s；该轮含旧原生头补算，正式每epoch的Scorer验证耗时见下文实测，不把查表耗时当作整轮前向耗时。

最终release.json所有15项检查通过，SHA256=9442e7a8ed02fde20cc8eecb46c5f14c499a2c579db031f7f66f0d0293a208f5。按用户自动授权，2026-12-12 00:22:27 CST启动Stage 3，driver PID1869587。正式训练从seed0新Scorer重新开始8epoch，不接着100步门控权重训练。

Stage 3工作目录为work_dirs/e2e/navsim_depth_listwise_scorer/stage3_train/，TensorBoard为tb/子目录。正式训练及终评代码快照7b38d93；全部8epoch、单次navtest和官方top-1复算均完成。未启动额外训练、超参搜索或第二次测试选优；当前生产原生默认配置保持不变。

## Stage 3正式训练与单次navtest终评

8 epoch已完成，按全量18,179帧val EMA PDMS选择epoch 5（0.881776865）。仅此EMA权重执行全量12,146帧navtest一次终评；不根据navtest调整超参或回选raw权重。

| 选轨方法 | PDMS | NC | DAC | EP | TTC | Comfort | DDC |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_native_different_generator | 0.884120 | 0.983534 | 0.968055 | 0.823456 | 0.946320 | 1.000000 | 0.977523 |
| depth_native_original | 0.881682 | 0.985715 | 0.962045 | 0.820861 | 0.950189 | 0.999918 | 0.978182 |
| depth_native_ddc0_imi003 | 0.883501 | 0.986086 | 0.964103 | 0.820823 | 0.950930 | 0.999918 | 0.978553 |
| listwise_ema | 0.887721 | 0.972913 | 0.963609 | 0.870517 | 0.918656 | 0.999424 | 0.956158 |
| depth_64_oracle | 0.984651 | 0.999918 | 0.999424 | 0.964874 | 0.999094 | 1.000000 | 0.958093 |

depth三条选轨及Oracle严格使用相同canonical候选；base为另一生成器，仅同token/log配对。DDC=0仅取消选轨中的DDC项，官方评分语义不变；旧公式对照保留corridor=.2。

Oracle−Selected断层由10.2968分变为9.6930分，缩减+0.6038分（PDMS×100）。

新Scorer更改11975/12146帧选择，回收depth原生到64-Oracle差距的5.864%；选中ADE由原生0.851175m升至2.147652m，候选最小ADE=0.222341m。即PDMS小幅均值收益伴随更大的专家轨迹偏离，不能解释为整体规划质量全面改善。

按log聚类有放回重采样5,000次，样本均值差及95%区间：

- 新Scorer − base_native_different_generator: +0.0036006，95% CI [-0.0037813, +0.0108426]。
- 新Scorer − depth_native_original: +0.0060383，95% CI [-0.0018071, +0.0137165]。
- 新Scorer − depth_native_ddc0_imi003: +0.0042197，95% CI [-0.0032574, +0.0113420]。

官方top-1独立复算覆盖12,146/12,146，七项分数对all64查表最大差=2.980e-08，低于1e-6。保存选轨均为原canonical张量。

单种子、单次正式终评；统计区间反映log采样波动，不覆盖训练种子方差。速度/转弯/静止切片及完整逐epoch数据见delivery.json。

![完整val EMA曲线](../../figure/e2e/navsim_depth_listwise_scorer/val_ema.png)

### 全量验证与训练实测

| epoch | updates | val EMA PDMS | L_sub均值 | L_rank均值 | L_im均值 | train步耗时合计/min | val墙钟/min |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2659 | 0.850393166 | 0.278653 | 0.265604 | 3.453325 | 60.12 | 10.17 |
| 2 | 5318 | 0.869489774 | 0.247484 | 0.240520 | 3.346403 | 59.31 | 10.12 |
| 3 | 7977 | 0.876148158 | 0.238209 | 0.230815 | 3.321438 | 59.42 | 10.16 |
| 4 | 10636 | 0.878484850 | 0.231792 | 0.222531 | 3.299715 | 59.66 | 9.97 |
| 5 | 13295 | 0.881776865 | 0.226477 | 0.214447 | 3.277108 | 59.30 | 10.02 |
| 6 | 15954 | 0.881549103 | 0.222432 | 0.206885 | 3.254199 | 59.30 | 10.10 |
| 7 | 18613 | 0.880912972 | 0.219578 | 0.201054 | 3.233884 | 59.37 | 10.00 |
| 8 | 21272 | 0.881666394 | 0.218223 | 0.197818 | 3.221686 | 59.89 | 9.97 |

训练+逐轮验证实测9.2907小时（rank计时，启动单独计）；峰值allocated=3.4508GiB/卡。未改变500步warmup、8epoch cosine、AdamW lr=1e-4/wd=.01、clip=5或EMA decay=.999。

![全量训练loss曲线](../../figure/e2e/navsim_depth_listwise_scorer/training_losses.png)

### 速度、转弯与静止切片

速度按输入自车速度范数分段；转弯按原生canonical候选4s末点|yaw|≥0.2rad划分，不是实测方向盘转角。两组切片分别覆盖全部帧，彼此有交叉。改善/变差以逐帧PDMS差绝对值>1e-6计数。

| 切片 | 帧数 | 原生PDMS | 新Scorer PDMS | 差值/百分点 | 改善 | 变差 | 持平 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 静止 <0.5m/s | 848 | 0.940061 | 0.955040 | +1.4979 | 349 | 47 | 452 |
| 0.5–5m/s | 5149 | 0.897147 | 0.905716 | +0.8569 | 2651 | 564 | 1934 |
| 5–10m/s | 5181 | 0.855416 | 0.861183 | +0.5767 | 3301 | 843 | 1037 |
| ≥10m/s | 968 | 0.888870 | 0.875064 | -1.3806 | 643 | 139 | 186 |
| 末点yaw <0.2rad | 8379 | 0.889467 | 0.890299 | +0.0832 | 4703 | 1178 | 2498 |
| 末点yaw ≥0.2rad | 3767 | 0.864368 | 0.881987 | +1.7618 | 2241 | 415 | 1111 |

全量相对原生：更换候选11975帧，PDMS改善6944帧、下降1593帧、持平3609帧。

按固定NC→DAC→EP/TTC/Comfort的惩罚展开式，对PDMS均值差作加法核算（含前项条件化，不是独立因果贡献）：

| 项 | 对总差值贡献/百分点 |
|---|---:|
| NC | -1.28026 |
| DAC | +0.12350 |
| EP | +2.55440 |
| TTC | -0.78558 |
| Comfort | -0.00823 |

### 独立交付审计

全部8轮val各18,179帧的token、索引及七项查表均值重算通过（最大差0.000e+00）；train/val/navtest在token及log上均零交集。best EMA与epoch 5保存的EMA逐张量一致，update/EMA counter=13295，其SHA与navtest前锁定记录一致。

四卡全程冻结state SHA一致、设备节点仅4–7。官方top-1的12,146条选中轨与原canonical逐字节一致，七项评分最大差2.980e-08。保存score的argmax与选轨100%一致；独立float64重算S最大差9.709e-07，高精度argmax近tie差异0帧，最坏score regret=0.000e+00。

[独立审计清单与SHA](../../eval_results/e2e/navsim_depth_listwise_scorer/navtest/delivery_audit.json)；[完整数值交付](../../eval_results/e2e/navsim_depth_listwise_scorer/navtest/delivery.json)。

全流水线实测9.4948小时：训练及逐轮验证（含启动）9.3177小时，navtest推理进程569.19s，独立官方复算55.50s。状态complete；后续只读审计与文档整理不计入这段模型流水线耗时。

交付入口：[锁定配置](../../configs/e2e/navsim_depth_listwise_scorer.json)、[最优Scorer checkpoint](../../work_dirs/e2e/navsim_depth_listwise_scorer/stage3_train/best_ema.pth)（加载ema键，冻结底座复用原depth epoch8 EMA）、[独立审计程序](../../env/e2e/audit_navsim_listwise_stage3.py)。

## NAVSIM 正式测试分项

[navtest 同批评测](../../eval_results/e2e/navsim_v4_kinematic/navtest/epdms_epoch_8/summary.csv)共 12,146 帧，EC 使用 10,040 对相邻帧。

| 数据 | v1.1 PDMS | NC | DAC | DDC | TLC | EP | TTC | LK | HC | EC | EPDMS | EPDMS 零分帧 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 Listwise v1 | 0.887721 | 0.972913 | 0.963609 | 0.982134 | 0.993002 | 0.931169 | 0.963198 | 0.945167 | 0.971266 | 0.465239 | 0.832796 | 929 |
