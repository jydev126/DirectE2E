# NAVSIM depth 冻结生成器 Listwise Scorer

## 问题、授权与控制变量

研究问题是：冻结`configs/e2e/navsim_depth.json`与epoch8 EMA的视觉/时序/64候选，仅用官方闭环标签和候选交互训练Scorer，能回收多少原有约10.3分的Oracle选轨断层。当前仅执行用户批准的Stage 1；Stage 2实现/100步门禁和Stage 3训练/终评均未授权。Stage 0已完成，既有快照`cebff14`，审计记忆`15e3603`。

固定checkpoint SHA256 `1bd1c6420dda9a36cf94c813dfe6f05b4c8fd76569ff06272164ebc87186938c`，加载`ema`，epoch8/step21280，完整`eval()`、参数禁止梯度、forward为`no_grad()`；输入仍为4帧8相机、256×704，沿原预处理。seed0，FP32、matmul/cudnn TF32开启，默认导出batch2，无增广。物理设备仅4–7，经现有预加载节点保护启动并保存实际设备节点；原厂Torch/SDK不变。

## Stage 1 方法与隔离

SQLite实查train85109帧/978logs、val18179帧/214logs；官方token并集一致，与navtest在token/log上互斥。旧val_manifest只有1069帧，作为严格子集校验，不能替代完整val。新完整train/val统一导出、统一官方评分、统一分片；旧`val_depth_official.npz`仅作只读数值基准，不拼接旧候选与分数。

模型无关的缺失102219条官方metric cache写`work_dirs/navsim/metric_cache_navtrain/`，按官方log/scenario/token布局；旧1069条`work_dirs/e2e/navsim_depth_scorer/metric_cache_val/`只读索引引用。新cache绑定官方源码、split、索引、地图内容与raw log SHA，不绑定模型。depth候选/标签位于`work_dirs/e2e/navsim_depth_listwise_scorer/`，另绑定checkpoint、配置、预处理/模型/导出源码、数值模式与manifest。新验收结果位于`eval_results/e2e/navsim_depth_listwise_scorer/`。

直接调用`env/navsim/eval_all64_pdms.py::_score_token_all64`：PDM参考轨与64候选共同仿真，每候选分别与参考成对评分，保持EP归一化语义。7项缓存顺序固定`[NC,DAC,EP,TTC,Comfort,DDC,PDMS]`，Stage 2五子头/loss/log顺序直接取前5项。ADE为8步xy欧氏距离均值，单位m。每256token一个分片，`.part`写盘、fsync、原子rename及SHA sidecar；只有已验证完整分片可续用，损坏或身份漂移拒绝。

执行阶梯：CPU缓存测试→固定64-token smoke→最小train metric-cache探测→全量metric cache/冻结导出/官方评分→覆盖与数值审计。64token按旧val清单跨64个log确定性选取，不读指标作挑选。只有全部门控通过才运行全量。任一设备越界、身份/split错配、冻结漂移、非有限值、数值超限、缓存缺失或OOM均停止推进。

## 数值门控

- 同进程固定8token、同batch/精度，使用一次性线性probe做反向及optimizer.step，验证底座全state_dict（含BN running_mean/running_var/num_batches_tracked）bit-exact、grad None、全部eval；前后64候选xy与heading bit-exact。该probe仅检查Stage 1隔离，不代替Stage 2实际Scorer优化器单测。
- 跨进程64token候选对历史depth基准：max坐标差<5mm、p99<1mm、max wrapped yaw<0.005rad。同一历史候选重新官方评分，全部子分与历史表差<1e-6；新重放候选的64-Oracle与原生top-1 PDMS均值差各<1e-4。另逐token独立pdm_score复算新top-1并与新all64表核对<1e-6。
- 超限先在相同8token关闭matmul/cudnn TF32归因；不以新精度更改历史基准，不放宽门槛。

## 当前实测状态

Stage 1新增三份脚本与缓存测试已写入；服务器3项CPU测试通过，覆盖原子续跑/损坏/错split/列序/ADE/有限性。完整manifest正在准备；尚未取得smoke门控或全量结果。本节随实际运行原位更新。

Stage 0历史日志外推的10–16h与40–50GiB只是预算，待本轮smoke校正；不是完成事实。全量缓存完成后汇报train/val覆盖、64-Oracle、native top-1、全部7项候选分布、ADE分布、SHA清单与实际资源时间，并停在Stage 1门控。

## 锁定的Stage 2提案（未实施）

冻结底座，独立约3.666M参数Scorer；8步车身9点局部BEV采样、16×16全局cross-attn、两层候选self-attn，安全子头command-agnostic，仅模仿头允许command及0.4 dropout。5子头统一`[NC,DAC,EP,TTC,Comfort]`；DDC计分权重0、不加残差logit。训练与推理共享同一S（官方NC×DAC×(5EP+5TTC+2C)/12的对数结构，加0.01 log_softmax(z_im)）。

L_sub使用无平滑BCEWithLogits（保留连续EP/NC中间值）；L_rank固定`KL(softmax(PDMS_gt/0.1) || softmax(S/0.1))`；L_im使用`softmax(-ADE²/(2*(0.5m)²))`软目标。sigma可在Stage 1完整ADE审计后复核；此次不训练或选参。秒级仅指已有选轨索引后的查表聚合，不包括完整视觉前向。base来自另一生成器，只可同token/log配对，不能声称与depth严格同候选集。
