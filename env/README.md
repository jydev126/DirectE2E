# DirectE2E 环境与实验入口

源码位于项目根目录。以下设备命令在服务器个人项目中执行，实际入口与
依赖位置见 [SERVER](../memory/SERVER.md)。正式训练/全量评测仍须按项目规则授权。

## 当前 PPU 服务器环境

```bash
cd /ada/yjy/DirectE2E
source env/ppu-env.sh
python env/preflight.py --config configs/bev_next/bev_planner.py
python env/verify_bevplanner.py --config configs/bev_next/bev_planner.py
```

重建顺序：`bash env/bootstrap.sh` → `source env/ppu-env.sh` →
`python env/copy_compat.py` → `MAX_JOBS=2 python env/build_bev_pool.py` →
`bash env/link_data.sh` → 上述 preflight → `python env/verify_data.py`。

- uv venv 使用 `/opt/ac2/bin/python --system-site-packages`；复用厂商
  Torch `2.9.0+ali.10.ppu2.1.0.cu130`，不运行会替换 Torch 的旧依赖清单。
- 限定兼容包只读来自 `/ada/yjy/venvs/uniad-ppu`；MMCV1.6.1、MMDet2.26.0、
  MMSeg0.29.1、MMCls0.25.0 来自个人 `/ada/yjy/sources`，Shapely来自
  `/ada/yjy/compat-shapely`。因此单独 clone 不等于全新服务器环境已重建。
- 使用个人 `/ada/yjy/ppu-sdk` 与其 runtime cache；应用缓存、编译和 tmp
  在项目内。`PYTHONPATH` 直接指向项目根，复用现有 libc write guard。
- BEVPoolv2 编译输出 `mmdet3d/ops/bev_pool_v2/bev_pool_v2_ext.so`，不入 Git。
- `data/nuscenes` 外层属于本项目，原始 samples/sweeps/maps/CAN/元数据
  子目录只读链接共享数据。infos 在本项目外层生成，不覆写共享数据。

## 训练与恢复

配置与输出必须显式选择。初始化和恢复是两个互斥参数，入口不会寻找最新权重。
相对路径在启动时解析；模型配置内的数据路径相对项目根目录。

`bev_planner.py` 是当前无状态基线；`bev_planner_ego_query.py` 直接继承它，
只改变自车状态融合方式。两者共用 indexed infos，新训练和恢复使用同一配置。
配置不指定卡型或卡数；`--gpus` 必须显式选择设备，global batch 默认32，
启动时按实际卡数分配每卡batch（例如8卡×4、4卡×8、2卡×16）。
显存不足时可用 `--cfg-options global_batch_size=8 data.workers_per_gpu=2`
调整总batch和worker；入口同步换算每epoch步数、保存、验证和EMA保存间隔，
保持epoch预算。总batch必须能被卡数整除，学习率不会自动缩放。
改变总batch是实验协议变更，不能与原batch32结果直接当作同设置比较。

其他服务器使用其已配置的Torch/CUDA及OpenMMLab环境，直接调用Python入口；
`ppu-env.sh`、`bootstrap.sh`、`preflight.py` 是当前PPU服务器专用工具，
不在其他硬件上套用。数据和初始化权重路径可通过 `--cfg-options` 覆盖。
只验证了当前PPU栈；配置可选择其他卡数不代表已验证其他硬件运行。

```bash
# 仅校验参数、解析配置和记录命令，不启动训练
python env/train.py --config configs/bev_next/bev_planner.py \
  --work-dir work_dirs/my_experiment --gpus 0,1,2,3 --seed 0 --dry-run

# 从指定 checkpoint 恢复；移除 --dry-run 才执行
python env/train.py --config configs/bev_next/bev_planner.py \
  --work-dir work_dirs/my_resume --resume-from /path/to/raw.pth \
  --ema-checkpoint /path/to/matching_ema.pth --gpus 0,1,2,3 --dry-run
```

- 仅初始化模型用 `--load-from PATH`；backbone initializer 仍是配置中的
  `model.img_backbone.init_cfg`，可用 `--cfg-options` 显式覆盖其 checkpoint。
- `--resume-from` 恢复 raw/optimizer/iteration，推进 sampler；EMA counter
  根据 checkpoint 的实际 iteration 计算。提供 `--ema-checkpoint` 时校验
  两份权重完成步数一致；省略时从恢复的 raw 重置 EMA，并在 provenance 标明。
  BEV历史/RNG未完整保存，仍不承诺逐位恢复。
- `--cfg-options key=value ...` 支持 MMCV 的覆盖语法。checkpoint 选择集中在
  CLI；若配置另设非空 `load_from`/`resume_from`，入口报错避免歧义。
- 每次执行在指定 work-dir 下产生独立 `attempt_*`，记录解析后配置、源码/
  权重哈希、命令、日志和退出状态；`launch.lock` 避免同一run并发启动。
- 同一 `env/train.py` 的 `--smoke` 强制两步、0 worker、无验证；
  数据子集用 `--cfg-options` 指定。smoke不能代替正式指标复现。

## 推理与 checkpoint 比较

```bash
# 两帧最小验证：报告会标记为 subset
python env/evaluation/val_curve.py \
  --config configs/bev_next/bev_planner.py \
  --checkpoints /path/to/raw.pth /path/to/ema.pth --labels raw ema \
  --out eval_results/my_probe --gpus 0 --workers 0 --limit 2

# 完整 split；选定哪些 epoch 就显式传哪些文件，按参数顺序展示
python env/evaluation/val_curve.py \
  --config configs/bev_next/bev_planner.py \
  --checkpoints /path/to/epoch1.pth /path/to/epoch2.pth \
  --labels epoch1 epoch2 --out eval_results/my_curve --gpus 0,1,2,3
```

`--limit` 为每个 rank 的帧上限，默认0表示全量；每个完整scene只属于一个rank。
样本数、scene数及有效未来数来自所选配置的数据，未固定为某次实验数量。
当前指标读取器仍针对 BEV-Planner 的 nuScenes 6点/3s `metric_dict` 协议；
切换到不同输出协议的模型时需要对应适配，不能仅换配置宣称支持。

完整评测先对第一个rank运行两帧预检。每个 checkpoint 有独立 label 目录，
保存逐帧预测、预期 token/mask、汇总、完成标记及 provenance；根目录输出
`summaries.json`、`epoch_val.csv`、`validation.png`。

缓存身份包含解析后配置、实际源码（含dirty文件与BEVPool扩展）、标注文件及
权重 SHA256，不以 Git HEAD 作为唯一判断。身份不匹配或旧产物无身份时拒绝
复用并要求新输出目录；匹配缓存也重新检查文件哈希、token/mask、scene分配和
数值完整性。原始相机图像未逐文件哈希，仍以共享数据只读前提为边界。
历史评测目录保留原 provenance，不把旧 HEAD 改成新仓库提交。

`infer.py` 为单rank底层入口，要求 `--config --checkpoint --out`，可选择
`--rank --world-size --workers --limit --cfg-options`；其独立输出没有曲线级缓存
凭证，正式比较用 `val_curve.py`。单rank入口的 `--world-size` 默认1；
分布式入口显式传入实际rank数量。

若要等待指定训练完成：
`bash env/evaluation/run_after_train.sh --run-dir RUN --config CONFIG --checkpoints CKPT ... --out OUT`。
该入口等待选定run的锁，并检查最后一个attempt的退出状态。

## 取回、绘图与诊断

```bash
python env/evaluation/collect_fixed_curve.py --host USER@HOST --port PORT --remote-python /opt/ac2/bin/python \
  --remote-dir /absolute/project/eval_results/my_curve \
  --dest eval_results/my_curve --figure figure/my_validation.png

python env/evaluation/plot_train.py --config configs/bev_next/bev_planner.py \
  --logs /path/to/first.log.json /path/to/resumed.log.json \
  --end-iters 6153 10548 --out figure/my_training.png \
  --data-out work_dirs/my_run/plot_data
```

取回前在服务器核验完成状态、身份、逐rank哈希及汇总；重复执行覆盖相同产物。
不再自动插入报告或memory章节。多段训练日志必须显式提供各段保留的最后步数，
避免把回滚尾段计入均值。以上数字只是历史run的示例参数，不是程序默认值。

- `metrics.py PREDICTIONS --config CONFIG`：官方指标汇总及单独声明的
  nuScenes-PDMS3几何proxy；它不是NAVSIM官方PDMS，子集诊断加 `--preflight`。
- `diagnose.py --mode MODE --config CONFIG --checkpoint CKPT --out OUT`：有限样本
  BN/pool/坐标诊断；`--mode audit --predictions DIR ... --checkpoints CKPT ... --out OUT`
  可检查已选预测和权重。BN对照mode会有意改变推理行为，仅供诊断。
- `verify_geometry_fix.py --camera CAMERA.pt --out RESULT.json --ppu`：实际几何函数回归。
- `audit_labels.py --data-root DATA --out RESULT.json`：nuScenes split及标签核验。
- `verify_initializer.py --config CONFIG --checkpoint INIT.pth`：backbone初始化对照。
- `full_data_preflight.py --config CONFIG`：所选配置的真实pipeline检查。
- `resume_preflight.py --config CONFIG --checkpoint CKPT --world-size N`：sampler恢复检查。

## 数据准备

`prepare_infos.py --data-root data/nuscenes --workers 16` 调用官方 nuScenes
converter/get_gt，以完整scene分片；官方split数量检查仍保留，这是数据协议约束。
`serialize_infos.py SOURCE.pkl [--expected-count N]` 生成只读indexed records；
`make_smoke_infos.py --shards-dir DIR --out FILE.pkl --scenes 8` 生成指定smoke集合。

NAVSIM使用 `download_navsim.py MANIFEST --workers 6`；manifest必须位于项目内，
数据目标为已授权的 `/dataset/yjy/navsim`。地图恢复和辅助解包均要求显式
`--run-dir RUN`，分别运行 `recover_navsim_maps.py`、`accelerate_navsim_extract.py`。
下载/解包工具不加载模型，因此不接收模型配置或checkpoint。
131包、SHA256、地图CRC、路径过滤及完整包marker规则沿用原实现；
数据下载状态见 [STATUS](../memory/STATUS.md)，没有启动NAVSIM训练。
