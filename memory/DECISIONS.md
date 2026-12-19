# 当前有效决策

仅保留当前仍生效的全局原则、硬件红线与活跃实验约束；已完结实验的一次性历史门禁细节归入对应 `reports/`。

## 1. 研究方向与架构红线

- **DirectE2E 核心原则**：严禁挂载目标检测或语义分割辅助任务与对应监督损失（已完成的 NAVSIM V2-A 仅作历史对照保留）。
- **默认选轨与统计口径**：不根据 `navtest` 成绩调参或重新选轮；所有选优仅基于完整 `navtrain-val`（18,179 帧）EMA 分数。配对显著性检验按 log 级 bootstrap 报告 95% 区间。
- **正式评测准入**。只接受正常完训或用户明确决定提前结束并交付评测的完整任务。中途放弃、异常退出、试跑残留、仅有权重或部分验证目录均不具备资格。V5-D 保留正常 12 轮校验，显式早停须核对终止证据、连续训练记录、逐轮全量验证与权重，锁定后才可进入评测与回放索引。汇报进度时同时覆盖 PPU 和 5090。
- **NAVSIM 主线**：锚定 `configs/e2e/navsim_v4_kinematic.json` 第 8 轮 EMA。V4-B 第 7 轮的道路映射只作冻结候选诊断，不用 navhard 调参，不据此启动新一轮 12 轮训练。该约束不改变独立的 V4-A 任务。
- **V4-A（2026-12-17）** 已按要求停训。保留原门禁及 V4 基线，固定 BN 修复版全冻结主干第 9 轮 EMA，以默认选轨对照 V4 第 8 轮 EMA 的 navtest 双指标和 navhard 双阶段 EPDMS。
- **V5 缓存复用**：V5-B 的 103,288 帧双教师缓存（543 GiB）只读保留供 V5-C 及后续复用；仅交付 PyTorch 权重，不要求 ONNX 等价。
- **训练与闭环评测解耦框架（2026-12-18）**：
  - **训练侧**：采用 **NAVSIM + SimScale 离线共训**；SimScale 样本无 LiDAR，训练时必须屏蔽深度损失（`depth_valid=False`），且严格执行 `syn_imi=False`（仅监督 Road / Collision / TTC 等安全与余量项，不给模仿头加损失）。
  - **评测侧**：闭环考场统一押 **AlpaSim（NuPlan/MTGS Track，SQP 控制器 + TrafficSim/CAT-K + 通用 gRPC Driver）**，不双修 WorldEngine（既有 `work_dirs/worldengine_runtime/` 搁置，不作为主线投入）；在线闭环 RL（如 AlpaGym）推迟至基座架构与安全/模仿解耦定型后再评估。

## 2. 服务器与设备红线

- **物理 PPU 隔离**：默认**仅允许使用物理 PPU 4、5、6、7**；严禁对物理 0–3 做任何查看、停止、迁移或清理操作。每次 DDP 启动前必须经设备护栏（如 `env/navsim/launch_v2a.sh`）核验实际打开节点与 UUID，不依赖 `CUDA_VISIBLE_DEVICES` 遮罩推定物理卡号。
- **环境与目录边界**：
  - 保护原厂 PPU Torch 与 SDK，禁止无约束安装或替换 Torch；项目依赖装入 `/ada/yjy/DirectE2E` 内独立 `.venv`（PPU）或 `.venv-5090`（RTX 5090，PyTorch `cu128`，入口 `env/cuda5090-env.sh`），两套环境及缓存（`.cache` vs `/ada/yjy/.cache-5090`）严格隔离、不混用。
  - 双机共用 `/ada/yjy/DirectE2E`。两端可能访问的个人项目文件统一归组 `yjy_shared`（GID `2000`），组权限与属主相同，共享目录设置 setgid。各自环境、运行时、依赖包及私密文件保持隔离。使用 `umask 002`、`PYTHONDONTWRITEBYTECODE=1` 和 `git core.sharedRepository=group`。同步共享文件用 `rsync -rtO --no-perms --chmod=g=u` 或 `tar --mode=g=u`，临时文件发布前显式核对组和权限，见[双机共享权限](../env/README.md#双机共享权限)。并行任务各自写独立的 `work_dirs/<实验名>/` 与 `eval_results/<实验名>/`，不同时写同一实验目录。
  - SDK runtime cache 沿用 `/ada/yjy/ppu-sdk`；共享数据（`/dataset/nuscenes`）只读，NAVSIM 原始数据位于个人 `/dataset/yjy/navsim`。
  - 严禁修改 UniAD、其他用户目录或系统环境；未经明确授权不得使用 `sudo`。
  - **仿真与外部大资产分层**。SimScale、AlpaSim 原包放 5090 对象存储 `/mnt/oss/userdata/yjy/DirectE2E/{simscale,alpasim}/`，热数据在 `/ada/yjy/DirectE2E/data/{simscale,alpasim}/`，AlpaSim 独立环境在 `work_dirs/alpasim_runtime/`，禁止污染主环境或写入根盘。

## 3. 实验工程与文档制度

- **NAVSIM 几何监督**　V4/V5 和后续新模型唯一训练基准为 `work_dirs/navsim/v4.1/gt`。训练入口和回放共享逐帧全目标、200 m 道路图和未知 R 掩码。共享教师输入、视觉架构标识与历史 GT 是不同概念。新模型不从历史 `V2-A` 标签生成器继承几何。
- **本轮 NAVSIM 重训命名**　新任务只将模型版本号增加 0.1，V4 系列改为 V4.1，V5 系列改为 V5.1。配置、训练、评测、回放、报告和图件分别保留各自原有后缀与层级。例如 V5.1-C 仍用配置后缀 `c_latent` 和产物后缀 `c_scratch`。训练和评测目录分别为 `work_dirs/e2e/navsim_v5.1c_scratch/` 和 `eval_results/e2e/navsim_v5.1c_scratch/`，不增加版本父目录。历史产物和共享 GT、教师缓存保持原路径。

- **NAVSIM 回放统一**　回放交互、时序加载、缓存、图层和模型对照属于共用框架。变更同时覆盖 val（含验证推理入口）、navtest、navhard S1/S2，并逐项验证。数据缺失或合成视角须明确标注，不能以其它轨迹或影像冒充 GT。

- **先验后训**：昂贵训练或正式评测前必须先完成静态单测、真实设备/数据最小验证与 100 步门禁；smoke 通过不等于指标复现。
- **确定性与 PPU 兼容**：当前 PPU 栈存在 batch=1 广播 matmul 数值异常，使用显式 `bmm`；严格确定性模式下避免触发原生 `grid_sample` / 自适应池化反向报错。
- **单一仓库与布局**：整个项目共用根目录单一 Git 仓库，不按模型拆分跟踪；`figure/`、`temp/`、`work_dirs/`、`eval_results/`、`ckpts/`、`data/`、`memory/private/` 不入 Git。
- **文档原位更新**：
  - `reports/` 按模型版本与小版本独立分目录（编号在前：`v0_bevplanner/`、`v1_fb_mmp/`、`v2_direct_e2e/`、`v3_potential/`、`v4_kinematic/`、`v4a_frozen_convnext/`、`v4b_road_margin/`、`v4l_large_bev/`、`v5a_ego3d/`、`v5c_latent/`、`v5d_surf_field/`；后续模型对先前模型的比较统一放在后续模型目录内），外发周报与阶段汇报放 `reports/weekly/`。
  - [分数排名](../reports/benchmark.md)使用报告目录名，不写 epoch。同目录多种配置用括号区分。
  - `memory/` 只保留最新有效状态、生效规则与服务器入口，不堆历史问答和已完结实验的逐项哈希。
  - 确认因推理代码错误产生的旧结果直接删除，不保留为历史指标。
- **对外与交流口径**：讨论实验时使用实际配置文件名与具体操作描述，不用内部代称替代。
