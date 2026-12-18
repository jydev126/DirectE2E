# 当前有效决策

仅保留当前仍生效的全局原则、硬件红线与活跃实验约束；已完结实验的一次性历史门禁细节归入对应 `reports/`。

## 1. 研究方向与架构红线

- **DirectE2E 核心原则**：严禁挂载目标检测或语义分割辅助任务与对应监督损失（已完成的 NAVSIM V2-A 仅作历史对照保留）。
- **默认选轨与统计口径**：不根据 `navtest` 成绩调参或重新选轮；所有选优仅基于完整 `navtrain-val`（18,179 帧）EMA 分数。配对显著性检验按 log 级 bootstrap 报告 95% 区间。
- **NAVSIM 主线**：锚定 `configs/e2e/navsim_v4_kinematic.json` 第 8 轮 EMA。V4-B 第 7 轮的道路映射只作冻结候选诊断，不用 navhard 调参，不据此启动新一轮 12 轮训练。该约束不改变独立的 V4-A 任务。
- **V4-A（2026-12-17）** 已按要求停训。保留原门禁及 V4 基线，固定 BN 修复版全冻结主干第 9 轮 EMA，以默认选轨对照 V4 第 8 轮 EMA 的 navtest 双指标和 navhard 双阶段 EPDMS。
- **V5 缓存复用**：V5-B 的 103,288 帧双教师缓存（543 GiB）只读保留供 V5-C 及后续复用；仅交付 PyTorch 权重，不要求 ONNX 等价。

## 2. 服务器与设备红线

- **物理 PPU 隔离**：默认**仅允许使用物理 PPU 4、5、6、7**；严禁对物理 0–3 做任何查看、停止、迁移或清理操作。每次 DDP 启动前必须经设备护栏（如 `env/navsim/launch_v2a.sh`）核验实际打开节点与 UUID，不依赖 `CUDA_VISIBLE_DEVICES` 遮罩推定物理卡号。
- **环境与目录边界**：
  - 保护原厂 PPU Torch 与 SDK，禁止无约束安装或替换 Torch；项目依赖装入 `/ada/yjy/DirectE2E` 内独立 `.venv`（PPU）或 `.venv-5090`（RTX 5090，PyTorch `cu128`，入口 `env/cuda5090-env.sh`），两套环境及缓存（`.cache` vs `/ada/yjy/.cache-5090`）严格隔离、不混用。
  - 双机共用 `/ada/yjy/DirectE2E` 时通过共享组 `yjy_shared`（GID `2000`）+ `umask 002` + `PYTHONDONTWRITEBYTECODE=1` + `git core.sharedRepository=group` 协同；并行任务各自写独立的 `work_dirs/<实验名>/` 与 `eval_results/<实验名>/`，不同时写同一实验目录。
  - SDK runtime cache 沿用 `/ada/yjy/ppu-sdk`；共享数据（`/dataset/nuscenes`）只读，NAVSIM 原始数据位于个人 `/dataset/yjy/navsim`。
  - 严禁修改 UniAD、其他用户目录或系统环境；未经明确授权不得使用 `sudo`。

## 3. 实验工程与文档制度

- **先验后训**：昂贵训练或正式评测前必须先完成静态单测、真实设备/数据最小验证与 100 步门禁；smoke 通过不等于指标复现。
- **确定性与 PPU 兼容**：当前 PPU 栈存在 batch=1 广播 matmul 数值异常，使用显式 `bmm`；严格确定性模式下避免触发原生 `grid_sample` / 自适应池化反向报错。
- **单一仓库与布局**：整个项目共用根目录单一 Git 仓库，不按模型拆分跟踪；`figure/`、`temp/`、`work_dirs/`、`eval_results/`、`ckpts/`、`data/`、`memory/private/` 不入 Git。
- **文档原位更新**：
  - `reports/` 按模型版本与小版本独立分目录（编号在前：`v0_bevplanner/`、`v1_fb_mmp/`、`v2_direct_e2e/`、`v3_potential/`、`v4_kinematic/`、`v4a_mixed_res/`、`v4b_road_margin/`、`v4l_large_bev/`、`v5a_ego3d/`、`v5c_latent/`、`v5d_surf_field/`；后续模型对先前模型的比较统一放在后续模型目录内），外发周报与阶段汇报放 `reports/weekly/`。
  - `memory/` 只保留最新有效状态、生效规则与服务器入口，不堆历史问答和已完结实验的逐项哈希。
  - 确认因推理代码错误产生的旧结果直接删除，不保留为历史指标。
- **对外与交流口径**：讨论实验时使用实际配置文件名与具体操作描述，不用内部代称替代。
