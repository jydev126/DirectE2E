# DirectE2E 仓库结构指南与整理执行手册

最后更新：2026-12-17。本手册定义本仓库的目录结构、命名规范、报告与记忆治理标准，以及本地/服务器定期清理与同步的标准执行流程（SOP）。

---

## 1. 仓库顶层结构规范

整个研究项目共用根目录单一 Git 仓库，不按模型拆分跟踪，未经用户允许不在根目录新增顶层目录。

| 目录 | 纳入 Git | 职责边界 |
| --- | :---: | --- |
| `configs/` | 是 | 模型与实验配置（`e2e/` 为当前主线，`navsim/`、`bev_next/`、`_base_/` 为历史/基础配置） |
| `mmdet3d/`、`tools/` | 是 | 模型源码、数据集与训练/推理入口（源自官方 BEV-Planner 持续演进） |
| `env/` | 是 | 环境配置、PPU/NAVSIM 运行时脚本、训练/门禁/评测/绘图程序与单测 |
| `reports/` | 是 | 实验报告与外发周报（按模型版本分层，见第 2 节） |
| `memory/` | 是（除 `private/`） | live 项目记忆、有效规则、服务器入口、路线图与本指南 |
| `figure/` | 否 | 报告引用的有效图件（单一存放位置；生成脚本放 `env/`） |
| `work_dirs/` | 否 | 训练权重、日志、门禁、TensorBoard、运行时依赖与共享缓存 |
| `eval_results/` | 否 | 正式评测与诊断的原始/派生数值数据、交互回放记录 |
| `ckpts/`、`data/`、`.venv/` | 否 | 预训练权重、数据集软链、独立虚拟环境 |
| `onnx/` | 否 | 本地/服务器 ONNX 导出交付包（由 `onnx/.gitignore` 整体忽略） |
| `temp/` | 否 | 纯临时文件与交付包（`temp/deliverables/` 放给用户的打包文件；仅保留必要的只读源码依赖） |
| `tmp/`（仅服务器） | 否 | 进程运行期临时目录（如 `pymp-*`、`torchelastic_*`） |

---

## 2. 报告体系规范（`reports/`）

- **组织原则**：**不按数据集（NAVSIM / nuScenes）拆分顶层目录**，而是**按模型版本与小版本独立建目录，统一小写下划线命名，版本编号在前；后续模型对之前模型的比较统一放在后续模型目录内**；外发周报与阶段汇报统一放 `reports/weekly/`。
- **总索引**：[reports/README.md](../reports/README.md) 维护主线指标总表与全部报告导航，新增或更新实验结论时同步原位更新。
- **标准目录**：
  - `reports/v0_bevplanner/`：BEV-Planner 基线、几何修复与消融
  - `reports/v1_fb_mmp/`：FB-BEV 无 Ego 多模态规划
  - `reports/v2_direct_e2e/`：DirectE2E 纯规划基线、V2-A、Depth 与 Scorer 系列
  - `reports/v3_potential/`：V3-A 物理势场规划器与能量 Scorer
  - `reports/v4_kinematic/`：V4 运动学控制、EPDMS 七组对照、5090 跨平台验证与 nuScenes 迁移
  - `reports/v4a_frozen_convnext/`：V4-A 冻结 ConvNeXt-Small 主干对照（含 BN 修复与对 V4 独立对照）
  - `reports/v4b_road_margin/`：V4-B 逐时刻道路余量回归（含对 V4 对照与 Ep7 离线诊断）
  - `reports/v4l_large_bev/`：V4-L 大 BEV 道路监督覆盖、门禁与训练记录
  - `reports/v5a_ego3d/`：V5-A 八摄线性 3D RoPE 及对 V4 逐帧对比
  - `reports/v5c_latent/`：V5-C 场景编码、道路合规选轨及对 V4 诊断
  - `reports/v5d_surf_field/`：V5-D 表面锚定双层连续三维特征场架构设计规格书
  - `reports/weekly/` 存放对外周报和阶段评审稿。文件名用 `YYYY-MM-DD_主题.md`，一级标题以同一署期起头。汇报覆盖的工作周期另在正文说明。
- **相对路径约定**：子目录内引用项目图件或数据时使用 `../../figure/...`、`../../eval_results/...`；单份实验报告只原位更新，不按日期拆快照。

---

## 3. 项目记忆规范（`memory/`）

- **`STATUS.md`**（目标 ≤150 行）：只写当前活跃任务、各代模型最新核心指标总表与在线服务状态。已完结实验的门禁过程、逐项单测和完整 SHA256 归入对应 `reports/`，不重复堆砌。
- **`DECISIONS.md`**：只留当前仍生效的研究红线、硬件约束与工程/文档规则；历史实验的一次性门禁条款在实验结束后压缩或移入报告。
- **`SERVER.md`**：只留 SSH 连接、硬件红线、关键只读缓存/运行时清单与常驻服务入口。
- **`ROADMAP.md`**：用户指定的研究路线与待定方案。
- **`private/`**：仅限本地敏感凭据（权限 `0600`），严禁入 Git、上传服务器或打印到日志/聊天。

---

## 4. 定期清理与整理执行手册（SOP）

每次整理必须**先做只读 dry-run 盘点，确认红线与分层清单后再执行**。

### 4.1 清理前红线核查（绝对不动）

1. **活跃进程**：通过本机 `ps` 与服务器 `ps -u yjy` 确认正在运行的训练流水线、本地同步进程（如 `sync_v4a_report.py`）、`val_replay_server`、`tensorboard_server.py` 与 SSH 转发。**严禁查看或干预物理 PPU 0–3 的任何任务。**
2. **运行期临时文件**：服务器 `tmp/` 仅清理**当日 00:00 之前**的过期目录，绝不删除当日活跃进程正在使用的 `pymp-*` / `torchelastic_*`。
3. **代码硬编码与系统备份**：
   - `temp/v5a/ml-depth-pro-2-main/`（被 V5 缓存/测试脚本直接写入 `sys.path`）。
   - 服务器 `temp/bashrc.before-ppu-restore.*`（原 `.bashrc` 备份）。
4. **只读共享大缓存与运行时**：`SERVER.md` 第 3 节列出的全部缓存、运行时目录、`val_replay_server` 挂载的 12 套训练目录及 `eval_results/val_replay/` 历史记录。
5. **自动同步锚点**：若有后台流水线自动写入 `<!-- *-AUTO:BEGIN/END -->` 区块，重整文档期间必须保留该标记对不断。

### 4.2 分层清理清单

- **Tier 1（安全垃圾，可直接清理）**：
  - 本地 `temp/`：历史传输 `.tar`/`.tar.gz`、一次性 `.py`/`.sh`/`.js`/`.cjs`、调试截图、过时日志与迁移草稿目录；用户交付件统一收拢到 `temp/deliverables/`。
  - 本地 `work_dirs/` 早期迁移/一次性校验目录，以及全仓库 `__pycache__/`。
  - 服务器 `tmp/` 中当日之前的过期目录、空目录 `.pccl/`、`temp/` 中除保护红线外的全部历史残留。
  - 服务器 `work_dirs/` 中纯 `smoke` / `2step` / `preflight` / 早期调试目录（如 `ddp_smoke`、`*_2step`、`*_preflight`、`navsim_pipeline_validation` 等）。
- **Tier 2（需用户逐项确认）**：
  - 本地：外部参考仓库副本（`temp/{GTRS,TOAD,navsim11,nuplan12,navsim-epdms}`）、与服务器重复的 `ckpts/` / `onnx/models/` / 超大只读诊断副本。
  - 服务器：已中止或被正式版替代的旧训练目录、已废弃的旧版清单/离线包（如旧 `manifests`、不再使用的 `packages`/`wheels`）。
- **Tier 3（仅在无活跃训练时执行）**：
  - 代码目录结构重组（如 `env/e2e/` 按模块拆子目录并更新 import）。
  - 超大型历史特征缓存回收（先核查 `/ada` 容量与 inode，确认不再回放/诊断后再删）。
  - 服务器 `.git` 与本地 `main` 对齐。

### 4.3 训练期间的“本地先改、服务器后同步”流程

1. **训练进行中**：两端只做 Tier 1/确认后的 Tier 2 清理；文档/报告/记忆重组优先在**本地**完成，保留活跃任务的自动同步桩和标记区。
2. **训练完成后**：
   - 合并自动同步内容到正式版本报告，删除临时过渡桩；
   - 本地统一 `git commit`；
   - 同步到服务器并将服务器 `.git` 对齐到同一 commit，确认无未跟踪残留。
3. **清理后必验**：复查活跃训练/服务进程仍在、关键标记成对、目录体积与文件数符合预期，并原位更新 `memory/`。
