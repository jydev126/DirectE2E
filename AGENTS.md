# DirectE2E 项目指令

开始每项任务前读取 `memory/README.md`、`memory/STATUS.md`、
`memory/DECISIONS.md`、`memory/SERVER.md`；涉及路线时读
`memory/ROADMAP.md`。结束前维护对应的 live 项目记忆。以代码、日志及
实测为准，不把计划写成已完成事实。

所有项目文档采用原位更新制度，非必要不新建；同一主题不按日期、
问答或进度快照拆成多份文档。删除被新结论替代的状态、过时估计和
问答内容。`reports/` 只放实验报告，围绕问题、配置、方法、结果和
证据边界持续更新；给用户看的临时说明放在 `temp/`，不纳入版本控制。
已确认推理代码错误产生的旧推理结果及曲线直接删除，不作为历史指标保留。

## 布局

- `memory/`：项目记忆与用户指定路线；`memory/private/` 仅限本地。
- `env/`：环境配置、兼容依赖与 preflight。
- `configs/`、`mmdet3d/`、`tools/`：从官方 BEV-Planner 演进的根目录源码；
  整个研究项目共用一个 Git 仓库，不按模型拆分跟踪。
- `reports/`：实验报告；`figure/`：报告引用的有效图件，单一存放位置。
- `env/` 中保留图件生成程序；`work_dirs/`、`eval_results/`：原始日志、
  数值数据、诊断证据及运行产物，不混入报告或图件目录。
- `temp/`：给用户的临时说明和任务临时文件，不跟踪。
- `data/`、`ckpts/`、`.venv/`：数据连接、权重与项目环境（不入 Git）。

## 服务器环境

按 memory 中的实际服务器信息工作。保护原厂 PPU Torch 与 SDK；优先 uv
独立环境，手动准备 OpenMMLab/MMCV，禁止直接运行会替换 Torch 的旧 lock
或无约束依赖安装。项目自己的依赖、应用缓存、临时目录和输出放在
`/ada/yjy/DirectE2E` 内；SDK runtime cache 沿用个人 `/ada/yjy/ppu-sdk`，共享数据只读，不改 UniAD、不触碰其它用户目录，
不得修改系统环境。不使用 sudo，除非用户另行明确授权。

每次有昂贵训练/正式评测的实验先定义当前问题、控制变量、执行阶梯与
停止条件；先做最小的相关验证。不得把 smoke 当作指标复现。
