# DirectE2E

以 BEV-Planner 为起点持续演进的个人研究项目。源码直接放在根目录，整个项目
使用一个 Git 仓库；方法与消融通过配置、模块、开发分支及独立 run 区分。

## 官方基线

- 上游：[NVlabs/BEV-Planner](https://github.com/NVlabs/BEV-Planner)。
- 固定官方提交：`01c28d6db56a178ee3a65bf017fe7996360ef026`（release）。
- 本库首提交：`61d4298bc5f8379241ffa4438b202906894b0da5`。
- 标签：`upstream/bevplanner-01c28d6`。
- 两者根 tree 均为 `636adb86bd0d00ab340a95df6230a20fd9335cb5`：481个官方文件，
  内容、路径和文件模式完全一致。独立根提交的作者/历史不同，因此 commit ID 不同。

首提交只含官方源码。当前适配、环境、实验工具和文档保留为未提交 diff；
新增文件使用 intent-to-add，`git diff` 可直接审阅全部变更。

```bash
git show --no-patch --format=full HEAD
git rev-parse HEAD^{tree}
git diff --stat
git diff -- configs mmdet3d tools env
```

`upstream` 指向官方仓库，尚未配置本项目 `origin` 或推送。
原嵌套研究仓库保留在本机 `.git/legacy/bevplanner.git`，仍可查看训练提交
`570e5014d6d26817d28e3df4744f6c66cee78c60` 和恢复提交
`d7b4701324c7265f4222d153e67b441096d89cc1`。历史实验 provenance 保留原值；
新评测以实际源码、解析后配置、标注文件和 checkpoint 的哈希绑定缓存。
上移前的临时首提交保存在本机 `refs/archive/prefixed-baseline`。

## 入口与布局

- `configs/`、`mmdet3d/`、`tools/`：配置、实现和官方工具；保留上游包名与版权声明。
- `env/`：项目环境、通用启动、验证、评测和图件生成工具。
- `memory/`：live 项目记忆；`reports/`、`figure/`：实验报告及有效图件。
- `data/`、`ckpts/`、`work_dirs/`、`eval_results/`、`temp/`、环境及私密资料不入 Git。

训练显式选择 `--config` 和 `--work-dir`，可用 `--load-from` 初始化或
`--resume-from` 恢复；评测显式选择 `--config`、`--checkpoints` 和 `--out`。
没有默认实验日期、固定 checkpoint 或自动寻找最新权重的行为。

运行示例及参数见 [env/README.md](env/README.md)，当前状态见
[memory/STATUS.md](memory/STATUS.md)，正式实验结果见
[基线报告](reports/BEVPLANNER_BASELINE.md)。不直接安装官方旧依赖列表来替换厂商 Torch。
