# 实验图件

仅保存报告引用的有效图件，同名原位更新；数值数据与运行记录留在
`work_dirs/` 或 `eval_results/`，生成程序放 `env/`。

| 图件 | 内容 | 来源 |
|---|---|---|
| [BEVPlanner_train_loss.png](BEVPlanner_train_loss.png) | 当前基线保留训练路径的窗口loss与12epoch均值 | 历史原始/恢复日志；均值排除iter6153后的回滚尾段 |
| [BEVPlanner_train_val.png](BEVPlanner_train_val.png) | 修复后12 epoch训练/验证loss及原生指标 | 已核验的12个raw epoch与final EMA，历史曲线产物 |

图件生成和取回参数见[环境与入口说明](../env/README.md)，
数据口径和结论见[基线实验](../reports/BEVPLANNER_BASELINE.md)。
