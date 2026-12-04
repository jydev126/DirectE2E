# 实验图件

仅保存报告引用的有效图件，同名原位更新；数值数据与运行记录留在
`work_dirs/` 或 `eval_results/`，生成程序放 `env/`。

| 图件 | 内容 | 来源 |
|---|---|---|
| [BEVPlanner_train_loss.png](BEVPlanner_train_loss.png) | 当前基线保留训练路径的窗口loss与12epoch均值 | 历史原始/恢复日志；均值排除iter6153后的回滚尾段 |
| [BEVPlanner_train_val.png](BEVPlanner_train_val.png) | 修复后12 epoch训练/验证loss及原生指标 | 已核验的12个raw epoch与final EMA，历史曲线产物 |

这两张现有图保留原样。脚本参数化后，`plot_train.py` 要求显式选择配置、
日志、回滚边界及图件路径；`val_curve.py` 按选定checkpoint生成验证图，
`collect_fixed_curve.py` 仅取回并按指定路径保存。新命令见
[环境与入口说明](../env/README.md)，不会自动覆盖这些历史图件或插入报告。

数据口径和实验结论见 [BEV-Planner基线](../reports/BEVPLANNER_BASELINE.md)。
旧错误推理结果和Val曲线已删除；现有曲线使用修复后完整验证结果。
