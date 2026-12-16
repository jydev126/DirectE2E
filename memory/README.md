# 项目记忆入口

每次任务开始先读：

- [STATUS.md](STATUS.md)：当前已确认事实、有效实现和运行状态。
- [SERVER.md](SERVER.md)：服务器入口、路径、登录信息的私有记录位置。
- [DECISIONS.md](DECISIONS.md)：当前仍有效的规则与稳定结论。
- [ROADMAP.md](ROADMAP.md)：用户指定的研究方向。
- [REPO_GUIDE.md](REPO_GUIDE.md)：仓库结构规范、报告/记忆治理标准与清理同步执行手册。

任务结束前按实际变更原位更新对应文件，非必要不新建文档。STATUS 只记录
最新已核查状态，不堆问答、历史快照或过期 ETA；规则放 DECISIONS，研究
方向及待定方案放 ROADMAP，环境与数据操作说明放 `env/README.md`。

`reports/` 只放实验报告，同一实验的配置、方法、结果与证据边界持续更新
同一份文件。记录代码 commit、数据版本与 split、seed、precision、
checkpoint/epoch、步数、指标、结果路径、失败或停止原因。图件仅放
`figure/`；生成程序放 `env/`；原始及派生数值数据放 `work_dirs/` 或
`eval_results/`。错误推理产物删除，不继续引用为有效结果。

给用户的临时说明放 `temp/`，该目录被 `.gitignore` 排除。聊天答复不需要
另写文件。尚未验证的事实明确标记，文档整理不能代替新的运行状态核查。

`private/` 是仅限本地的敏感登录资料，不出现在公开笔记、日志、Git 或
任何远端同步中。密码文件不在聊天中展示。
