# 研究服务器

最后更新：2026-12-06

## 当前连接

- SSH：`ssh -p 201 yjy@8.130.170.205`（2026-12-03 已验证 SSH key 登录成功）。
- 用户：`yjy`。
- 个人 PFS 工作区：`/ada/yjy`。
- 项目目录：`/ada/yjy/DirectE2E`；2026-12-04已按用户授权同步本地根目录源码
  布局及单一Git仓库（`main`，基线`61d4298bc5f8379241ffa4438b202906894b0da5`）。
  直接在根目录`source env/ppu-env.sh`并使用`env/train.py`/评测CLI；不再进入
  `bevplanner/`。数据、权重、原venv与SDK保持原位。
- 服务器源码同步与迁移证据见[STATUS](STATUS.md)；历史研究Git保留在
  `.git/legacy/bevplanner.git`。本地私密目录不上传。
- 数据 PFS：`/dataset`；当前已核对 `/dataset/nuscenes` 有 samples、sweeps、
  v1.0-trainval、maps、can_bus。优先 keyframe 根仍存在；DirectE2E 使用
  完整根下的对应子目录链接（未审计所有 sweep 文件）。
- 数据个人目录：2026-12-04 确认 `/dataset/yjy` 属用户 yjy，
  与 `/dataset/nuscenes` 同属 PolarFS；NAVSIM 原始数据目标为
  `/dataset/yjy/navsim`，原包在 `_archives`；项目日志、manifest、
  解包标记及派生文件仍在 DirectE2E。NAVSIM v1.1 运行时位于项目下的
  `work_dirs/navsim_runtime`，使用 `source env/navsim-env.sh`。数据审计见 STATUS。
- 2026-12-04 一次性容量核查（未查看下载进度）：`/dataset`、`/ada`
  同属 1.0P PolarFS，`df -h` 可用 1021T，使用率 1%；`df -i`
  可用 inode 10,485,760（使用率 30%）。根文件系统可用仅 465G，
  数据不得写到根盘。系统无 `quota` 命令，未单独验证个人配额。
- OSS 挂载：`/mnt/oss`；实际共享数据包在 `/mnt/oss/dataset/dataset/`
  （nuScenes 原始包为 `nuScenes/`）。2026-12-04 按 NAVSIM/OpenScene/
  nuPlan/navtrain/navtest 等标准命名查共享数据目录深度 5 无匹配，
  未找到待解压数据。未进入其他用户目录，不默认访问其他服务器目录。
- 本地密码记录：`memory/private/ppu-server-sudo-password`（从
  `../UniAD/work_dirs/.ppu-server-sudo-password` 原样复制；仅记录为 sudo
  密码，不推断为 SSH 登录密码，未测试 sudo，文件权限 0600）。
- SSH 认证优先使用本机现有 key；不复制私钥、不把密码打印进日志/聊天，
  不将 `memory/private/` 同步到服务器或提交 Git。
