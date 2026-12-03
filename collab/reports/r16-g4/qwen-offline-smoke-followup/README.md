# R16 Kaggle 上卡与离线启动记录

同一 Kaggle slug 被删除后重建，版本号重新从 1 开始。归档把旧 notebook 和重建后的 notebook 分开，避免用旧 v1 的复制中断解释新 v1 的 Python 异常。下文时间为新加坡时间。

## 旧 notebook

- [旧 v1](../qwen-offline-smoke-v1.md) 已进入运行并复制权重，worker 随后中断。现存日志不足以确认中断由磁盘、内存还是平台回收触发。
- [旧 v2](../qwen-offline-smoke-v2.md) 已进入运行，Kaggle 容器拒绝 bind mount。
- 旧 v3 改用只读挂载路径，运行后输出 `Strict offline smoke status 1`，随后被取消。Grok 交接将耗时定位到启动前校验和超时窗口，留存日志没有子进程异常堆栈，超时归因尚未确认。见 [现场日志](old-v3-kaggle.log)。
- 旧 v4 从 20:18:59 观察到 RUNNING，到 20:27:57 进入 CANCEL_ACKNOWLEDGED。局部 Output 有 draft view 和 uv 启动文件，[显存样本](old-v4-resources.json)为 0 MiB，未见服务启动证据。下载后续文件超时是本地取证问题。

## 重建后的 notebook

- 新 v1 对应 Kaggle run **377639873**，本地 watcher 归在 `v5-out`。20:44:53 观察到 RUNNING，20:45:38 观察到 ERROR。Kaggle 页面显示 RTX PRO 6000 和 20.5 秒运行时间。
- 运行直接使用挂载，记录的权重复制为 0 字节，布局耗时 0.308 秒。Output 有 heartbeat、staging、resources 和两份 launcher 日志。另保存 Kaggle 日志 API 返回的记录。八次 GPU 采样均为 0 MiB。
- 16.5 秒时进入虚拟环境创建后的安装命令组装。临时运行补丁在 `qwen_profile.py:618` 引用了未导入的 `sys`，抛出 `NameError: name 'sys' is not defined`，离线依赖安装及 SGLang 服务启动均未完成。此错误发生在临时运行补丁，不能归因到 PR #14 原始实现、GPU 容量或 CUDA。
- 新 v2 对应本地 watcher 的 v6。20:47:04 为 QUEUED，20:47:36 为 CANCEL_ACKNOWLEDGED，未观察到 RUNNING，也无 Output 文件。当前按 slug 查询已确认取消。这里没有容量不足或配额耗尽的证据。

## 验收边界

新 v1 的临时启动器还将文件哈希检查替换为元数据检查，并移除了安装后运行时验证。即使解决 `NameError`，该探针也不能作为严格离线验收。现有记录没有可用的真实模型身份、NEXTN、TTFT、三图动作或 C0 600 秒配对结果。后续实机验证需恢复这些校验，并先在 CPU 环境验证同一启动路径和持久日志输出。此次接管未新派 GPU 作业。

[Kaggle notebook](https://www.kaggle.com/code/xuedinge223/gga-r16-qwen-offline-smoke) · [重建版原始日志和诊断文件](recreated-v1/)
