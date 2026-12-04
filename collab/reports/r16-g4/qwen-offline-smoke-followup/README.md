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
## 重建版 v3：修复与派发

- 调整见 [启动脚本补丁](recreated-v3-launcher.patch)。安装子进程继承输出流，不再访问未导入的 `sys`。离线安装仍使用 `--no-index --no-deps`，安装后恢复 SGLang 文件完整性校验。阶段输出持续写到 `/kaggle/working/smoke-live.log`，异常和失败退出另写 `smoke-failure.json`。
- 恢复非权重资产哈希检查。Kaggle 固定版本挂载的已核验 safetensors 权重以先前 CPU 内容指纹为依据，本轮检查路径、大小与文件状态，读取权重供推理时无需另跑全量 SHA256。权重不复制。
- 本机 CPU 定向检查通过。对实际内嵌源码应用补丁并编译，用小型夹具走到离线安装调用及其安装后验证，检查篡改配置被拒绝及失败诊断落盘。此检查没有执行 Kaggle Linux wheel 安装或 CUDA 加载。
- 修复脚本 SHA256 为 `ea2fe2b90107342d941e7f73ae2031b6f0d2e135fdfe74ccd9daf427ad158a1c`。已向指定私有 Notebook 提交版本 3，申请一张 RTX PRO 6000，40 分钟执行上限，离线运行。
- C0 仍需绑定兼容计分与来源分割的冻结评测集及两臂配置，当前 v3 只执行修复后的三图和 NEXTN 验证。

## 重建版 v4：CUDA 驱动选择

v3 的离线安装与安装后校验均完成，但 PyTorch CUDA 初始化失败。v4 在任何权重处理和安装前调用 CUDA Driver API，记录 NVML 识别信息、驱动版本和初始化返回码，从能够打开一张 GPU 的驱动中选出实际加载的库。使用本次作业的动态库路径给启动器传递同一驱动。PyTorch 仍实际初始化 CUDA，并检查 SM120、显存等级和固定 Torch/CUDA 版本。该变更限于 Kaggle 启动包装，详见 [v4 启动脚本补丁](recreated-v4-launcher.patch)。脚本 SHA256 为 `f63cd98874cb048597d066b3a76c42c99021d34d69a263b25668fad6ee8833c2`。

## 公开 Pennyroyal 参考路径

已用 Kaggle CLI 取得并对照两个公开 Notebook 的启动源码和元数据。两个均在 PRO 6000 上设为离线，挂载 dfranzen/pennyroyal-v253 和 ozertuu/gga-sglang-cache-builder。Qwen Flash Next 参考使用与 v4 相同的 Kaggle 基础镜像，从缓存提取预编译 SM120 环境，保留宿主机 LD_LIBRARY_PATH。Relay 参考使用不同的镜像，另挂便携 CPython 3.12。

本轮取同镜像的 Qwen 参考启动单元，在私有 Notebook 强制实际启动，保留原作者的包、预编译缓存、权重数据源、CUDA 库链接和 NEXTN 参数。移除独立权重全量预读，保留加载器本身的预取。使用真实采样画面的三图请求保存首个内容 token 延迟、响应和推测解码指标。对照只运行启动和推理，未纳入公开 Notebook 的特定游戏策略，未绑定 C0 评分。提交设置为 RTX PRO 6000、离线、900 秒时限。Notebook SHA256 为 8b0dadcbe79f37e85f479959bfc5b1ade33a41bd61e3a47e3f355f4139695b43。

- [Qwen 参考 Notebook](https://www.kaggle.com/code/nihilisticneuralnet/gga-qwen3-8-flash-next-agent)
- [Relay 参考 Notebook](https://www.kaggle.com/code/avazaku/relay-arcade-qwen-and-visual-specialists)
- [私有对照作业](https://www.kaggle.com/code/xuedinge223/gga-r16-community-pennyroyal)

CPU 定位作业从 v4 所用的 SGLang wheel 读取了准确源码行。实机 SIGSEGV 所在的第 381 行开始创建 CUDA 上的张量，在创建 NCCL/Gloo 子组之前。CPU 作业的离线安装在 400 秒超时，未完成 Gloo 对照。见 [诊断 Output](distributed-cpu-v1.json)。

### 公开参考 v2／v3

v2 恢复作者的云端权重并行预读。38 个目标分片全部加载，目标权重阶段 261.85 秒，SGLang 报告目标权重显存 69.85 GB。模型服务在作业开始后 373.417 秒就绪。启动命令声明 NEXTN，服务配置报告 EAGLE 并启用 compact drafter。三图探针把归一化 xyxy 直接传给 PIL，产生空图并在请求发出前失败。v2 没有生成质量、TTFT 或 NEXTN 实际 token 证据。见 [v2 原始 Output](community-v2/)。

v3 复用同一启动配置。使用仓库生产裁剪逻辑预先生成 JPEG 并逐张重新解码，三图分别为 640×360、372×209、372×210。同一请求另保存生成前后的推测解码指标，供核验实际计数。v3 私有 Notebook SHA256 为 b0943a696ce6ca7b1c15df05e35988e4e6ed692af4aa9c177e03de24b16a4ce4。

### C0 计分接线

C0 evaluator 已支持从页内基准接口的 getMetadata() 读取参考分，同时保留 getState() 和直接字段的有效值优先级。运行了 16 个 C0 测试与 34 个子测试，另核对了新读取路径的缺失接口、原字段优先和无效参考回退。此修订仅解锁支持该接口的开发来源。历史校准池、严格 Qwen 路由凭证与两臂配对计划尚未冻结。

v3 状态为 COMPLETE。PRO 6000 上的冷启动为 727.952 秒，真实三图请求的首个可见 token 延迟为 243.107 ms。服务报告 388 个图像输入 token、51 个生成 token及 0 个推理 token，返回 JSON 形式的动作建议。启动参数为 NEXTN，实际加载 Qwen MTP drafter，服务将后端报告为 EAGLE。该次请求前后 speculative verify 调用从 16 增至 32。接受率等通用指标仍为 0，证据支持该请求执行了推测验证，无法从本次输出确定被接受的草稿 token 数或加速比。

见 [v3 输出](community-v3/community-result.json) 和 [服务日志](community-v3/community-server-tail.log)。v3 的请求直接发到本机服务，使用可读动作建议提示。未经过 CHIMERA 的生产策略编译、官方局内动作执行或竞赛计分入口，也未执行 C0。

## CHIMERA 官方入口候选

[私有 Kaggle Notebook](https://www.kaggle.com/code/xuedinge223/gga-r16-chimera-qwen-official) v1 复用社区 Pennyroyal v3 的启动环境与缓存，在一张 RTX PRO 6000 上离线运行。Notebook SHA256 为 8e443986f188ccc43a431d94d0462e4630df8f30d2266168a012f797b04dcef6。嵌入已通过官方隔离加载验证的 PR #14 ZIP，固定其 SHA256 为 2e4cc2804e08aec5cac3ae453edce76487511fe371755e6f2d29060edf6c5695。采用该运行配置的显式 loopback HTTP 路由，并强制匹配模型响应标识。

普通版本先执行一条生产三图策略请求，以官方 predict 和协议校验检查一个真实观察帧的动作，再由官方本地入口生成要求的 submission.parquet。通过后仅提交这一版本。正式重跑只构造一个官方服务器，执行官方 serve()，不插入本地验收动作。

C0 并行核验了 25 个历史留出局的原始入口和计分钩子、共用三图帧和 Gemma 九文件指纹。其历史归一化基于 120 秒校准，与当前 600 秒协议不等价。已准备本地只读评测桥候选，未发布归一化分数。

官方入口 v1 已通过并正式提交。冷启动 462.455 秒，完整入口门禁 466.525 秒。Qwen 以 compiler 模式生成 195 个生产策略 token，策略校验通过，首字延迟 338.842 毫秒。NEXTN 草稿 225 个 token，接受 120 个，本请求接受率 53.3%。官方 predict 单帧返回 skip，原因 wait_fresh_ocr，官方协议参数校验通过。该单帧验收不证明局内策略收益。

Kaggle 于 2026-12-03 22:24:04（新加坡时间）接收正式提交，回执 59306034。已通过竞赛提交列表确认状态 PENDING，暂无公开分。见 [门禁](official-v1/official-gate.json)、[运行日志](official-v1/run-logs.jsonl) 和 [提交回执](official-v1/competition-submission-attempt.json)。

## 咨询预算候选

首个正式提交的入口证据记录了 16 次、6 秒的每局预算、25% 紧急保留及 backend_reported 计费。单条真实生产请求耗时 1.533 秒，后端计费用时 1.484 秒。按这一次耗时估算，4.5 秒普通额度约在三条相近请求后用尽。实际局内使用量待评分日志验证。

使用 scripts/prepare_r16_budget_candidate.py 从已验收的正式 v1 生成独立的私有候选。该候选只应用冻结 C0 配置的咨询预算，32 次、180 秒请求墙钟额度、25% 紧急保留。保留 v1 的模型、服务参数、ZIP、提示和执行链。模型启动单元及内嵌 ZIP 和测试帧已比对一致。入口在验收和正式重跑都校验实际生效的预算指纹，SHA256 为 686ec235e969cf10c34f0e81e2de04e7c46150019c12ab30ad0b615c2e4e2ea1。

本地通过 31 项测试、46 项子测试。生成的 Notebook SHA256 为 9a890331a44e23303be8a8c43a3df74187ca5772717294534002ef3f0cedef22。候选尚未派卡或提交，暂无提分结论。
