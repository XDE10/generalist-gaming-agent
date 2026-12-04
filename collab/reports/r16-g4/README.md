# R16 真实部署与 C0 验证记录

- 验证对象为 Draft PR #14 的实现提交 21b22b1abdb7dbef0847f31a7b346bc41fa2f24f。证据分支独立于实现分支。
- 原有 48 条 CPG 归档与上轮已验收归档的 SHA256 同为 56a875fdd92051bfe954ea029051c81d4b66fa7b132d993718db4eda04e5a5a4。完整 preflight 为 5/5。
- WSL Linux 3.12 使用未修改的官方 GGA API 1.3，完整定向套件为 154 passed、200 subtests passed、0 skipped。先前跳过的 6 个官方集成用例和 5 个官方宏用例均通过。Windows 的初次定向运行只用于诊断平台差异。
- 干净提交 ZIP 包含 51 个运行文件，官方 isolated loader 通过。运行模式 rule，未加载模型。ZIP SHA256 为 2e4cc2804e08aec5cac3ae453edce76487511fe371755e6f2d29060edf6c5695。
- 真实 Kaggle 权限探针获得 RTX PRO 6000 Blackwell Server Edition，97887 MiB，SM 12.0，驱动 580.178.04。主机约 176.9 GiB RAM，工作盘可用 20,940,488,704 bytes。该短探针已结束。
- Kaggle 挂载中存在官方评测包、Qwen target、compact draft 和官方 Gemma BF16 候选。Qwen target 是 PLE 重分片版，不能把改名后的 shard 直接视为 HF 原始 shard。挂载盘的 CPython 3.12.3 与 Python.h 可用。
- Kaggle Pennyroyal wheel 的 SHA256 为 d0620216732b82b6efd4f8a78cc9b5f55343a4d3837fdfa3bcbb841b7718a225，13 个固定补丁源码指纹全部匹配。原始数据集只有 dependencies.lock、requirements.lock、FR-Spec map 和 wheels，缺少严格 verifier 需要的原始 manifest.json 与 packages.json。使用固定 Git blob 8c8e3a835d2804c3f5b1d2b97a93d153bcb8d742 的上游 builder 在独立 Kaggle CPU 任务重建。
- C0 目前只有未绑定计划。没有已合格的真实 Qwen 模型输出、NEXTN 运行证明、600 秒配对行或 Kaggle 竞赛得分。

Kaggle 私有任务

- https://www.kaggle.com/code/xuedinge223/gga-r16-blackwell-asset-probe
- https://www.kaggle.com/code/xuedinge223/gga-r16-offline-runtime-audit
- https://www.kaggle.com/code/xuedinge223/gga-r16-offline-asset-inventory
- https://www.kaggle.com/code/xuedinge223/gga-r16-pennyroyal-rebuild

## 真实三图候选

使用同一提交的官方浏览器适配器，在 Forge 开发目录上以 seed 0 完成 120 帧 CPU 采样。从真实浏览器截图生成 29 个带两裁剪的请求，取其中间请求（第 60 帧）。生产图像构造输出 3 张图，尺寸为 640×360、372×209、372×210。截图 SHA256 为 da1c30333a0b3f74aded393a97fbb53d321bdd6aee2c31768e0d37a305d3f418。这是后续两臂共同 warmup 的候选，还需绑定到冻结来源目录并经两套模型通过实际生成。

## 开发局计分适配检查

在官方浏览器中打开原有 Game Factory 的四个自研开发局。四局都有真实 score 和正 reference。reference 位于 getMetadata() 返回值，当前 C0 终点读取只接受 getState() 回传的 reference 或直接的 bench.human_reference。这四局都不能给当前 C0 生成有效归一化结果。保留浏览器输出，不代填分数，也不将这些开发局冒充封存集。

## C0 来源绑定缺口

本机历史 POOL_AUDIT_MANIFEST 的 wild_holdout_primary 有 25 个真实野外源，记录都有已校准的历史 scorer，但 25 个均未提供 C0 要求的页内 benchmark 接口。当前 C0 终点评测没有接入这套旧 scorer。16 局严格校准子集也不能直接充当已绑定的 C0 集。须在评测端接入既有校准路径，或取得已有兼容的来源清单、独立划分及计分证明，才能发布分数。这个缺口独立于 GPU 和权重可用性。

## 云端资产指纹

Kaggle CPU 已计算完整文件清单。Intel target 未重分片的 16 个权重文件和 tokenizer 与 HF 固定 revision 一致。PLE 导出 22 个分片的 SHA256 全部匹配生产者重分片清单，覆盖与 HF 原索引一致的 128 个张量名，重写的索引也与重分片清单一致。没有另读原始 102.4 GB 单分片逐张量比对。Compact draft 的两个权重与 HF 固定 revision 完全一致。Gemma 两个 BF16 分片与冻结 HF 版本完全一致，Kaggle 导出的聊天模板及 tokenizer 配置有差异，已另取精确 HF revision 的两份小文件，等待用只读权重视图验证。

Pennyroyal 上游构建 v1 在 1,650 秒预算内完成下载、五补丁和 ABI 验证，随后在安装 209 个包时超时（退出 124）。v2 使用同一上游代码并延长 CPU 构建时限，产物保留在 Kaggle 云端，不取回大文件。

C0 评测端的最小兼容修订是读取当前 getState() 或 getPhase()/getScore()/getBestScore() 的终点数据，再对缺失 reference 统一读取 getMetadata().human_reference，保留正值与有限数校验。该修订只用于开发局。历史野外集仍需另行绑定其校准 scorer，并在运行前冻结。实现分支仍保持指定 SHA。

## G4 启动前证据更新

上游原版 builder v2 已完成离线安装、导入、五补丁与 SM120 nvcc 检查，退出 0。原始 manifest SHA256 为 5f1f6ba0f242367d342c31c7c5ac102188348c78c92751bf2adcb3761aa9bd15。完整 6,653,355,102 字节 wheelhouse 由 Kaggle 云端挂载；Python 与头文件指纹由同镜像的独立 CPU 探针核实。

PLE 复核使用 HF 源 shard 的原始 safetensors 头，按原始偏移顺序读取 22 个 Kaggle 分片中的 128 个张量，重建 102,400,512,256 字节的原始数据流。SHA256 与 HF LFS 固定源完全一致，为 59d1ce2df8a9e4441e0d6328b5fd620f427734274bf559ba4f15a8f98bf35abf。云端 CPU 执行 486.73 秒。由独立核验的资产指纹生成部署清单，SHA256 为 5ecbcc7665c72a2690a4ea4049dd3e5b2832c2584dcf3dc8cee0a1286572f3e8。

私有 Kaggle RTX PRO 6000 三图离线 smoke：v1 在复制权重时被杀掉，见 [qwen-offline-smoke-v1.md](qwen-offline-smoke-v1.md)。v2 已分到卡，但 `mount --bind` 权限被拒绝，约 1 秒后退出，见 [qwen-offline-smoke-v2.md](qwen-offline-smoke-v2.md)。https://www.kaggle.com/code/xuedinge223/gga-r16-qwen-offline-smoke

后续 Kaggle 多轮上卡、取消、失败堆栈及持久化 Output 见 [离线启动追踪](qwen-offline-smoke-followup/README.md)。
