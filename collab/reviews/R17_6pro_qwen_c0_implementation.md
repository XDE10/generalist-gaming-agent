# R17：Qwen 离线 profile 与 C0 配对实现

- 日期：2026-12-03（Asia/Singapore）。
- 用户指定且实际核验的基线：`cc67f172fd3a6ff2b93eef66a0f2708c8d6961c2`。
- 基线树：`cdcd9102050e013d62e4418060e599a9545a714a`；实现分支：`codex/r16-qwen-profile`。
- 交付方式：实际运行代码、CPU 回归测试、两份 G4 操作说明，Draft PR；不合并 main。
- 证据边界：本轮没有 GPU 推理、600 秒真实游戏成绩、Kaggle 提交或既有 Colab 会话操作。

## 1. 本轮决定

先落实 R16 的 C0：把 0.388 参考方案中可核对的 Qwen W4A16、Pennyroyal、匹配 MTP 和离线运行机制接进现有生产链。两臂固定同一 ZIP、生产截图/裁剪方法、三示例 prompt、v2 schema、执行器、功能开关和咨询预算。冻结 Gemma 做控制臂。

这次处理变量准确地说是**模型及其服务路径**。Gemma 走已有 Transformers BF16，Qwen 走已有 `LocalServerVLMCompilerBackend`；JPEG/PIL、processor、tokenizer、量化和 kernel 也随路径变化，不能把成绩差异解释成纯权重因果效应。配对 seed 保证相同起点，采取不同动作后截图自然会分叉。共同 warmup 则使用同一份冻结真实截图和裁剪。

此 PR 没有引入新增时间事件包、跨请求教练上下文、额外视觉查询或有界程序执行器。`coach`/`actor` 只是预留的请求身份，C0 worker 拒绝执行这两类请求。现有 CPU 历史、动作账本和执行闭环保持两臂一致。

**下一步是 G4 真实离线接线验收，然后完整 600 秒配对。** 目前没有证据声称已经超过 0.400，也不把公开 0.388 当作本地 Gemma 的可比基线。R16 中的公开 notebook 版本核验仍见 [R16 PR](https://github.com/XDE10/generalist-gaming-agent/pull/13)。

## 2. 实际代码变化

| 范围 | 文件 | 实现与边界 |
|---|---|---|
| Qwen 离线身份与启动 | `src/game_compiler/qwen_profile.py`、`scripts/prepare_qwen_profile.py` | 验证外部审定 manifest SHA、全部模型/processor/draft 文件、safetensors 索引与头、tokenizer/FR-Spec map、wheel 锁与补丁源码；用本地 Python 3.12 创建隔离环境；生成目标 tokenizer 的 draft view；启动并核对真实本地进程、服务配置和模型身份 |
| 复用服务链 | `src/game_compiler/vllm_backend.py` | 扩展原有 `BackendRouteSpec` 和 HTTP backend；profile 与 manifest/proof 绑定；每次 JSON/SSE completion 必须携带匹配模型身份；nonthinking 违例成为明确 contract error |
| 冻结控制臂 | `src/game_compiler/gemma_profile.py`、`submission/agent.py` | 固定官方 Gemma 26B-A4B config revision/hash；加载后复查模型结构与 BF16；C0 评测另外核验完整本地权重/processor 清单 |
| 请求和结果身份 | `contracts.py`、`compiler.py`、`competition_orchestrator.py` | bounded request kind/ID，同帧不同请求允许、同一身份重复拒绝；保留 epoch/序列过期检查；poll 可核对 ID/kind；fatal 计数跨结果替换保留 |
| 同一咨询预算 | `consultation_budget.py`、`controller.py`、`src/chimera_agent.py`、生产入口 | 两臂显式使用同一 worker 账本；C0 按 backend 调用至验证结束的 request wall 计费，原始 CUDA/server 测量仍保留；queue/warmup 分开记录；旧默认仍为 16 次/6 秒 |
| 正式 C0 工具 | `scripts/run_r16_c0_paired.py`、`configs/r16_c0.json` | 同 ZIP 和 source provenance；3 seeds、AB/BA 顺序；共享真实 warmup；每局 600 秒、实际帧 12000；零 fallback；实际资源与预算；完整配对和按来源组件 bootstrap |
| 打包与反例 | `scripts/build_submission_bundle.py`、四个 `tests/test_r16_*.py`、Gemma config fixture | runtime 闭包纳入新模块；CPU 反例覆盖身份、预算、资产、环境、来源泄漏、缺分数、短局、错误模型及未消费 fatal 等 |

具体操作入口为 [离线 profile 说明](../../docs/R16_QWEN_OFFLINE_PROFILE.md) 和 [C0/G4 操作说明](../../docs/R16_QWEN_C0_G4.md)。

## 3. profile 的重要取舍

- 主模型为 `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`，主模型 PLE 保留 BF16 并 CPU offload。`albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE` 只提供匹配的紧凑 MTP draft，不表示把主模型替换成 FP8PLE 版本。
- Pennyroyal `v2.5.3` 对应 commit `d00d88efc8d6281b12be4f4073126aec95038c55`；wheel distribution 为 `0.5.19+gd00d88efc8d6`。发行标签、Python distribution、实际 module version 分别记录，不把它们混为同一个版本字符串。
- 固定五补丁 wheel 的 13 个源码指纹。普通同版本 SGLang wheel 不会因版本号相同而通过。
- NEXTN 为 3 steps / 4 draft tokens，acceptance 阈值 1.0；draft 配置修正为只量化 MTP routed experts；draft view 使用目标模型的 tokenizer/processor。源资产只读。
- C0 采用 8K context、单 running request、最多三张图、384 输出 token、greedy、thinking off。相对公开参考方案的有状态长上下文，这是一项明确的 C0 资源配置取舍；是否容纳真实生产视觉输入、kernel 能否工作、吞吐及显存都待 G4。MTP-off 只允许作为部署诊断，不能混入 C0 主臂。
- manifest 的可信 SHA 必须在离线运行前独立核对。清单和本地文件一起现做现信只能证明自洽，不能证明来源正确。Gemma 的 config pin 同样不能代替权重来源核验。
- 冷启动 CLI 的时限包含从 CLI 开始的校验/安装/启动，但其他准备命令和 C0 再验证也会重复读文件。必须另外记录**整个任务**的准备和启动耗时；不能把多次 hash 或外部服务启动成本漏计成性能提升。

上述源码依据及固定上游链接集中在离线说明中；Gemma config 来自 [固定官方 revision](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json)。

## 4. 为什么需要这些验收约束

### 4.1 一次成功不能掩盖运行中身份错误

只检查 `/v1/models` 不够：服务可以在 completion 中返回另一个模型或不返回身份。更容易漏掉的路径是“有效输出 → 身份错误 → 有效输出”，中间结果又被 supersede、过期或没有被 controller 消费。

实现同时校验每个实际响应，并在 worker 完成处累积 `fatal_contract_errors`。C0 在每局前后、最终 drain 后读取差值；非零或缺失都会阻断比较。普通 DSL invalid 仍按普通失败统计，避免把所有错误都误认成身份违规。源码定位：`src/game_compiler/vllm_backend.py:429`、`src/game_compiler/compiler.py:841` / `:914`、`scripts/run_r16_c0_paired.py:328` / `:463`。既有最终 drain 位于 `scripts/run_wave16_g4_ab_suite.py:227` 所定义的 `_evaluate_game` 内。

### 4.2 180 秒是准入阈值，比较另核实真实消耗

现有 router 按已花费加下一次估计成本决定是否准入，不会在总计恰好达到 180 秒时强行中断一次原生 generation。C0 保留这个调度行为，在 row 记录实际 `charged_inference_s`、accepted consults 和 overshoot；实际大于 180 秒（1e-6 秒数值容差）或超过 32 次的 row 不能进入合格比较。

失败、无效、stale、被替代但已经运行的请求仍收费；没有开始的排队替换不收费。共同 warmup 不进入 episode 的调度与记账，但自己的真实输出和耗时保留。

### 4.3 C0 不产出“看起来有分”的缺证据均值

每个预注册 game/seed/arm 都必须真实完成；最终帧、分数参考、模型输出、实际模式和预算必须存在。观察到零分是有效数据，缺失分数不是零。来源同族变体先归入 component，seed 先在 game 内平均，再按 component 等权比较；bootstrap 重抽 component。

本轮 C0 特意要求每局有真实有效 VLM 输出，以验证新链路正在参与实验。没有咨询的游戏会保留诊断并阻断整次比较，不能删去后另算漂亮均值。`AUDITED_COMPLETE` 仅表示证据完整；晋级仍是 `NOT_EVALUATED_G4_REQUIRED`。

## 5. 本轮实测与未完成项

CPU 最终回归结果：**143 passed、11 skipped、189 subtests passed**，15.94 秒；唯一 warning 是依赖 anyio pytest 插件的弃用告警。测试使用临时中性资产/HTTP fixtures，未生成或模拟官方游戏成绩。

可复现的最终定向测试集（设置为本机实际可用的 pytest/OpenCV 依赖环境后）：

```bash
python -m pytest -q \
  tests/test_r16_profile_integration.py tests/test_r16_request_identity.py \
  tests/test_r16_qwen_profile.py tests/test_r16_c0_paired.py \
  tests/test_ggc_compiler_worker.py tests/test_ggc_macro_router.py \
  tests/test_ggc_compiler_integration.py tests/test_wave14_vllm_mtp_and_challengers.py \
  tests/test_wave15_runtime_closure.py tests/test_wave16_pr1_isolated_eval_and_gates.py \
  tests/test_wave16_pr3_refresh_transaction_and_coverage.py
```

另有此前扩大回归时发现的两项**既有失败**，已经在未修改、逐文件指纹等价于 cc67 的快照复现。它们不属于上面这组通过的测试，不能计为通过，也没有为本 PR 改动行为绕过：

```text
tests/test_wave10_dual_schema_and_scroll.py::DualSchemaTests::test_valid_policy_uses_live_evidence_and_shield_before_dispatch
tests/test_wave10_dual_schema_and_scroll.py::DualSchemaTests::test_cache_crosses_scene_cuts_cooldown_blocks_novel_layouts_and_reset_clears
```

两者均在 lease 层得到 `lease_reject:unsafe_or_invalid_program:observe`；原始快照定向复跑为 2 failed。当前环境缺官方 kit，不用伪造协议包将其改成绿色。G4 仍要验证真实 PolicyV2 能安装、派发并形成控制。

已检查的工程边界：`git diff --check`；运行模块离线扫描；无 `data/` 修改；新增模块 runtime closure；CPU 可执行的 plan-only 入口；只包含运行代码的 ZIP 构建与文件指纹。开发目录生成的 ZIP 是字节/闭包检查产物，带 `source_dirty: true`，**不是可晋级的冻结提交包**；G4 应从 Draft PR 的实际 commit 重新构建。

本机没有官方 `data/gga`、`data/games.json`，也没有模型权重/GPU，因此官方加载器、完整游戏 ID/标题目录扫描和五项完整 preflight 不宣称通过。未创建假 `gga`，未补写 `data/`。缺失官方依赖导致的 skipped 项按 skipped 记录。

## 6. 下一次 G4 的执行顺序与决策

1. 从本 PR commit 创建独立运行目录，准备已审定的 Qwen/Gemma、wheelhouse、Python 和来源清单；不修改现有 Colab 会话。先跑资产/安装/启动检查，保存真实 startup proof。
2. 检查单卡 SM120、96 GB 级设备的实际容量、主机 RAM、冷启动全成本、真实三图输入长度、NEXTN/draft 是否工作、输出身份和 thinking off。MTP-on/off 用同一小组冻结生产请求做部署诊断；这个诊断不能替代游戏配对。
3. 运行两臂共同真实 warmup。短 smoke 只定位 OOM、kernel、schema、动作接线和 timeout，任何 smoke 分数都不用于晋级。
4. 在预先冻结的来源组件、seed、顺序下完成每局 600 秒。先读取 raw score/零分覆盖、schema invalid、dispatch、verified control、实际账单、TTFT/请求和 step 时延、显存/RAM，再解释均分变化。不能仅凭“模型加载了”或 tokens/s 宣称有效。
5. 开发验证可筛候选；最终使用另一个预注册 `wild_holdout` 计划确认。沿用 R16 的工程选择标准：来源均衡平均提升至少 0.02、配对区间支持正收益、尾部没有不可接受的退化、资源满足约束；这是选择规则，**不是 Kaggle 会增加 0.02 的保证**。
6. 再做单实例连续多游戏稳定性和完整时间预算检查，合格后提交 Kaggle 验证是否超过 **0.400**。如果 C0 没有改善，先按生成→安装→派发→实际控制的失败分布判断瓶颈，再安排 C1 时间证据等单独消融；不在首批 PR 中叠加这些变量。

最终结论：已交付的价值是可审计、可运行的 C0 候选路径和真实配对工具；是否比冻结 Gemma 更强、是否超过 0.400，仍由上述真实实验决定。
