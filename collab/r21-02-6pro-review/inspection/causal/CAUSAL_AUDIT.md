BLOCK

# R21 因果账本与 r4 状态机独立审计分报告

## 对象与结论适用范围

原始冻结候选为 `eyes-r4/candidate.ipynb`，SHA256 `f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493`。初次 17 用例复测的 RTC+causal 临时组合候选 SHA256 为 `9563a7f4331217d71c7e8f7d351a5e0bf2785b4cee4b83ea07c3c6f729d3aadf`；该阶段结果保留。最终追加完整 pair sweep 分离断言后，18 用例实际重跑在 `review-fixes/eyes-r4-fix/entry.ipynb`，最终对象 SHA256 为 `a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea`。补丁与候选均未因追加测试而修改。

最终 18 个定向因果回归在旧基线上全部触发问题，在最终候选上 18/18 通过。这是对请求第 4–12 项为主、包含新局清理的子用例集；**18 这个数量不是用户要求的正式 14 项整套测试，也不是基线全部功能的通过率**。其中一像素时钟连续场景完整走 `Agent.step`，完整 sweep 后的清理调用真实 `Agent._new_game`；多数账本用例走真实 `_send → Compiler → EvidenceLedger.begin/observe/_classify/finish`；pair/shop 分支的正负结果消费测试则明确注入标记过的合成 settlement。它们不证明真实模型生成了可用控制器、真实点击产生了进展，或游戏得分已过门。

CPU 夹具只执行 notebook Cell 10/13/15/16/18/19 的真实源码；外部 SDK `Action`、按键集合和 observation 表面为明确的合成替身。没有读取封存游戏、游戏帧、模型权重或 GPU 状态。SDK 官方完整实现未提供；账本接纳语义受到这一来源限制。

## 已读源码与调用关系

已按任务要求查看 Cell 6 的变量/目录绑定、Cell 10 的后端及 RTC 运行时、Cell 19 的外层 `Agent.step`、Cell 20 的落盘/断言。因果子任务完整读取了 Cell 13 的 `QwenAgent` 全类、`EvidenceLedger` 全类、`CtlState`、命令解析与 Compiler、`_be_*` 接入函数及 r4 overlay，沿调用者与消费者确认生产运行路径。`Controller` 沙箱、RTC token、Coach 审计的深入修复由并行 RTC 子审计负责。

此外完整读取 `eyes-r4/r4.py`、`build_r4.py`、`verify_r4.py`；`beta-r2-r3/inputs/{integration,evidence,apply_eyes}.py` 与 `build_beta.py`；c45 的 `commit1/apply_rtc.py`、`test_rtc.py`、`commit2/test_evidence.py`，并以完整对应实现和逐行差异对照 c45 的 evidence/integration。c45 的 `apply_eyes.py` 与 beta 同名源在附件中 SHA 完全一致。c45 的独立 `rtc_runtime.py` 不在附件内，运行实现存在于冻结 notebook Cell 10；不能把缺文件的外置测试直接当成已原样执行。

运行调用关系：外层 `Agent.step` 把非菜单决策交给 `QwenAgent.step/_step`；`_be_observe` 先更新账本；已挂载 Controller 返回命令提案；`_ctl_step` 解析命令并走 `_be_send`；底层 `_send` 调用真实 Compiler；只有返回非 `skip` 的动作才进入 `EvidenceLedger.begin` 并绑定 r4 提案。下一 observation 的接纳回执与完整帧窗产生结果，由 pair/shop 消费。源码中的 r4、evidence、integration 已内联在 Cell 13；附件中同名 `.py` 是冻结来源，不会在最终 Notebook 自动导入。旧 verifier 从外置 beta 模块和最小 QwenAgent/CtlState 替身构造 runtime，因此不能替代新候选真实入口验收。

## 四层证据与边界

| 层 | 实际字段/生产者 | 消费者与拒绝条件 |
|---|---|---|
| 动作提交与回执 | `pending.seq/sent/tool/command/ops/epoch/crop/action_identity/representation_complete` 由真实 `_send` 后的 `begin` 生成；`_r4_bind_sent` 只绑定 `after_seq`、命令、epoch、crop 一致且确实发出的提案 | `observe` 要求 `ok=True`、无 error/dropped/notice/replaced，整数 received/effective frame、正确 tool 与下一个网格起点。SDK 不要求存在 seq；host seq 是内部身份。若 runner 额外提供 command、host_seq、params，冲突会拒绝。 |
| 完整执行窗口 | `be_frame_hashes`、`_hashes`、`_hash_conflicts`、`frame_coverage.expected/present/full`、`effective_frame/end_frame/completed` | 矛盾帧不可复活，缺中间帧保持 UNKNOWN。漏一个决策格丢弃 pending，但不清掉同场景基线和点位冷却。crop/epoch/真实场景边界才清场。 |
| 中性背景对照 | `baselines` 元组含开始/结束帧、前后像素、epoch、crop、原始帧是否完整且静态 | 要求相同 duration、相同场景/裁剪、起点空间相近，两个窗口严格不重叠，均在动作之前且最近 30 格内；未来、旧、共用端点的控制窗不可拿来产生负证据。一像素时钟完整但非静态，仍 UNKNOWN。 |
| 可归因效果 | `attributable_action_effect`、`visual_response`、`net_pixels`，`score_or_progress_delta` 始终空 | NO_EFFECT 需要接纳、完整动作表达、完整静态原始帧、两个独立静态中性窗。方向 EFFECT 还要求本次 tap 的方向、相同 track ID、对齐位移及该 track 前后位置附近的实际变化；不能拿别处像素变化凑数。点击/drag 的视觉变化仍保守 UNKNOWN，不伪造进度。 |

`action_identity` 记录的是本地实际提交参数。历史 receipt 不含 seq/command，仍依赖 SDK 对 tool/received/effective frame 的真实语义与单一输入所有权；它不等于已经独立审过官方 SDK 的强制参数回显。

## 确定缺陷与实际修复

原始 Cell 13 `pair_interact_cycle`（2806–2910）把 target/drag 的 NO_EFFECT 送入 `_r4_pair_after_success`，可直接点击 end。`_r4_record_send`（2763–2765）还把尚未发出的提案记为 `h.seq+1`，拒绝回执、旧结果和其它动作容易让状态机永久等待。现在只有实际 `begin` 绑定 seq；未发、拒绝或断链均无负罚地收敛；target 成功身份才允许 end，一次成功至多实际发一次 end。

原始 `work_and_shop_cycle`（2944–3009）返回 work 提案时就减 `work_left`，即便动作没发出；UNKNOWN 店铺不换点。现在真实非 skip 发出时才减计数；UNKNOWN 只向下一店铺轮询，匹配的 NO_EFFECT 才对精确命令点设 15 格冷却。额外修复了第二次店铺 NO_EFFECT 走通用点击邻格冷却的问题：店铺 pending 带本次绑定的 `cycle_kind=shop`，不再遮蔽附近另一店铺。

原始 `EvidenceLedger.observe`（2142–2206）把单格抖动与 scene/crop 一起清空，且接纳没检查 `error`、Python bool 可被当成整数帧。现在错误冲突和 bool 帧均保持 UNKNOWN；仅决策缺口保留同场景基线/冷却。`finish` 的未知不再清除已验证负计数，EFFECT 清零，只有第六个完整、可归因 NO_EFFECT 才触发该专用 handoff。pair 扫完一轮的显式交回独立于该计数。

原始方向 EFFECT 只需要任意位置有 net pixels；加入当前 track 位置附近的局部见证后，远处时钟或无关像素不再补足本动作的 EFFECT。新的动作表达校验检查 sequence 的步数、请求总时长与实际编译时长以及必需键/按钮；比如请求 1000 ms hold 而工具上限裁成 100 ms，结果保持 UNKNOWN。

两次合格的同短动作缺基线未知后，可插入两个独立中性 wait 窗。短动作上限 300 ms；同一动作匹配的未知间隔最多 15 格；限频 30 格；总预算 12 格，启动前检查剩余窗口能否在预算内完成。观察面积变化大于 2% 不安排此校准。完整帧、空间/时间对齐失败就取消计划并保持 UNKNOWN，不复用破损窗；两个中性窗仅帮助证据收集，不自动承诺 EFFECT/NO_EFFECT。

原始 `_r4_expand_spec`（2578–2597）先把全部合法二元数值 tuple 当作点，后面的 y-band 分支永远无法表达文档所称的 band。新增明确 `{'yband':[lo,hi]}` 和 `('yband',lo,hi)`；普通 `(x,y)` 继续是点。范围、bool、缺项、颠倒上下限、无穷数、空明确选择器有可执行反例；更新实际 Coach 使用的 `_R4_BE_HELP`。

原始 `_r4_board_shaped_defaults`（2648–2654）实际只对顶部区域成立。三点一行从 y=100 平移至 y=400 后，默认策略会改为源点×中部全部目标，甚至重新选择自身。修复后默认角色来自同一有界几何边集合；量化以点集自己的最小坐标为原点，不按绝对屏幕高低推断游戏角色。回归对 top/middle/bottom 三组平移后的实际 source/target 序列断言一致。35 单位网格仍是候选枚举尺度，不是某个真实游戏棋盘邻接关系的证明；这是通用提案逻辑的行为变化，需要真实开发集和 B 路另外验证。

## 请求 14 项矩阵中的因果覆盖

| 请求项 | 本子任务测试 | 真入口与合成边界 | 尚未证明 |
|---|---|---|---|
| 1–3 | 由 RTC suite 负责 | 本子任务 `_be_send` 已接入 committed/open-tail helper | 不用本 18 用例代替 RTC 结果 |
| 4 | `04_one_pixel_clock…`、`04_incomplete_calibration…`、中性窗独立性 | 一像素时钟连续调用真 Agent.step；失败/限频/预算用真实账本与发送 | 官方 SDK 采样时间/耗时与实际帧对齐 |
| 5 | `05_trichotomy…`、`05_partial_timed…`、`05_threshold_edges…` | 真 Compiler、发送与完整账本；合成像素、track witness | 实际 Tracker 的玩家识别质量；click/drag 因果效果仍 UNKNOWN |
| 6 | `06_gap_drops_pending_preserves_scene` | 真账本，完整/缺中间帧和缺决策格 | 历史 142→0 的同一原始轨迹/分母；59 格正式 runner |
| 7 | `07_broken_receipts…`、`07_receipt_conflict…`、空候选恢复 | 发送与 host seq 真实；部分 cycle settlement 人工注入 | SDK 官方回执源码及实机输入所有权 |
| 8 | `08_pair_unknown…`、`08_empty_candidates…`、tagged selector、translation geometry | 真 `_send/begin`；消费分支注入标记过的合成结果 | 真实 68 帧候选质量和模型选择器输出 |
| 9 | `09_end_only_after_target_effect_once` | click 与 native drag 都先真发送，再注入匹配正/负结果；end 未实际发出时不消耗成功身份 | 真实 target/drag EFFECT 仍需实际因果见证 |
| 10 | `10_work_counts_actual_sends_clicks_bound` | 提案不减 work；真发送才减；Compiler/grammar 20/21 由组合源码执行 | SDK 的完整动作边界仍需官方 runner |
| 11 | 两个 `11_…` 用例 | 主分支部分注入结果；第二店铺近邻反例使用真实 `_classify` NO_EFFECT 和 `h.buttons` | 真实 UI / 商店效果 |
| 12 | `12_six_negative…`、`12_explicit_pair_sweep_separate_from_six_and_reset` | six 路径是真 `_send/observe/_classify/finish`；完整有限 pair sweep 真发送四个 source/target 动作后使用 labelled UNKNOWN settlement，断言仅 sweep reason、计数为 0、无负罚；再调用真 `Agent._new_game` 验证复位 | 正式 runner 的完整窗口与跨局上下文 |
| 13–14 | 主体由 RTC suite 负责 | 本子任务另执行完整 sweep 后的新局证据/状态清理 | 不用本 18 用例代替 handoff token/Coach 验收 |

## 可重现材料

冻结补丁 `review-fixes/patches/causal_patch.py` SHA256：`39218c05c0496fd603a4d147858774c53bf1a5fa4ad7febddec25fc91c406f7e`。

最终冻结测试 `review-fixes/tests/test_causal.py` SHA256：`5539c9b7fe780e4faf27f74c63ec1dd8873063995424bb70a4aef9d569541846`。此前 17 例版本的 SHA 为 `4d0be951a5614969ae60b4963b59faa18a03218658920da6ee8e9c023256be5f`，其结果保留为历史复测记录。

复现命令：`python review-fixes/tests/test_causal.py NOTEBOOK_PATH OUTPUT_JSON`。同一最终脚本分别对原 `f0f8910f…` 和最终 `a4dcf7f5…` 执行；最终原始结果在 `inspection/causal/baseline-final-entry.json` 与 `inspection/final/causal-final.json`，SHA256 分别为 `8b5fde497c1238c562733517d26c4d60de89f9c296bd017769959bb7490fee97`、`6ccb03159dc0fba1b6460a8319cca674595448664064c512f0cd7932a73bedd4`。前 17 例结果仍在 `inspection/causal/baseline-entry-results.json` 与 `inspection/causal/combined-causal-results.json`。定位 JSON 为 `inspection/causal/symbol-map.json`，现包含 baseline、临时组合与最终对象的全部相关符号范围。

不能复验的门包括：原版 59 格固定 350 ms SDK 注入轨迹、68 张逐样本且封存链明确的快照、最终生产包 Cell 20、原模型热机的 B 路和 HUD/raw score。旧 `verify_r4.py` 使用最小 agent stub、外置 beta 实现、手写 host.result，且其 `confirmed_vs_insufficient` 本来断言不推进；它不满足本轮 14 项要求。以上剩余材料应在总报告中保持 BLOCK，而不把 CPU 子集的 PASS 扩大为实机放行。
