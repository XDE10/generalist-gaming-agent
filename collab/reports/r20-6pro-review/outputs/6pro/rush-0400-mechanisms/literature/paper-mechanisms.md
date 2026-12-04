# [提案] 五篇论文及六份框架源码的机制移植审查

本节的 `[提案]` 表示“面向 GGA 的移植尚未经过同种子 600 秒实测”，其中引用的论文与源码已读取并核对。论文自己的结果保持原 benchmark、预算、模型与评测口径，不归入 GGA `[正式榜分]` 或 `[开发对照]`。本次仅检查框架、公开文档和论文，未读取封存游戏源码，未运行 GPU 或模型训练。

## [提案] 版本固定与最重要的三项纠正

所有路径相对 `D:/Projects/generalist-gaming-agent/`。`source-index.json` 记录每份引用文件的完整 SHA256、页码/行范围、上游固定提交链接；七篇总表的 AutoPILOT / PlayScriptBench 部分见另一份接口审查。

| 证据状态 | 资产 | 固定 HEAD | 直接核验结论 |
|---|---|---|---|
| [提案] | SIGame | `c3437bdc84208974a05cfd784e7c3ab0be32cb75` | 200ms RTC FIFO、单在途、真实输入与队列分离，有可移植实现 |
| [提案] | GameWorld main | `84f624bd1e120d30aeebf2eb42a39410e24d3bd4` | 官方论文基线 100 steps、默认推理暂停，不等同 GGA 实时协议 |
| [提案] | GameWorld fine-control | `4fd0577593fe800de782330bec6af0b0a1ccf8f8` | 400 steps、默认键动作 100ms、默认推理暂停；版本文档明确与论文成绩不可直接比较 |
| [提案] | GameDojo | `034aa9602a7ace355079f051b10ad8941ff1ac54` | 200ms packet = 六个 33.3ms 子步；论文 history=2，CLI 默认却为 20，运行参数必须固定 |
| [提案] | GameScaling | `6166c94c9c8803524e8e9636680e69942e9fbfaa` | Qwen3.5 的训练后模型及统一动作客户端；只取语法边界/执行语义，不引入新权重 |
| [提案] | PlaySuite | `3370d24fd00052eeb0120f7784eee312413fbe29` | 本地上游仅 README 和两张图片，代码与数据声明 coming soon，不能把它写成可直接导入的 harness |

[提案] **30.90% → 47.80% 并不是“同一个 Qwen 加一个 Code Prompt”。** SIGame PDF p13 / A.2–A.3（p19–20）比较的是训练后的 RTC-2B 直接控制（一次 180s）与 Qwen3.8-27B 代码开发（最多八次 60s 提交、262,144 developer output tokens，并报告开发过程中最佳有效提交）。模型、预算、接口均不同。A.7（p22–23）的同模型子集才消除模型差异，但仍有不同执行次数、日期、硬件与服务负载；trajectory-start 对 RTC6s 的均值提升 +5.84pp，描述性 95% 区间 [-1.60,+13.15]。因此可据其机制提出实验，不把 16.9pp 映射成 GGA 涨分预期。

[提案] **GameWorld fine-control 不提供“固定 200ms chunking + Qwen3.8-Flash-Next 专属防卡死”。** `docs/fine-control-2026-08.md:3–25` 与 `runtime/runtime_config.py:23,34,43` 明确默认 `pause_during_inference=True`、400 步、history=2 轮；duration 映射是 20/200→50ms、400/500→100ms、700/1000→200ms、2000→500ms。`qwen35_general/models.yaml:45–49` 仅证明该模型配置存在，不能据此声称高频收益来自它。

[提案] **没有查到 SIGame “progress==0 的固定 Code Revision Prompt”。** 实际反馈过滤了私有分数：`coding/submission.py:198–229` 仅提供 ticks、real_seconds、error、termination、policy_version、visual_calls、pending_actions、missed_ticks，并设 `success=None/success_available=False`。真正循环是检查 RGB/输入/时间证据、改代码、再提交，而不是把 host score 零值回灌开发者。

## [提案] 机制提取与 rush-0400 移植表

| 证据状态 | 来源与准确定位 | 提取出的机制 | 适配当前 notebook 的最小入口 | 约束与可证伪指标 |
|---|---|---|---|---|
| [提案] | SIGame PDF p4 Eq1、p33 Eq6–8；`realtime/direct_model.py:15–22,247–298`；`runtime.py:154–200` | `c=ceil(L/200ms)`、`lead=c+1`；请求附 committed queue；回复 append 到届时剩余队列，不重放已消耗前缀 | `program_left_s` 尾部发单在途请求；用 request ID、scene epoch、crop、程序 owner 和剩余计划绑定结果 | 不覆盖活动程序；应量测 committed coverage 与 response-ready 时间，而不是只数 HTTP 完成 |
| [提案] | SIGame `runtime.py:59–60,154–178,202–255` | `eligible_tick=floor((receipt-origin)/tick)+1`；单 policy 调用在途；旧 epoch 的结果丢弃 | ready Actor 结果等待原程序自然结束，在下一合法决策点挂载 | 严格 next-tick；“零额外空格”可以作为目标，“收到即0ms”不是论文语义 |
| [提案] | SIGame PDF p33 E.2；`direct_model.py:254–298` | 七帧偏移 `(-90,-45,-15,-5,-2,-1,0)`，最近120条实际 input/reset 记录 run-length 压缩，当前队列带 sequence | 保留当前两图 Coach 协议，仅加入实际剩余队列与对应时间；更多历史另做单变量 | 不把七图预算叠进 Commit1；FPS/帧龄/scene不同必须丢弃不兼容历史 |
| [提案] | SIGame `skills/game-policy/SKILL.md:7–58`；PDF p20 | `step(frame,state)->(action,state)`；state 跨 in-run reset 仍存在，必须用 epoch 自清；只用 RGB、自己的输入/时间，退出释放按键 | 继续用现有 `control(s)`、已有 reset 清理与 receipt；借宿主计算结果供控制器消费 | 不移植其外部 OCR/SAM/depth/JEV 服务，不把私有 evaluator score 提供给控制器 |
| [提案] | SIGame `coding/realtime_mcp.py:170–186`、`submission.py:222–225` | 先有可执行的小策略，提交后读实际 RGB/输入结果修订；失败与未知 usage 独立记录 | 向 Coach 传 `program_id/status/reason/alignment` 短失败摘要，让其修订 `control(s)` | `INSUFFICIENT_EVIDENCE` 只能请求新观测，不写“动作无效”或封禁 |
| [提案] | GameWorld PDF p25–27；fine `coordinator.py:362–375,406–469` | 动作合法性→执行→测量 requested vs wall duration→明确 lifecycle 继续原步数预算 | 用现有官方 action validator 和已有记录补充动作请求/完成差，重启不重置600s预算 | GameWorld `gameAPI.getState/reset` 仅是 evaluator 特权，不移植到GGA agent |
| [提案] | GameDojo PDF p20–21 A.3；`bossbench/keymouse.py:1–25,121–139` | 6个子步键集合，持续按键连续保持，空集合释放，新按下只发生于 released→held；格式非法回 neutral 并计错 | 只把“提交 vs 保持 vs 释放”语义落实到已有 GGA action/program，不更换动作编码 | GGA20FPS=50ms帧，无法无损执行33.3ms粒度；不要把六子步硬拷成每4帧接口 |
| [提案] | GameDojo PDF p26；`bossbench_llm/run.py:87–125` | 实时延迟模型 `lag=floor(latency/0.2)`，先执行neutral lag steps，终止时丢弃迟到动作 | CPU测试报告 deadline missed、queue empty、有效输入覆盖三种分母，验证旧请求不能跨终局生效 | GameDojo这个仿真实时执行器不是GGA程序续持语义，不能把它的 lag 数当GGA漏格 |
| [提案] | GameScaling `gamescaling/action.py:68–81,196–217`；`policy.py:52–75,180–229` | 只执行最后闭合 `</think>` 后的动作；未闭合思考视为truncated；默认lenient=false；history只保留合法动作/noop并剔除旧推理 | Coach/Actor解析必须区分结构错误、CODE:none、运行异常、手动handoff，逐项有因果标签 | 不开启从未闭合think中猜动作；不要把论文模型训练用74-token vocabulary强加当前Qwen |
| [提案] | PlaySuite PDF p23、25；README:29–30 | readiness polling+复用浏览器降低固定开销；history和加“strategy”提示词并非必然收益 | snapshot50 使用隔离browser contexts复用browser；固定预算排队；只传当前支持的结构化状态 | 该论文在time-paused不同游戏集上测得，不能据此改COACH_THINK或声称90s必完成50局 |

## [提案] SIGame RTC 精确时间合同

[提案] 令 tick `Δ=0.2s`，`h_i` 为来源时间明确的视觉历史和真实输入，`Q_i` 为发请求时尚未执行的计划快照。论文 Eq1 为：

```text
c_i = M_theta(g, h_i, Q_i)
Q_now <- Q_now || c_i
```

[提案] `Q_now` 是回复被接纳时仍未消费的队列，不是请求时 `Q_i` 的复制。代码 `Runtime.submit` 为每个动作分配唯一 sequence，append 到当前 `self.actions`，来源 epoch 不符直接 `action_expired`。`context` 把 queue 和 `inflight_sequences` 分开，`actual_inputs` 来自 `input_sent / input_not_sent / reset_boundary`。它没有以“计划中的动作”替代实际输入。

[提案] 在固定延迟、无额外dispatch延迟、队列不空的理想周期假设下，论文 Eq6–8 为：

```text
P >= L
C = T >= L
H_plan = P + C >= 2L
W(e) = d_e - v_e
D(e) = s_e + P - v_e,  P <= D(e) < P + T
```

[提案] `P` 是发请求时剩余输入覆盖时间，`L` 是到有效回复可用的延迟，`C` 是新chunk覆盖时间，`T` 是请求间隔。加长预取窗口减少队列空洞，同时加长新视觉改变控制的最坏时延；不是窗口越长越好。源码用 `chunk_ticks=ceil(latency_ms/200)`，`lead_ticks=chunk_ticks+1` 留出一个格的对齐余量；配置里的3s response floor是下界，实际 `L=max(inference,floor)+dispatch等待`，不可把它当上界。

[提案] 对本任务350ms注入：只在 `0 < program_left_s <= .35` 时检查，若200ms轮询第一次落在`.2s`，本次剩余覆盖不足350ms；还会有至少一格空洞。要达到连续覆盖，必须用实测请求延迟+帧龄+下次tick取整决定准入，或在尚有0.4/0.6s覆盖时预取。保持现有0.35s阈值的补丁应明确它只是固定阈值筛查，并报告真实分布；不得预写“0ms无缝”通过。

[提案] `non_skip_actions` 也不等同受控tick：一个0.6s程序可一次non-skip提交覆盖3格，其余两格`skip`在宿主继续执行。59格里≥28次新程序提交需要平均程序间隔≤0.421s；若保持3格程序且禁止中途替换，单靠预取无法把提交数变成28。该门必须与 `input_covered_ticks`、`queue_empty_ticks`、`deadline_missed_ticks`并列保存，不能靠每格重复提交造数。

## [提案] SIGame 完整 Prompt/API 提取位置与 GGA 改写边界

[提案] 原始完整 system prompt构造函数、developer prompt、58行controller contract、公开反馈字段及revision reminder已逐行原样提取到 `sigame-prompt-extracts.txt`。它是审计附件，非本项目运行时代码。

[提案] RTC system prompt明确：游戏在推理时继续、200ms格、单在途、FIFO append、看完committed queue后规划、reset只可在末行、最晚下格生效。开发提示让Qwen先读TASK/TOOLS/skill，写`policy/policy.py`，最多八次submit并看真实反馈修订。接口原型为：

```python
# SIGame原始API，参见对应文件哈希和行号
step(frame, state) -> (action, state)     # frame:uint8 RGB numpy; fresh submit state=None
context() -> dict                       # 自有时间、源帧、epoch、剩余队列、输入事件
jev(frame, questions, instructions=...)  # 可选外部固定选项视觉服务
vision(frame, kind, **parameters)        # 可选外部OCR/SAM/depth
```

[提案] GGA保留`control(s)`并只提供宿主CPU提取的视觉候选、自己的官方回执和时间状态。用于两次完整NO_EFFECT后的**新拟定**修订摘要（不是谎称SIGame原文）可以是：

```text
EXECUTION_REVIEW:
program_id=<id>; scene_epoch=<e>; crop_box=<box>
receipt_id=<unique>; window=<start,end>; completed=true
input_accepted=true; visual_response=<raw>
background_calibrated=true; attributable_action_effect=NO_EFFECT
score_or_progress_delta=<observed value or unknown>
Two fully aligned executions produced NO_EFFECT. Revise the action/state transition,
or request a bounded handoff. Do not repeat this program during its 10-tick cooldown.
If any alignment/calibration condition is missing, status is INSUFFICIENT_EVIDENCE:
request new evidence; do not penalize or ban the action.
```

[提案] 此模板只使用GGA已允许观察的证据，不加特定游戏/标题/文字规则。分数或生存推进无法确认时明确unknown，不能把像素无变化升级为分数无推进。完整程序未执行完时不触发该反馈或冷却。

## [提案] 另外三类可复用工程细节

[提案] **GameDojo：用原子输入状态表达动作。** keymouse语法是一行`<|action_start|> X Y Z ; K1 ; ... ; K6 <|action_end|>`，每组最多4个键。`keyboard_timeline`维护最后held集合，精确生成pressed transition；这是防止重复按下、松键失衡与键粘滞的接口参考。论文p26的2轮历史并不等于400ms回看：实时模式每次调用可跨多个lag step，必须按源时间记录真实跨度。CLI默认20轮仅是通用Lumine客户端默认，不能用于复述论文结果。

[提案] **GameScaling：严格解析和可控历史比新模型更容易移植。** `PolicyConfig.history_len=5`、`history_think=0`、`lenient_parse=False`；`reset()`清空history。action parser不会执行未闭合think里的示例字符串。若需要保留原模型响应供审计，应存raw文本，但给策略的下一轮history用“实际解析并执行的动作”而非任意输出片段；同时仍须保持receipt未到时的unknown，不能把解析通过当执行通过。源码未提供本任务所需的三对齐NO_EFFECT或六格modal重开状态机。

[提案] **PlaySuite：复用浏览器、缩短固定等待，勿混淆时钟。** 论文p23将启动固定开销约90s降到8.3s，步骤是readiness polling与browser reuse；其后8 worker吞吐数字来自H100、time-paused协议，本任务不采用该GPU或承诺相同吞吐。适用于CPU快照的移植是复用浏览器进程、每局独立context/目录、固定deadline、每次读取真实首帧可用状态。p25显示添加strategy字段和few-shot均未提升平均分，history k=0→3在两套子集均退化；因此不能把新增长失败文字+更多帧+控制器接口一并作为“Borrowed Eyes单变量”。

## [提案] 移植优先级与停止标准

[提案] 第一优先是把现有程序尾部、请求发起、reply-ready、合法挂载串成可审计时间轴，用队列覆盖证明预取降低空洞；CPU注入只验证这个调度机制。第二优先是宿主状态接口和明晰的控制器生命周期，编译/运行/弃权分开统计。第三优先是以同epoch、同crop、唯一receipt、完整窗口和背景校准为门的失败反馈。Modal重开需在普通场景大变、胜利、升级商店、加载、暂停等干扰下测误触发；45%像素跳变仅启动怀疑，不能自行确认战败。

[提案] 任一旧scene结果能挂载、已消费动作被重插、活动程序被中途像素门截断、未知证据能冷却、或原有高分护栏下降，均停止该臂。论文和库里出现的privileged state、暂停时钟、游戏专属semantic map、网络视觉服务及训练路径均不进入本轮GGA补丁。
