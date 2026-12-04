# [提案] G4 配对作业与正式提交放行规约

[提案] 本目录提供可执行的准备、顺序配对运行、原始证据保存、独立审阅绑定和失败关闭的放行脚本。本轮没有启动这些 GPU 作业，也没有提交 Kaggle。gate-tests.json 只记录合成输入的 CPU schema 测试；虚构正例不属于开发分数或正式榜分。

## [CPU 功能验证] 当前状态：BLOCKED

[CPU 功能验证] 本轮最终真实 350ms / 59 格同机复现实验，130ms 对照为漏格 27/59、非 skip 14/59，最终 RTC 仍为 27/59、14/59；没有通过 missed≤12 且 non_skip≥28 联合门。Borrowed Eyes 功能断言通过，但完整增量宿主路径 p95 未通过 <2ms。单元测试和 8 个开关组合通过不覆盖这些失败；CPU 结果不能证明旧 GPU 某次运行的唯一根因。

[提案] 当前不得启动全开 G4 矩阵。cpu-gate.example.json 有意保留未知值，必须从最终、同一 notebook SHA 的真实 CPU 报告填入测量值与证据 SHA；不得填合成测试数字。如果只评测一个因素，factors 与 CPU factor_flags 都只启用此因素；被禁用因素的失败不会阻止独立臂，完整组合须全部过门。

| 证据状态 | 开启因素 | 进入 G4 前的硬门 |
|---|---|---|
| [提案] | 全部候选 | 8 组合独立性、INSUFFICIENT_EVIDENCE 不惩罚、活动程序不中断、过期回复不挂载；报告绑定 notebook SHA |
| [提案] | RTC | 同一 350ms / 59 格 fixture：漏格≤12 且非 skip≥28；部署的 Pennyroyal 版本须有服务端取消后槽位回收证据 |
| [提案] | Eyes | 完整增量路径含解码、历史、校准、hash、UI 提取 p95<2ms；不能仅计按钮内核或平均值 |
| [提案] | Modal | 非 reload 战败恢复、错误弹窗、过期 Coach、活动程序反例通过；真实游戏误重开仍须审阅 |

[提案] 关闭客户端连接不等于 SGLang 已取消推理，server_slot_reclaimed 缺测保留 null。推理延迟、COACH_THINK 或采样改变另立因素，不能与这里的控制器逻辑合并解释。

## [提案] 固定身份、预算与评分分母

[提案] experiment.example.json 是待填模板，路径、40 位 Git SHA、64 位 artifact SHA、具体 GPU UUID 和 SDK 文件 hash 都来自实际暂存目录。先冻结 restart-only 基线和独立候选，再填模板。模板含 null 时 --dry-run 明确 BLOCKED；不能拿另一个候选目录作为 baseline。

[提案] 模型固定 Qwen3.8-Flash-Next W4A16 + NEXTN，MAXREQ=2，一次一局，同一非 H100 GPU UUID。原 Coach 是 **2000 thinking + 1000 output = 3000 max_tokens**；Actor temperature=0，Coach temperature=0.6 / top_p=0.95 / top_k=20。游戏种子 42 / 314159 贯穿 Python、NumPy、SDK 浏览器和 URL。既有后端未设置推理 RNG seed，所以 inference_seed=null 明确保留；同游戏种子不意味着 Coach 输出完全确定，另添后端 seed 会改变对照条件。

[提案] 使用已经启动并预热的 loopback SGLang 服务。runner 只检查服务信息、模型别名、量化、speculative 算法和 MAXREQ，不包含启动、升级或重启 GPU 服务的命令。模型/wheel manifest 内容须由部署者核对实际权重与安装文件，hash 仅绑定该清单；六个 SDK/评测器文件 hash 每局前核验。真实执行还须由既有排程分配 GPU，目录锁只防本 runner 重复运行，不代表整个服务已经独占。

[提案] 固定六款开发游戏 Survivor Draft / CaveBots / Crate Vault / Sigil Deck / Blarglike / Asteroid，两种子、两臂共 24 个完整 600s episode、12 个 pair。Forge 仅允许 S21/S22/S23，公开游戏走显式 allowlist；ID 仅在评测器中，不进入 Agent、prompt 或策略分支。样例路由关闭；禁止修改 data/ 或读取封存源码。

[提案] **默认均分预注册为五个可核验评分游戏 × 两种子 = 10 个配对差值**：Survivor、Crate、Sigil、Blarglike、Asteroid。CaveBots 既有 SDK 无 score reader，raw_best=null、normalized=null 是事先声明的排除，仍必须完成四个 CaveBots episode 和全部时序/恢复护栏。输出明确 score_denominator_games / expected_score_pairs=10。不得事后删坏分，也不能把 133 秒死亡截图当整局得分。

[提案] 五款评分游戏须预先固定 metric、单位、来源和 clipped_linear 的 floor/reference/maximize 定义；归一化为 clip((raw-floor)/(reference-floor),0,1)。模板三个 Forge reference 沿用已审计开发定义；Blarglike / Asteroid 尚须核对实际公开评分配置与 HUD，不能把旧峰值当 reference。若要把 CaveBots 加回均分，须新实验前注册六游戏合同、可靠评分器并完整重跑；当前合同运行后不可改。

## [提案] 最小 600s 矩阵与停止条件

| 证据状态 | 定位阶段 | 游戏、种子 | episode 数 | 用途 |
|---|---|---|---:|---|
| [提案] | B vs C1 | CaveBots、Survivor；42 | 4 | RTC 性能、高分保护 |
| [提案] | B vs C2 | Crate、Sigil、Survivor；42 | 6 | 合成/挂载、谜题推进 |
| [提案] | B vs C3 | CaveBots、Blarglike、Asteroid、Survivor；42 | 8 | 真实恢复、误触发 |
| [提案] | B vs 选中候选 | 六款 × 42/314159 | 24 | 完整确认；每 pair 交替臂序，第二 seed 反序 |

[提案] 定位共 18 episode、理论游戏时间 3 小时，确认 24 episode、理论 4 小时，不视为实测 GPU/wall 耗时。run_pair.py 实现完整确认矩阵；定位使用相同单局 runner 与证据合同，不以不完整 records 强行通过确认 gate。独立因素失败就停止该因素；单 C2 候选可独立确认，不必等待 C1，全开组合不能将三个单变量涨分相加。

| 证据状态 | 确认护栏 | 要求 |
|---|---|---|
| [提案] | Survivor Draft | 每 seed 原始最佳分≥2050；归一化配对回退不得小于−0.02 |
| [提案] | CaveBots | 每 seed missed/2999<20%；Modal 开启时，两 seed 合计至少一次独立确认的非 reload 战败恢复，误重开=0 |
| [提案] | Crate Vault | 每 seed ≥540；保存 319 后动作、状态、Coach 和生命周期；HUD 平台不等于 NO_EFFECT |
| [提案] | Sigil Deck | 每 seed ≥24 且大于配对 B，保存可核验出牌/关卡推进 |
| [提案] | Blarglike | 每 seed ≥5 且大于 B；与旧 HUD 4 同单位 |
| [提案] | Asteroid | 每 seed ≥1260 且大于 B；与旧 HUD 1050 同单位 |
| [提案] | 五游戏开发均分 | 10 个差值完整，平均≥+0.02；任一 pair <−0.02 阻塞 |
| [提案] | 候选安全计数 | unknown 惩罚、活动程序截断、stale 挂载、modal 误触发为经审阅的 0；null 不等于 0 |

[提案] 24 / 5 / 1260 / +0.02 是本轮工程阈值，不是论文或官方已证明的收益。候选截断程序、评分游戏缺 reader、身份改变或运行失败，runner 停止后续作业并保留证据；Cave 已声明排除的 null 分数不触发评分停止。若两 Cave seed 都没有死亡机会，恢复不可测，Modal 证据门保持 BLOCKED；可另行预注册恢复验证，不能凭没见错宣称恢复通过。

## [提案] 执行与证据保存

[提案] 将本目录、基线、候选、既有 coach_trace_extension.py 和官方 SDK 暂存到 G4，填好 experiment.json / cpu-gate.json。以下命令是已准备的执行入口，本轮未执行 GPU 命令。--dry-run / --collect-only 不访问 GPU、HTTP 或浏览器。

```bash
python g4/run_pair.py --plan /content/gga-evidence/experiment.json --cpu-gate /content/gga-evidence/cpu-gate.json --out /content/gga-evidence/pair-600 --dry-run
```

[提案] 只有 READY_NOT_STARTED 且既有 GPU 排程已分配后，执行同一命令去掉 --dry-run。不要更改配置或字节；改动建立新目录和 SHA。每局独立进程，12000 帧、20FPS/cadence4，2999 可决策格；两臂采用相同 trace/图片保存开销，持续服务器缓存用交替臂序控制。单局 wall timeout=950s；失败/部分目录不会自动覆盖。

[提案] 每局保存 manifest.json、trace.json、images/、score-audit.json、safety-audit.json、result.json。trace 含实际 frame/gap、输入/持键/程序、last_action/新回执、计时、观测帧 hash、Coach PLAN/ACT/NEXT/CODE 原文、请求身份、controller events/error、RTC/Modal/因果状态。只保存实际 SDK 观测和历史，缺帧不补造；Coach 原像素附 size/mode/hash。保存开销计入总时间，因此这是统一审计开销下的开发对照。

[提案] score hook 只在评测器读取，不传给 Agent。公开评分缺失就写 null；每个 artifact 保存 SHA256，gate 重新计算 hash，拒绝 NaN/Infinity/bool 分数、缺局、滚动版本、换卡、分母漂移、单位错配和未知安全计数。eligible_for_official_packaging=true 仅表示通过开发门，脚本从不提交 Kaggle。

## [提案] 如何补齐人工审计而不把未知置零

[提案] 候选 safety-audit 初始 MISSING，unknown 惩罚、stale 挂载、误触发和恢复计数初始 null；不能从“日志没写”推断 0。审阅者核验完整 trace、snapshot、Coach 请求/响应、controller 生命周期与官方回执，再在 evidence_root 内填写 review.example.json 的副本；原 result / trace 保持不变。

[提案] review 必须绑定 run_id、notebook SHA、trace SHA、审阅者与 UTC 时间，明确覆盖全部 decision / modal attempt，未解决窗口数=0。核对动作响应窗、scene/crop、唯一回执和完整结束，NO_EFFECT 还须背景 no-op 校准；缺一即 INSUFFICIENT_EVIDENCE。每个冷却/封禁/复读拒绝须引用合格 NO_EFFECT 才能填写 unknown_penalties=0；reply 身份与当前 epoch/crop 对齐才可填写 stale_reply_attaches=0。留有不确定性继续 BLOCKED。

[提案] modal_events 每项写 kind=confirmed_defeat 或 false_positive、decision_frame、witness_images 的相对路径和 SHA；恢复项还要 recovery_frame、non_reload=true，并从 receipt/document 边界和后续进展画面证实。attach_review.py 核验 frame 存在、图片 hash 和事件/计数一致性，语义判断仍由独立审阅承担。黑屏、场景变化或一次点击本身不够。确认没有 modal 也须审阅完整片段后显式填 0。

[提案] score 缺失可填独立 HUD 审阅：raw_best、metric、unit、score_source=hud_independently_verified 和截图 witness；两臂须采用同一来源。无法辨识或峰值未覆盖时继续未知。Cave 已排除时不能借此入口加回分母。命令只生成 result.reviewed.json，保留原件：

```bash
python g4/attach_review.py --result /content/gga-evidence/pair-600/crate_vault-seed-42/combined/result.json --review /content/gga-evidence/reviews/crate42-combined.json --evidence-root /content/gga-evidence
python g4/run_pair.py --plan /content/gga-evidence/experiment.json --cpu-gate /content/gga-evidence/cpu-gate.json --out /content/gga-evidence/pair-600 --collect-only
```

[提案] collect-only 优先使用 reviewed 文件，生成 runs-reviewed.json / gate-reviewed.json，不运行缺失 episode。独立调用 gate：

```bash
python g4/evaluate_gate.py --runs /content/gga-evidence/pair-600/runs-reviewed.json --cpu-gate /content/gga-evidence/cpu-gate.json --evidence-root /content/gga-evidence --out /content/gga-evidence/final-gate.json --factors rtc eyes modal --candidate-arm combined
```

[提案] 打包前另须通用性 AST、离线依赖、无样例路由、无封存数据进入制品的审查；本 gate 不替代代码审查。冻结 artifact SHA 后交既有打包入口，正式出分裁决见 review.md。

## [CPU 功能验证] 本目录实际验证范围

[CPU 功能验证] 本目录已做 Python 编译，14 项合成 gate/schema 测试和 5 项审阅绑定测试全部通过，覆盖计数、NaN、SHA、分母、GPU、预算、单因素门、跨局图片、错误 trace、不存在的恢复帧和擦除已记录截断的拒绝。没有真实 G4 端到端运行/性能验证；SDK 接口或评分单位不符时预检/单局会失败，不能改默认值假装通过。

