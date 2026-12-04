# 给 Argon 的下一轮 GGA 执行与审查任务

目标是用可复现的证据确认哪些修复能改善真实动作效果和分数，最终超过 Kaggle 0.400。先盲标与校准，随后补四类真实运行检查点。保持独立证据分支，不合 main，不接动作排序，不碰封存集，不修改 data/，不加按游戏名或 ID 专用策略。不得启动、重跑、修改或停止现有 G4 对照。采集和模型评测严格离线，超过 50 MB 的云资产只云对云流转。

## 要读的材料

- 本目录的 EVIDENCE.md、ARGON_CHECKPOINT_EXCERPT.md、checkpoint-coverage.json、official-targeted-probe.json、corpus-summary.json、corpus-source-audit.json、盲审图和标注模板。
- PR #17 https://github.com/XDE10/generalist-gaming-agent/pull/17 与完整实机数据 https://github.com/XDE10/generalist-gaming-agent/blob/ba38799a9f841d8eac5f8ebadd8da6d94ba519e2/collab/reports/r19-kaggle-breakpoints/summary.json 。
- PR #18 https://github.com/XDE10/generalist-gaming-agent/pull/18 与原版对照证据分支 https://github.com/XDE10/generalist-gaming-agent/tree/codex/r19-colab-public-pair-evidence 。该分支可能仍在等待首组归档。遇到缺失先查状态并标待验。
- 原版通用路线、6Pro 与旧版的三个 600 秒开发对照 https://github.com/XDE10/generalist-gaming-agent/blob/a4cd22fa2111c284f9a820cafe780e98a607f6d9/collab/reports/r19-public-reference/PAIRED_RESULTS.md 。
- 官方比赛 https://www.kaggle.com/competitions/generalist-gaming-agent 及 rules、leaderboard、code、discussion。核对许可与可用输入，只使用官方规则允许的资料。

## 1. 先盲标，后解盲，再校准

从 blind/ 的 109 个优先窗口开始，用 blind-extension.zip 补足稀有层并覆盖剩余 479 个候选。逐条填 full-labels-to-complete.jsonl。只看同一 before 和 X/Y 各三个后续时点，判定 ATTRIBUTABLE_EFFECT、NO_EFFECT 或 INSUFFICIENT_EVIDENCE，记录哪个臂更可能包含动作以及具体像素区域、被控主体、UI 或状态里程碑。相同 NPC、粒子、时钟、自动动画归背景；观察窗短、图像看不清、可能潜伏状态、有覆盖输入或多重归因时标证据不足。模型标注填实际模型标识。另给可以由人工独立确认的盲标清单，不能把 Argon 自己的标注记为人工标注。

完成后再读 full-review-key.json、teacher-only.jsonl 和回执，核对哪一臂执行了动作、输入是否重叠、两次回放是否一致。逐组审查延迟候选、实际持续按键和静态死区的样本量。不要把短键当持续按键，不要把画面有变化直接定义成得分推进。先用 train 来源定阈值，冻结后只在 development_validation 来源检查。分组 bootstrap 用游戏作为抽样单位，公布实际样本数、混淆矩阵、unknown 率、真实效果召回、背景误报、区间和每游戏反例。保留已通过与实际未覆盖两类记录。目标召回 ≥95%、背景动效误报 ≤20%；独立人工支持不足时维持观察和校准工作。

校准前核查 score_annotations.py。当前实现只按 codex_ 名称前缀识别部分模型标注，且用逐来源留一折重复选阈值。正式验收先显式记录并验证人工标注来源，模型标签仅用于试评。固定按语料的 train 和 development_validation 切分拟合与验证，校验同源分组零交叉。

## 2. 按实际事件补齐四类检查点

在已确认合规的开发来源上，通过 CPU 回放或日志对齐提取以下四类，硬性要求真实原始证据，不用代理画面变化冒充已验证效果。

1. CP_PRE_FIRST_EFFECT：找到首个回执与时窗对齐且经无输入对照验证的可归因效果，回溯其前 3–5 个决策格。
2. CP_REPEATED_NO_EFFECT：同一动作或可证明的交替动作连续至少三次被确认无效。unknown、中断、视图变化或其他输入即打断计数。
3. CP_CONTROLLER_HANDOFF：从 POLICY_ACCEPTED、挂载/卸载、owner 变更的实际帧提取，保留策略代际、候选队列、动作回执和有效控制首次出现的时间。
4. CP_POST_PRIME_FAIL：先有经确认的准备动作可见效果，再由下一个真实动作失败、被拒或无推进触发。分别标注拒绝、已送达无效果、效果待定。

用固定种子加真实输入前缀或可靠快照恢复到同一帧。每个游戏种子最多四个锚点；每个锚点最多四个当前合法候选和一个匹配 no-op。捕获 12 帧，每 4 帧留样，记录回执、时窗、视口及状态证据；候选和无输入都独立重复两次。第三次复跑补充矛盾证据，持续不一致归 unknown。在 CPU 上先交出最小可审复现。真实轨迹缺必要字段时，给只读观察补丁和字段定义，再用开发局 CPU 复跑核验。禁止回填旧 GPU 结果。

## 3. 顺手审查影响得分的三件事

- PR #17 的三组实机原始分为 Sigil Deck 0→0、Crate Vault 0→0、Survivor Draft 2164→2164。Crate Vault 和 Survivor Draft 的 Coach 请求各从 1 次到 2 次，Sigil Deck 均为 0。三局的已接受模型输入与已验证效果均为 0。逐局追踪请求之后的响应、策略验收、控制器挂载、动作下发、回执与效果，解释 CPU 回放改善为何未转化为同口径实机进展。
- 审 PR #18 恢复、COACH_THINK 开关、只读审计是否在实际入口生效，验证回执与动作应用的时钟一致、迟到回包隔离、重启清理、No-op 背景基线、排序关闭；使用同口径指标复盘 G4 证据，禁止跨臂拼错配置和种子。
- 审数据管道的同源分组、官方回执与可信浏览器事件的语义、短观测窗的漏判、最早 25 秒覆盖和 teacher 泄漏。给出能改变项目下一步的排序前置决策：要补什么证据、怎样测、何时舍弃这条路线。不要实现排序。

提交独立分支或 Draft PR，把交付件集中放到 `collab/reports/r20-6pro-review/outputs/argon/`，给出数据清单和 SHA、按类实际数量、可重复与 unknown 的数量、盲标来源、可复现命令和低分局优先修复的最小可证伪实验。没有授权的外部 GPU、比赛提交和合并都不要执行。普通验证用项目 .venv 的 Python，PYTHONPATH 指向项目 data；不要并行启动多套本机浏览器。
