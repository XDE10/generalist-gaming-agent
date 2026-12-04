# 论文机制与 snapshot50 验证流水线

## 当前可确认的交付状态

[提案] 本目录提供源码级机制表、完整 SIGame prompt 摘录、精确 source-index、50 项 metadata 选择器、官方 SDK CPU 采集器、原 notebook Coach 请求打包器、90 秒 G4 批处理器、snapshot JSON schema 与执行 runbook。C2 实现目录另有真实 notebook controller dry-run。所有实验开关与正式成绩判断由主审计报告管理；本目录没有正式榜分或新增 GPU 游戏成绩。

[CPU 功能验证] 已验证 source SHA/HEAD、Python 编译、schema、封存 worker 拒绝、HTTP deadline。单个自制 HTML（不来自任何游戏库）真实 SDK smoke 在 Windows 采到 18.4 秒，因 64 秒 SDK wall allowance 到期保留不完整状态；不是 25 秒完整通过。默认单局 wall 随后调至 96 秒、子进程硬限 120 秒，总预算仍 900 秒。真实 50 局没有运行；90 秒 GPU 没有运行。

[提案] 当前 50 项预注册状态仍为 `PREREGISTERED_WITH_OPEN_GATES`。未核验 family、conditional runtime admission、缺失机制都保留原状态。不能用“35/35 文件已存在”替代 runtime 合格，也不能把离线 dry-run 的合法命令率称为实际闭环有效挂载率。

## 文件与实际运行顺序

| 状态 | 文件 | 用途 |
|---|---|---|
| [提案] | `paper-mechanisms.md` | SIGame/GameWorld/GameDojo/GameScaling/PlaySuite 机制、数字口径、页码与代码行 |
| [提案] | `source-index.json` | 7 PDF、9 unique Git upstream / 10 checkout 的来源与资产类型；框架源码精确引用 |
| [提案] | `sigame-prompt-extracts.txt` | 实际 RTC System Prompt、code-policy API、developer/refinement 提示原文 |
| [提案] | `select_snapshot50.py` | 仅 metadata，固定29+21，家族与 runtime gate fail-closed |
| [提案] | `plan/` | 原始50行候选、家族待核验模板、未覆盖机制 |
| [提案] | `snapshot_common.py` | 精确 Cell10/13/19 加载，预置 CPU MANAGER 并排除后台推理构造 |
| [提案] | `capture_snapshot50.py` | 官方 Game/20FPS、真实 StartStep、无 Reader/DOM，900秒/4worker |
| [提案] | `pack_requests.py` | 从实际 RGB deque 调用两臂 `_plan_request`，保留 CHANGES/controls/原思考预算 |
| [提案] | `run_batch90.py` | MAXREQ2、90秒截止、配对原始响应、CENSORED，拒H100 |
| [提案] | `snapshot-package.schema.json` | 四层状态、三对齐、NO_EFFECT 与 IE 约束 |
| [提案] | `snapshot-synthesis-runbook.md` | 完整 CLI、manifest、指标分母、停止标准与限制 |
| [CPU 功能验证] | `validation/` | 作者自制 protocol fixture 与失败/不完整 smoke 原记录；不能进入真实GPU样本 |

[提案] Windows 可运行解释器为 `D:/Projects/generalist-gaming-agent/.venv/Scripts/python.exe`。执行顺序为 selector → 完成 family/runtime 准入 → capture → pack → batch 的 validate-only → 已授权 G4 上 batch → C2 dryrun → 600秒成对在线实测。所有命令见 runbook 第7节。新输出目录不得存在；不覆盖历史实验。

## 9 upstream 与 10 checkout 的准确资产类型

| 状态 | 本地资产 | 固定 HEAD | 类型与可用边界 |
|---|---|---|---|
| [提案] | open_gameworld | e5ddb16df85b91a1d17bb0577621cc7c5e65d738 | GameWorld-Games 游戏静态资源；本次仅 metadata，未读游戏源码 |
| [提案] | GameWorld main | 84f624bd1e120d30aeebf2eb42a39410e24d3bd4 | harness 与 agent 框架 |
| [提案] | GameWorld fine-control | 4fd0577593fe800de782330bec6af0b0a1ccf8f8 | 同一 Git upstream 的第二 checkout，协议不同，不能并表 |
| [提案] | SIGame | c3437bdc84208974a05cfd784e7c3ab0be32cb75 | RTC/coding runtime/prompt/API，已读框架 |
| [提案] | AutoPILOT | 27c5d935ca20d9241e66fd7a7a62e2896a5c9598 | 项目站、demo、20行 example controller、游戏列表；不是完整运行框架 |
| [提案] | GameDojo | 034aa9602a7ace355079f051b10ad8941ff1ac54 | action grammar、LLM bridge、environment framework |
| [提案] | GameScaling | 6166c94c9c8803524e8e9636680e69942e9fbfaa | 模型/agent 推理解析框架；不重训或换模型 |
| [提案] | PlaySuite | 3370d24fd00052eeb0120f7784eee312413fbe29 | 仅 README + 两张图，code/data forthcoming；无可复制评测实现 |
| [提案] | js13kGames-resources | c417a05bb06a85aad68f466a2176796d268e048a | 资源索引，不是游戏控制器实现 |
| [提案] | js13kGames-games | b83a9e26601a5b4c03105f7e047465d01d7216b7 | 2800个 production snapshot 目录，本次未遍历源码 |

[提案] PlayScriptBench 是第七篇 PDF 之一，没有本地公开代码仓库；不能把 Oracle perception/api 论文示例说成完整通用识别实现。7 PDF 的内容审计为本目录5篇加 C2 的 `borrowed_eyes/implementation/paper-mechanisms.md` 两篇，统一索引保留各自审计边界。

## 固定29个 replicated_dev

[提案] 以下由 inventory 的 `split=replicated_dev, audit_status=ready, file_present=True` 选取，剔除 pulse。名字只用于离线样本登记，永不传给 Agent。

```text
replicated_autopilot:apollo
replicated_autopilot:dank_tomb
replicated_autopilot:debbies_diner_derby
replicated_autopilot:dusk_child
replicated_autopilot:give_up
replicated_autopilot:golf_sunday
replicated_autopilot:looper
replicated_autopilot:shrubnaut
replicated_autopilot:the_sun_and_moon
replicated_autopilot:ufo_swamp_odyssey
replicated_fredygames:block_coding_games
replicated_fredygames:cellular_automata
replicated_fredygames:cruel_mines
replicated_fredygames:gomoku
replicated_fredygames:grid_garden
replicated_fredygames:hanafuda_koi_koi
replicated_fredygames:hexa_battle
replicated_fredygames:signalworks
replicated_fredygames:tenka_world_conquest
replicated_fredygames:vimmonsters_academy
replicated_fredygames:word_pluck
replicated_neighbors:13th_floor
replicated_neighbors:a_dance_of_fire_and_ice
replicated_neighbors:assemblox
replicated_neighbors:five_floors_to_victory
replicated_neighbors:typing_is_fishing
synthetic_batch2:S36_slingshot_arc
synthetic_batch2:S38_chrono_rhythm
synthetic_batch2:S39_relic_draft
```

## 固定21个 open_gameworld

[提案] 依次为 `01_2048, 02_another-gentlemans-adventure, 03_astray, 05_breakout, 07_chrome-dino, 08_core-ball, 09_cubefield, 11_edge-surf, 14_geodash, 16_hextris, 19_minesweeper, 21_ns-shaft, 23_pacman, 25_rocket-league-2d, 26_run-3, 28_temple-run-2, 29_tetris, 30_vex-3, 31_wolf3d, 32_wordle, 33_worlds-hardest-game`。本阶段不按模型输出替换名单；06/12/18为事先声明候补。35项中14 ready/10 conditional/10 excluded/1 duplicate，所选21包含需 runtime admission 的 conditional，绝不擅自升级。

[提案] 29+21 的机制分布：grid20、platform13、shooter5、racing4、card/shop2、incremental1、other5。七大机制中 tower_defense_base 缺失，统计必须写 `NOT_COVERED/null`；不能把other改名凑满7。

## family_cluster_id 如何建立

[提案] 建立图谱时，节点是 inventory 的 `scope|group|game`，边只来自公开来源URL、仓库 provenance、已存在审计与用户确认的同源关系。相同上游的移植/改名/镜像构成同一连通分量，整个分量共享 family_cluster_id。不同名字、不同SHA都不能独立证明无同源；只有metadata支持才填 verified=true，并写清具体来源证据。模板的 `metadata-<name>` 只是待核验建议，绝不是自动准入。

[提案] 明确合并并整体排除 `replicated_fredygames:pulse_fredygames`、`js13k:pulse`、`repo_extra:pulse` 为 `pulse-shared-source`。所有封存节点也需要来源映射，未知别名未排除就保持 gate 未满足。已记录 SHA 冲突是补充排除条件，不能代替 family 映射。只允许读封存 metadata，不打开封存源码来“查同源”。

[提案] inventory 中 wild_holdout_primary=25行、replicated_holdout=31行，是metadata目录行数；用户冻结评测的16/11款是不同范围，不能混写。selector保守以整个holdout split加forge S24–S30作为封存家族节点，实际capture完全拒绝任何forge_holdout_blindspot项。conditional 的offline_launch_passed须绑定原source SHA和已有/新准入artifact SHA，不能只因为文件存在就赋值。先核验family再做仅CPU离线启动准入；不要通过手改脚本或伪造admission绕过未完成条件。


[CPU 功能验证] 最终离线请求构造 smoke 已完成：使用同一18.4秒不完整自制fixture，C2_OFF/ON各得到4张完全相同的图像，原输出预算1000，实际COACH_THINK保持2000；包括原 _plan_request 添加的CHANGES。没有发送推理请求，未将该包升级为COMPLETE。详见 validation/cpu-partial-pack-summary.json。
