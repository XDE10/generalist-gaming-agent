# [提案] CPU 快照 50 局与 90 秒 Coach 合成审计执行规格

## 交付状态与测量边界

[提案] 已提供可运行的 metadata-only `select_snapshot50.py`、官方 SDK `capture_snapshot50.py`、实际 notebook 请求构造器 `pack_requests.py`、90 秒 `run_batch90.py`，并配套 C2 的 `dryrun.py`。已生成 50 行预注册清单；真实 50 局采集、GPU 请求与 600 秒评测均未启动。自制 HTML 的 SDK 浏览器功能检查在 64 秒 wall allowance 下采到 18.4 秒，正确保留不完整状态；不能称完成 25 秒或 50 局。`snapshot-package.schema.json` 为接口契约。

[CPU 功能验证] 本次已运行的选择器只读 257 行 inventory，不打开或执行游戏源码。输出 `plan/snapshot50-plan.json` 当前状态为 `PREREGISTERED_WITH_OPEN_GATES`，不是 `READY_FOR_CPU_CAPTURE`。Git、文件 SHA 与来源审计详见 `source-index.json`；本次没有新增模型、训练、GPU 类型或 Coach 思考配置。

## 1. 预注册清单、家族隔离与机制覆盖

[提案] 执行以下真实存在的选择器可复现预注册；输出目录必须尚不存在，避免覆盖结果：

```powershell
& 'D:/DevTools/Anaconda3/python.exe' 'D:/Projects/gga-rush-6pro-mechanism-audit/collab/reports/r20-6pro-review/outputs/6pro/rush-0400-mechanisms/snapshot/select_snapshot50.py' --inventory 'D:/Codex/Artifacts/gga-external-references/ARGON_GGA_GAME_INVENTORY-verified.csv' --out 'D:/Projects/gga-rush-6pro-mechanism-audit/collab/reports/r20-6pro-review/outputs/6pro/rush-0400-mechanisms/snapshot/snapshot50-preregistered-v2'
```

[提案] 两项缺口必须如实保留。第一，现 inventory 没有 `family_cluster_id`；脚本输出带 `verified=false` 的家族模板，并要求所有选中项及全部封存项的公开来源元数据完成核验。仅以游戏名字不同，不能证明不存在同源。第二，open_gameworld 的 35 个 `file_present=True` 实际为 14 ready、10 conditional、10 excluded、1 duplicate；不能将文件存在改写为 35 个均可运行。脚本永不选择 excluded/duplicate，并不擅自把 conditional 升级。

[提案] ready replicated_dev 为 30，剔除 `pulse_fredygames` 后为 29。已知 `replicated_fredygames:pulse_fredygames`、`js13k:pulse`、`repo_extra:pulse` 全部合并 `pulse-shared-source`，整体排除。模板核验只读 inventory、仓库 provenance/许可/来源表及已有审计，不读取封存游戏实现。另对记录的 SHA 做封存同 hash 检查；无撞 hash 也不能证明无同源。

[提案] 固定选择的 21 个 open 项如下；这些名字仅用于离线评测准入与分层统计，不进入 agent 提示词、策略路由或动作逻辑：

| [提案] 项目 | [提案] 预注册机制 |
|---|---|
| 01_2048、03_astray、16_hextris、19_minesweeper、23_pacman、29_tetris、32_wordle、33_worlds-hardest-game | grid_puzzle_tactics |
| 02_another-gentlemans-adventure、07_chrome-dino、14_geodash、21_ns-shaft、26_run-3、30_vex-3 | platform_jump_rhythm |
| 05_breakout、31_wolf3d | shooter_evade_arcade |
| 09_cubefield、11_edge-surf、25_rocket-league-2d、28_temple-run-2 | racing_driving |
| 08_core-ball | other_arcade |

[提案] 06_captaincallisto、12_fireboy-and-watergirl、18_minecraft-clone-glm 为预注册候补；不得在看过模型输出后再挑选替换。首批 50 行机制统计：grid 20、platform 13、shooter 5、racing 4、card/shop 2、incremental 1、other 5。七大机制中的 `tower_defense_base` 没有入选项，因此该格结果必须为 `null / NOT_COVERED`。要声称七机制覆盖，必须从已获准非封存开发池补充预注册塔防家族；不得打开封存集补齐，也不得把 other 的 5 款重标成塔防。

[提案] conditional 的既有 metadata 原因包括 DOM-only、输入后画面静止或 tiny canvas；它们不等价于游戏无效。采集器可通过全视口截图作离线可达性复验，禁止为了评分读取 DOM/game state。合格 admission 记录至少为 `offline_launch_passed:true, source_sha256, artifact_sha256, source_dirty:false`，可连同已核验家族表传给选择器的 `--runtime-admissions` 与 `--family-map`。前置检查仅准入，不让模型见到游戏身份。

## 2. CPU 采集器接口与运行约束

[提案] 采用现有官方 20 FPS / cadence=4 的 lockstep adapter；本版为每局新独立子进程与浏览器 context，隔离 localStorage/cookies/service worker。跨局复用浏览器是后续可单独验证的性能提案，本版 `browser_reused:false`。不得采用 GameWorld 的 pause-during-inference 或 privileged `getState/reset`。预加载本地资源并阻断外网；仅允许本地回环服务加载已准入文件。采集进程 `CUDA_VISIBLE_DEVICES=""`，并禁止导入 notebook 启动模型服务器的 cell。

[提案] 预算为总墙钟 900 秒、4 个 CPU worker、每局最多 25 秒游戏时长、每局 SDK 总 wall allowance 96 秒（含加载/运行/关闭，SDK 保留关闭余量）、worker 硬限 120 秒；全批 900 秒到期即停，随后仅清理已拥有的子进程。50×25/4=312.5 秒只是理想运行下界；浏览器启动、I/O、截图编码、CPU 争用可能超出预算。到 900 秒必须停止调度，活动局正常清理并标 `CENSORED_DEADLINE`；不得把未完成项计为破壁失败或成功。报告实测 p50/p95 启动/截图/宿主视觉耗时及墙钟总时长，不能预填“15 分钟完成”。

[提案] StartStep 使用锁定 agent 版本的同一实现。Agent 可观察内容只保留 RGB 与官方协议；从 `obs.info` 移除 id/title/genre/url。采集器外层独立保存匿名 case id 与家族映射，但不注入 Controller、Coach 或 Actor。不得以两帧静止来暂停模拟或分类回合制。程序 `program_left_s>0` 必须完整执行。

[提案] 推荐采样点为第 25 秒附近：保存当前帧及约 3 秒、8 秒前两个历史帧；同时保存当前帧之前连续 20 个观察点（4 秒，约 200ms 间距）的 RGB/状态/实际输入/完整官方回执。这对应现有 `_plan_request` 的三帧来源；不要为凑论文历史长度而改 model context。截图数量不足时显式 `INSUFFICIENT_EVIDENCE`，不复制同一帧伪造历史。所有图片保存原分辨率、crop_box、scene_epoch 和 SHA256。

[提案] 每个观察点记录 `frame, elapsed_s, scene_epoch, crop_box, obs.last_action, last_action_seq, program_left_s, committed_program, source_action, screenshot_sha256`。同一 scene_epoch 下预留独立无输入窗口校准背景；若游戏状态不允许安全 no-op 或程序仍在执行，标未校准。不得把动态 NPC/粒子/倒计时净差分当成输入效果。采集动作引起的执行轨迹以 recorder 原动作绑定，不可随后替换成 dry-run 控制器动作。

[提案] StartStep 指标分开统计：官方输入送达率；窗口画面响应率；满足三对齐且背景校准后的输入可归因状态转移率；有可靠分数/进度证据的推进率。只有菜单消失/交互区域变化的 RGB 证据可称视觉破壁，不直接声称成功进入可得分状态。CPU 探测绝不读取 hidden engine state 验证“真实分数”。

[提案] 精确适配点：从 notebook AST 静态提取 Cell 13 的 `CtlState`、`CtlTracker`、`ctl_view`、`ctl_compile` 与依赖，以及 Cell 19 的 `StartStep`/`Agent` 外壳。当前原始状态构造为 `CtlState(cur,prev,mem,t,n,last,tracker)`，controller 入口为 `Controller.call(cur,prev,el,tracker)`。实际基础 API 是 `s.find/s.moving/s.me/s.pixel/s.nearest/s.dist`；不要假定源码已经存在 `s.blobs/s.player`。完整 notebook import 会执行服务初始化，不能用于本 CPU 阶段。

## 3. 规范化 Coach 请求与 90 秒批测

[提案] 每个 admitted 快照生成两个请求 `C2_OFF`/`C2_ON`：固定同一 model SHA、sampling、think 模式、system history、图片 bytes、crop、seed、输出 token cap。仅接口说明及 C2 提供的宿主状态 API 随开关变化，保持 Commit 1/3 关闭。使用现有 `_plan_request` 构造 PLAN/NEXT/CODE 输入，`CHANGES` 与 controls_brief 来源为相同合法历史。控制身份信息不进入请求。新增字段不能包含游戏引擎/DOM/特化解析结果。

[提案] GPU worker 必须先读取并落盘 `nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader`。若含 H100，立即以 `BLOCKED_GPU_TYPE` 退出。使用已授权 G4 服务器，模型暖机与部署成本单独记账；本次不启动 GPU。MAXREQ 固定 2，客户端并发最多 2；不改 COACH_THINK，也不把 RTC/温度/max_tokens/量化变化绑入同一实验臂。

[提案] 90 秒为从首个推理请求发出开始的**批次期限**，不是承诺完成数。30–50 快照配对意味着 60–100 请求；若服务 p50=6 秒、并发 2，仅服务时间理论下界也达 180–300 秒。首次必须先用固定少量非封存快照测服务时延，再如实报告 90 秒能完成多少对，不能私自提高 MAXREQ 或减少某臂 token budget 达成宣传目标。

[提案] 调度顺序预先固定，按 family 与 mechanism 轮询，并交替 OFF→ON/ON→OFF，避免第二臂系统性撞截止。每个请求附独立 request id、arm、snapshot SHA、prompt SHA、start/end/first-token 时间、HTTP 状态。截止时停止新请求，显式关闭客户端连接，已完成完整结果可用；正在生成标 `CENSORED_DEADLINE`，未调度标 `NOT_STARTED_BUDGET`。客户端关闭不等于服务端 abort；若没有内部 rid 与服务端调度日志，只记 `server_abort_confirmed:false`。

[提案] 不把 90 秒超时自动计为 CODE:none 或编译失败。同时报告全预注册样本数、完成两臂的配对数、单臂完成数、各机制 censored 数、完成配对上的差值及全部样本保守区间。若某臂长度更长产生完成选择偏差，主表保留该偏差，并另运行完整配对的固定预算补测；不能只保留成功样本。

## 4. CPU dry-run 与“有效挂载率”的准确含义

[提案] 解析固定 PLAN/NEXT/CODE 协议，保留原始输出和解析错误。CODE:none 为明确弃权；空响应/截断/HTTP失败单列。只在无 thinking 残留的最终协议字段解析控制器，不从 reasoning 或示例中误提动作。使用目标 notebook 原生 `ctl_compile` 的同一沙盒与 API 白名单；不以 Python exec 任意打开文件、网络、导入模块或启动进程。

[提案] 每个控制器在独立 CPU 子进程 dry-run：20 帧固定状态序列，延用原生 line trace 限额（当前 20,000 行）和单步 watchdog（当前 controller slow 判定 120ms），另设进程总体 2 秒硬限与退出清理。保留第一次 compile/runtime exception 原文与 frame，不能静默卸载后继续计“健康”。合法非 skip 命令经官方 `validate` 检查，统计坐标范围、允许键、duration 与格式。

[提案] 每帧结构化状态预处理的 `<2ms` 是本次待测门，不是凭机制推断已达到。分别计 cold / warm p50,p95,p99，硬门建议 warm p95<2ms，且新增预算不能被截图/resize 隐藏；图像预处理一次，禁止每个控制器重复扫描全画布。需要保留原始 CPU 型号、分辨率、并行度。

[提案] 三个主要比例定义：弃权率=明确 CODE:none/完整可解析 Coach 回复；编译异常率=compile_exception/所有非 none CODE；运行异常率=runtime_exception/compile成功控制器。另报告 `static_api_compatible_rate`=至少一次合法非 skip 且无异常/非 none CODE；20 帧全 skip 要单列，不自动认定逻辑错误。

[提案] 固定 s_seq 是 recorder 动作的后果，不是新生成 controller 动作的后果。因此 dry-run 能证明语法/运行/API 兼容，不能证明因果有效控制或真实闭环挂载，更不能证明分数收益。在录制动作不匹配时，C2 因果审计必须返回 INSUFFICIENT_EVIDENCE，禁止给新 controller 伪造 NO_EFFECT/动作成功标签。仅在 s_seq 与被测动作完全匹配的稀疏子集才可报告可归因结果，并另给分母。

[提案] 真正 `effective_controller_mount_rate` 必须由后续浏览器在线短测确认：非 skip 命令送达，controller 连续运行，无异常，执行完整后可见进度证据；若只确认送达而无因果校准，名称为“在线运行/送达率”。90 秒阶段的目标是筛掉弃权与接口失配，不作为 Kaggle 放行或 score 回归测试。

## 5. 最小结果表与中止标准

[提案] 每种机制及 TOTAL 均输出以下字段，空覆盖写 null：
`preregistered_n, completed_pairs, off_none, on_none, off_compile_error, on_compile_error, off_runtime_error, on_runtime_error, off_api_compatible, on_api_compatible, censored_off, censored_on, not_started, host_visual_p95_ms`。每个比例同时给 numerator/denominator；样本1–2的卡牌/经济格不汇报稳定机制收益。

[提案] 硬停：封存家族或未知来源准入；代码引用 game id/title/url；发现网络依赖；H100；MAXREQ≠2；模型/sampling/COACH_THINK 不匹配；启动模型的 notebook副作用；状态样本缺 epoch/crop/receipt 但被标 NO_EFFECT；任一中途截断活跃定时程序；deadline 后继续发新请求。上述硬停仅约束实验完整性，不预判策略好坏。

[提案] 推进条件：先获得全部 case 的 provenance 与 runtime admission，再完成至少 30 个成对 Coach 回复且覆盖预注册所有实际存在的机制，弃权/异常可审计、Host视觉 p95达标、无新协议非法动作，再进入同种子 600 秒配对。即使 dry-run 弃权率大幅下降，也必须等待正式 G4 进度/得分指标才能合并默认开启。无需申请额外许可执行已获准、可逆的本地准入审计；若现有访问不能证明家族隔离，就保留缺口，而不是臆造通行记录。


## 6. 已交付的 GPU 批次执行器与 manifest

[提案] `run_batch90.py` 已实现上述 90 秒调度器，输入是准备好的 C2_OFF/C2_ON 两份 canonical request JSON；不启动模型、不生成或更改游戏。它核对相同 snapshot、model、sampling、历史消息、图片 data URL、token cap、COACH_THINK，验证 G4 manifest，读取实机 nvidia-smi 并拒绝 H100，仅请求回环 SGLang，每次最多 2 个在途请求。完整请求与原始 response 被 hash/记录；弃权/编译/运行率仍须 CPU dry-run 解析。服务端 MAXREQ 由锁定 launcher 与 manifest 证明，脚本字段明确称 `server_maxreq_asserted`，不能把客户端并发限制冒充服务端已核验。

[CPU 功能验证] 执行器通过语法编译、prepared-pair 验证、COACH_THINK 混改拒绝；350ms 模拟 HTTP 响应在150ms期限于约150.4ms返回 CENSORED_DEADLINE，未使用 GPU。这不证明真实 SGLang 内部请求已 abort。schema 通过 Draft 2020-12 结构校验。未进行真实 90 秒合成运行。

[提案] manifest 最小结构（所有 SHA 必须由真实文件计算；示意占位不能直接运行）：

```json
{
  "status": "READY_FOR_GPU_SYNTHESIS",
  "gpu_environment": "G4",
  "server_maxreq": 2,
  "model_sha256": "<unchanged model SHA256>",
  "baseline_model_sha256": "<same SHA256>",
  "coach_think": 2000,
  "baseline_coach_think": 2000,
  "plan_max_tokens": 1000,
  "cases": [{
    "case_id": "anonymous-001",
    "family_cluster_id": "<verified nonsealed family>",
    "family_verified": true,
    "sealed_family": false,
    "mechanism": "grid_puzzle_tactics",
    "snapshot_file": "cases/anonymous-001/package.json",
    "snapshot_sha256": "<actual package SHA256>",
    "C2_OFF": {"request_file": "requests/anonymous-001-off.json", "request_sha256": "<actual SHA256>"},
    "C2_ON": {"request_file": "requests/anonymous-001-on.json", "request_sha256": "<actual SHA256>"}
  }]
}
```

[提案] 每份 request 为当前 notebook `FlashNextBackend._converse` 使用的 OpenAI-compatible JSON：`model/messages/temperature=.6/top_p=.95/top_k=20/max_tokens=COACH_THINK+PLAN_MAX_TOKENS/skip_special_tokens=true/chat_template_kwargs={enable_thinking:true,preserve_thinking:true}`；user 最后一个 content block 必须为 text，图像为相同 data:image URL。脚本保留原版的空输出/length/缺SCREEN重答规则：fallback 降为原定 PLAN_MAX_TOKENS/greedy/thinking-off、追加同一截断 thought 与格式补答文本。这个既有 fallback 不是把两实验臂的 COACH_THINK 改为 0。历史接口 400/422 重试不在本最小执行器范围；若服务器拒绝历史 reasoning_content，会记 REQUEST_ERROR，需先用原版序列化规则预构 canonical body。

```bash
python run_batch90.py --manifest packages/batch-manifest.json --out outputs/synthesis90 --validate-only
python run_batch90.py --manifest packages/batch-manifest.json --endpoint http://127.0.0.1:8001/v1/chat/completions --out outputs/synthesis90
```

[提案] 精确 controller CPU AST 适配可复用本次 C2 提交的 `test_notebook.py:load(baseline,enabled)`：返回 notebook 与 namespace，只移除 `BACKGROUND_COACH` 实例化，保留真正的 CtlState/Controller/ctl_compile。将 `tracker._be_host=EvidenceLedger()`，给实际 s_seq 图像及 recorder 回执；不对新 controller 动作调用 ledger.begin 后再喂旧轨迹。默认不会获得 NO_EFFECT，记录为 INSUFFICIENT_EVIDENCE。旧 `ctl_view+tracker` 实测可能已达约200ms/帧，故应在共享预处理阶段完成这项开销；2秒 watchdog 只约束 controller 代码累计运行，不能把离线视觉预处理计入后将所有正常样本错判 timeout。全子进程另设30秒硬限，超时独立记 CPU_PREPROCESS_TIMEOUT。本次随后已补齐 `capture_snapshot50.py`、`snapshot_common.py`、`pack_requests.py`，使用真正官方 Game/StartStep，禁止读取评分 Reader/DOM/game state。真实 50 局仍因家族/conditional 准入未完成而禁止启动；本子任务没有对这些缺口填入伪造的 verified=true。

## 7. 完整流水线命令与功能验证边界

[提案] 使用已存在、含 Playwright 的 Python 环境；Windows 已确认 `D:/Projects/generalist-gaming-agent/.venv/Scripts/python.exe`。Anaconda 环境只用于纯 Python/PDF 审计，该环境无 Playwright，首次尝试的 ModuleNotFoundError 已记录。CPU collector 自动选择系统 Chrome/Edge，显式使用 SwiftShader 软件渲染，`CUDA_VISIBLE_DEVICES=""`。每局只将已准入 entry 的父目录设为本局静态资产目录，官方 registry 临时只含匿名 snapshot 项，`READERS={}`，不调用 forge/holdout catalog。

[提案] 配置 `model-config.json` 必须包含 `served_model, model_sha256, baseline_model_sha256, coach_think, baseline_coach_think, plan_max_tokens`；前两组须相等并与原 notebook 的 COACH_THINK/PLAN_MAX_TOKENS 一致。下列路径参数均为真实运行环境路径，输出目录必须不存在：

```powershell
$py='D:/Projects/generalist-gaming-agent/.venv/Scripts/python.exe'
$code='D:/Projects/gga-rush-6pro-mechanism-audit/collab/reports/r20-6pro-review/outputs/6pro/rush-0400-mechanisms/snapshot'
& $py "$code/capture_snapshot50.py" --plan '<READY-plan.json>' --pool 'D:/Projects/generalist-gaming-agent/local_game_pool' --baseline 'D:/Projects/gga-rush-6pro-mechanism-audit/collab/reports/r20-rush-0400/entry.ipynb' --sdk 'D:/Codex/Artifacts/gga-r19-gates/rush-0400/deadline/cpu-shape-130/official' --starter 'D:/Codex/Artifacts/gga-r19-gates/rush-0400/deadline/cpu-shape-130/upstream/o1' --impl 'D:/Projects/gga-rush-6pro-mechanism-audit/collab/reports/r20-6pro-review/outputs/6pro/rush-0400-mechanisms/commit2' --model-config '<model-config.json>' --out '<new-capture-dir>'
& $py "$code/pack_requests.py" --capture-summary '<new-capture-dir>/capture-summary.json' --out '<new-package-dir>'
& $py "$code/run_batch90.py" --manifest '<new-package-dir>/batch-manifest.json' --out '<new-gpu-output-dir>' --validate-only
```

[提案] 只有真实 G4 已按原模型/MAXREQ=2 启动且全部准入满足，才执行上一节不带 `--validate-only` 的批次命令。随后用 C2 实现目录的 `dryrun.py --manifest ... --results .../results.jsonl --baseline ... --sdk ... --out .../dryrun.json`。脚本只把完整 capture 包纳入合成，同时保留所有未完成 CPU case 的 `cpu_incomplete` 列表与原分母；不得挑掉差的 controller 或看输出后换家族。

[CPU 功能验证] 最新脚本已做 Python 编译、schema 校验、worker 封存准入拒绝、HTTP deadline 样例；唯一浏览器 smoke 是自制的 HTML protocol fixture，不属于任何游戏语料。它在 Windows 官方 SDK 下真实采到 18.4 秒、保存 observation/官方 last_action/raw RGB，并因未到25秒保留 INSUFFICIENT_EVIDENCE；后续代码将 SDK wall cap 更精确分类为 CENSORED_DEADLINE，单局 wall 从64调到96但未伪称补跑成功。fixture 的 model_config 标 `fixture_only:true`；即使构造请求也不能安排 GPU。真实 50 局数据、90 秒 GPU 合成数、controller 改善幅度均仍为空。



[CPU 功能验证] 最终离线请求构造 smoke 已完成：使用同一18.4秒不完整自制fixture，C2_OFF/ON各得到4张完全相同的图像，原输出预算1000，实际COACH_THINK保持2000；包括原 _plan_request 添加的CHANGES。没有发送推理请求，未将该包升级为COMPLETE。详见 validation/cpu-partial-pack-summary.json。
