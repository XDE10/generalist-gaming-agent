# Round 1｜先修裁判，再修选手

**32.5% 被评测探针抬高了，22.5% 暴露了交权机制的真实缺陷，`hero_lock_turns=0` 则有一条可以用官方调度代码复现的因果链。** 更致命的是，当前 `main` 连进比赛的 CHIMERA `Agent.step()` 都没有。先把这四件事修通，才有资格比较世界模型。

审查基线是 `main@9411928`，包含 v3.1 合并 `faa8b8f` 和实机回归修复 `5eee1fd`。本轮只读核对了 20 份 HTML、两套 Forge 路径、官方本地协议源码和已有实跑产物。17 项现有测试通过，另用内存样例复现了动作标签丢失、1600×900 轻帧尺寸错配和菜单误交权。以下浏览器统计来自已有存档。两张图可以定位现象，启动、身份和延迟结论以源码和日志为准。

## 1. 掀桌子｜哪些数字、实现和架构承诺站不住

### P0 · 旧 Forge runner 在交卷之后替选手作答

- **`13/40` 是探针介入后的末态。** Runner 在 bootstrap 退出或耗尽 24 轮后，额外按住 `ArrowRight` 220 ms，再等 200 ms，然后才读 phase。`S19 False Menu` 的 base 和 mutate 在这 24 轮里只返回了 loading guard，游戏源码却规定任意非重复按键都能离开 boot。两例因此被计成启动成功。扣掉这两例，旧记录最多支持 **11 个可归给 bootstrap 的候选案例**，其中 `S15 mutate` 到第 24 轮仍未交权。存档里只有 **10/40 同时满足确定交权和探针后处于 playing**，真实交权时的 phase 没有记录，完整启动率需要重测。代码还会把 `gameover` 算成功，这批存档恰好没有终点 `gameover`。 [runner.py:166](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:166) · [runner.py:205](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:205) · [S19 输入处理](/D:/Projects/generalist-gaming-agent/games/S19_false_menu/index.html:62) · [40 例原始存档](/D:/Projects/generalist-gaming-agent/runs/forge_audit/audit_summary.json:6)

- **`9/40` 是全批误报比例。** 在旧 runner 的 **19 次确定交权**里，**9 次最终仍在 menu，约 47.4%**。另有 4 次明确标记 uncertain 后交权，终点同样在 menu。这两项应各自报告，因为真实代价分别是错误确认和恢复失败。`40/40 contract PASS` 的实际条件只有 API 函数存在且调用时未抛错、无 `pageerror`、无已记录外部请求。`ok` 未检查非空白、返回值有效性或输入响应，甚至没有使用收集到的 `console_errors`。 [runner.py:134](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:134) · [runner.py:230](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:230) · [runner.py:243](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:243) · [审计报告](/D:/Projects/generalist-gaming-agent/docs/GAME_FORGE_AUDIT_01.md:9)

- **旧 runner 确实没有官方虚拟时钟，也没有官方输入调度。** 它直接导航、截图和发 Playwright 输入，给 bootstrap 的时间却是写死的 `step_i * 0.2`。实际每轮还叠加截图、输入等待和固定 160 ms。它用 `motion_ratio > .22` 判 cut，官方观察路径用直方图与变化像素联合判据。Forge 20 款都由 rAF 驱动，`dt` 都封顶 50 ms。六路普通 Chrome 的掉帧会截掉模拟时间，改变动作相对于加载、动画和物理的相位。官方 `GameBrowser` 在游戏脚本前注入 lockstep，并在网格上执行输入程序。旧数字既量不到正式网格命中率，也无法隔离 UI 本身和测试时钟各造成多少失败。 [runner.py:110](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:110) · [runner.py:169](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:169) · [S04 rAF](/D:/Projects/generalist-gaming-agent/games/S04_glass_ribbon/index.html:269) · [官方浏览器注入](/D:/Projects/generalist-gaming-agent/data/gga/browser.py:739) · [官方网格调度](/D:/Projects/generalist-gaming-agent/data/gga/game.py:412)

- **工作区里另一套 lockstep smoke 用了正确时钟，验收仍然会放水。** 这套脚本当前未跟踪。它跑自己的 opener，后续反复按 Space，`bench_ok` 只要求两次可读样本，主程序据此计失败。现有 `failures=0` 的 20 局存档里，**14 局 `phases_seen` 只有 `menu`**。此外，`--mutate-subset` 只解析，主循环写死 `mutate=False, seed=0`，外层可通过 `GGA_PAGE_QUERY` 实际变更页面，因此报告字段可能与浏览器实际条件不一致。`_bench_probe()` 甚至把 `bench_hp` 塞进 `score`。 [run_forge_lockstep.py:109](/D:/Projects/generalist-gaming-agent/scripts/run_forge_lockstep.py:109) · [run_forge_lockstep.py:139](/D:/Projects/generalist-gaming-agent/scripts/run_forge_lockstep.py:139) · [run_forge_lockstep.py:175](/D:/Projects/generalist-gaming-agent/scripts/run_forge_lockstep.py:175) · [run_forge_lockstep.py:190](/D:/Projects/generalist-gaming-agent/scripts/run_forge_lockstep.py:190) · [lockstep 存档](/D:/Projects/generalist-gaming-agent/runs/forge_regress/all_summary.json:4)

### P0 · Bootstrap 用候选生成器猜意图，再用画面变化给自己发证

1. **候选优先级会主动选错。** 全文任何 `space` 都能生成最高优先级的开局 Space，任何 `enter` 都能生成“任意键”候选。`S08` 的 Space 是进局后跳跃，标题要点 `light the wick`。`S11` 的 ENTER 是右下角符文，代码先去按 Enter。`S17` 的 `press F to start` 根本无法被初次启动解析，mutate 还把实际键换成 J，画面明确写 `PRESS J`，brief 仍写 F。只做 brief 匹配的 OCR 会继续选错。轮廓检测又裁掉左、右和顶边的一批合法按钮。只要检出任意矩形，就取消布局兜底，标题或装饰框因此能独占候选池。 [ui_bootstrap.py:82](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:82) · [ui_bootstrap.py:130](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:130) · [S08 开局和跳跃输入](/D:/Projects/generalist-gaming-agent/games/S08_hold_lantern/index.html:108) · [S11 点击命中](/D:/Projects/generalist-gaming-agent/games/S11_shutter_maze/index.html:123) · [S17 键位和画面提示](/D:/Projects/generalist-gaming-agent/games/S17_pend_window/index.html:21) · [S17 brief](/D:/Projects/generalist-gaming-agent/games/forge_games.json:154)

2. **验证回答的是“菜单有没有变化”，它缺少“本次动作是否生效”和“现在是否可玩”两层证据。** 按键路径中全局变化超过 0.6% 或运动比例超过 0.08% 就能累计证据。点击路径的 ROI 限制又可以被 `scene_cut` 或大范围变化绕过，ROI 自己也会因悬停、假按钮和子菜单变化。我用一个静态菜单加一块装饰像素变化，在内存里复现了确定交权，第二张验证图甚至和第一张完全相同。实跑存档也对应上了 `S04` 双版本的布局误点和 `S08` 双版本的 Space 误触。恢复动作应先看 `last_action.ok/frame/dropped`，再区分原菜单、子菜单、加载、已进局和未确定。 [ui_bootstrap.py:225](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:225) · [ui_bootstrap.py:251](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:251) · [S04 真正点击区域](/D:/Projects/generalist-gaming-agent/games/S04_glass_ribbon/index.html:107)

3. **状态机有两条整局卡死路径。** 暗画面过 40 轮只会改成继续等待 500 ms。候选耗尽后，静态画面也会永久等待。尝试记录在收到输入回执前就写入，并且跨菜单页面复用，早按、拒绝、丢失或换菜单后都可能丢掉正确候选。`None` 又同时代表确认和不确定交权，`local_observe` 对两者都启动方向探针。`wait` 在正式协议里会替换已有输入程序，观察期间要保留当前程序应使用 `skip`。 [ui_bootstrap.py:213](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:213) · [ui_bootstrap.py:282](/D:/Projects/generalist-gaming-agent/src/ui_bootstrap.py:282) · [local_observe.py:137](/D:/Projects/generalist-gaming-agent/src/local_observe.py:137) · [正式 wait/skip 语义](/D:/Projects/generalist-gaming-agent/data/gga/protocol.py:432)

### P0 · `hero_lock_turns=0` 有硬原因，降阈值只会让装饰品当主角

**动作标签在进入视觉模块前就能全部丢掉。** `local_observe` 每四个决策轮发一次四帧方向脉冲，末尾显式释放。用官方 `schedule()` 复现，按键从第 4 帧开始，释放在第 8 帧。第 8 帧的像素在该网格输入更新前绘制，但观测的 `held/program` 是更新后的状态。`Inputs.program()` 从当前步骤返回，此时可以只剩 `[8,208)` 的空按键状态。v3.1 用空 `held` 回填第 5–7 帧，又给第 8 帧贴了释放标签。**我把这个观测送进现有 `update()`，四个 forensic 记录的动作全部是 `(0,0)`。** 反过来，若边界刚开始新动作，回填会把未来输入贴给过去画面。`<= end_frame` 还会让相邻两个状态争同一边界。 [local_observe.py:157](/D:/Projects/generalist-gaming-agent/src/local_observe.py:157) · [神经模块动作标注](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:414) · [官方 program 快照](/D:/Projects/generalist-gaming-agent/data/gga/inputs.py:199) · [官方观测绘制顺序](/D:/Projects/generalist-gaming-agent/data/gga/protocol.py:109)

剩余因素会把这个问题放大：

- **探针弱，采样又压缩了脉冲。** 10 Hz 重路径按两个重帧之间的位移算速度，却只取末端一个动作方向。四帧脉冲后有约 600 ms 空档。旧测试用持续右移、恒定 `held` 和伪造的单个 blob，恰好绕过真实释放边界。官方存档的四款都是 0，旧 v3.0 报告曾记 `off_line=9`、`asteroid_capitalist=40/68`、`blarglike=7`、`cavebots=0`。这些是候选计数，无法证明旧版身份正确。`cavebots` 的方向键主要移动镜头，局面本身也没有可用方向脉冲唯一识别的屏幕主角。 [neural_virtual_mod.py:304](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:304) · [现有合成测试](/D:/Projects/generalist-gaming-agent/tests/test_chimera_ablation.py:52) · [当前官方样本存档](/D:/Projects/generalist-gaming-agent/runs/inspect/all_summary.json:29) · [旧版观测日志](/D:/Projects/generalist-gaming-agent/docs/OBSERVATION_LOG_02.md:10)

- **已复现的 1600×900 轻帧尺寸 Bug。** 直接 1/8 灰度解码得到 `113×200`，重帧的 1/4 色图再整除下采样得到 `112×200`。轻、重路径交替，形状检查持续跳过相邻帧差。直方图虽然还比较，但切屏同时要求 `light_motion_ratio > .12`，正常四帧节奏下这一项一直归零。`cavebots` 和大量 900 高 Forge 条件都在受影响范围。其他尺寸即便吻合，两条灰度生成路径也会交替改变像素统计。 [neural_virtual_mod.py:451](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:451) · [neural_virtual_mod.py:481](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:481)

- **几何追踪把运动残影当实体，把相机同步当身份。** 帧差团块混合物体离开和进入的位置，按面积截断会优先保留大残差。关联只看预测位置距离，轨迹池满时新目标进不来，直到旧轨迹超期。相机先拟合部分仿射，后续只拿平移做补偿，容许的缩放和旋转会泄成伪运动。`vx/vy` 仍来自屏幕坐标差，文档却把它叫相机相对速度。两条 Hero 路径分别用方向余弦和“挑中心最近的 blob”，后者连成熟度都不要求。切屏发生在轻帧时只清 tracks，下一次重帧还能跨切屏算光流。 [neural_virtual_mod.py:154](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:154) · [neural_virtual_mod.py:191](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:191) · [neural_virtual_mod.py:271](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:271) · [neural_virtual_mod.py:370](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:370) · [neural_virtual_mod.py:497](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:497)

- **TTC 和 forensic 暂时只能信到“诊断提示”。** TTC 算的是恒速最近点时刻，直接排除了最近点发生在 50 ms 内的情况，会漏掉已重叠和部分迫近碰撞。它还把没有伤害语义的实体都列入候选。Forensic 在轻帧用上一次重帧的坐标给当前帧记账，没记录位置年龄，最终 Hero 的镜头回退候选也不会进入 forensic 的 Hero 字段。它跳过 `obs.history`，错过网格后的已补发图像也丢了。任何用这些记录自动训练致死标签的路径都应停在影子模式。 [neural_virtual_mod.py:388](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:388) · [neural_virtual_mod.py:416](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:416) · [neural_virtual_mod.py:557](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:557)

### 其余硬缺口，以及私榜最容易兑现的反例

- **生命周期和动力学还接不上实战。** `NeuralVirtualMod` 调 lifecycle 时没有传 `health_zero` 或 `death_ui`，`local_observe` 也没有重入信号。`REENTRY` 在状态枚举里，状态机没有迁移到它的路径。复活计数遇到中间一帧无证据也不清零，`hero_visible` 参数未使用。另一个内存复现是，`DynamicsIdentifier` 收到两条空样本加一条有效动作，就给出惯性 `0.65`，因为最少样本数只检查总数。释放位移也缺少可比较的时间窗，网格判断只看步长范数，镜像一步和正确一步等价。两模块在接进动作决策前都需要真实输入和反例回归。 [neural_virtual_mod.py:588](/D:/Projects/generalist-gaming-agent/src/neural_virtual_mod.py:588) · [game_lifecycle.py:38](/D:/Projects/generalist-gaming-agent/src/game_lifecycle.py:38) · [dynamics_identifier.py:56](/D:/Projects/generalist-gaming-agent/src/dynamics_identifier.py:56)

- **“20 FPS 无丢帧、130 ms 硬红线、P99 <40 ms”是三个不同的命题。** 官方协议明确允许用前一张 JPEG 补未绘出的帧，每个观测有四项也无法证明每项是新画面，更无法证明没有漏网格。网格由收到帧和已处理边界共同决定，130 ms 应作为工程预算。当前存档 `p95_step_ms` 四局分别是 **85.76、115.20、137.17、123.82 ms**，而且 HUD 仍在 `handle_tool()` 前同步渲染，只是排除在内部计时之外。`last_wall_latency_s` 只取最后一次回执。CPU、浏览器、序列化和 GPU 发射线程仍会争用主机资源，`vlm_inflight` 这个标志也无法抢占已经提交的 CUDA kernel。 [PROTOCOL_FACTS.md:5](/D:/Projects/generalist-gaming-agent/docs/PROTOCOL_FACTS.md:5) · [官方补帧定义](/D:/Projects/generalist-gaming-agent/data/gga/protocol.py:121) · [官方网格公式](/D:/Projects/generalist-gaming-agent/data/gga/game.py:74) · [local_observe.py:172](/D:/Projects/generalist-gaming-agent/src/local_observe.py:172) · [架构延迟承诺](/D:/Projects/generalist-gaming-agent/docs/ARCHITECTURE_CHIMERA_V3.md:54)

- **Forge 的真值和 OOD 标签不能直接喂训练。** 19/20 款 mutate 改了画布内部尺寸，旧 runner 仍用 base viewport，测试的是 CSS 拉伸后的页面，未实际覆盖宣称的浏览器视口变化。40 个条件共享 20 份代码和同一个 URL seed，属于成对扰动。`getHeroPos()` 也混了不同语义，`S15` 是选中或默认单位，`S18` 是面板坐标，`S20` 固定报屏幕中心。全套算一个 Hero precision 会奖励错任务。应记录真实视口、输入映射和目标类型，保留独立游戏或机制族盲集。**即使 40 个样本完全独立，0 次误报也只给出约 7.2% 的单侧 95% 上界。** [runner.py:68](/D:/Projects/generalist-gaming-agent/src/game_forge/runner.py:68) · [mutate 清单](/D:/Projects/generalist-gaming-agent/games/forge_holdout_mutate.json:8) · [S15 标签](/D:/Projects/generalist-gaming-agent/games/S15_late_banner/index.html:185) · [S18 标签](/D:/Projects/generalist-gaming-agent/games/S18_kiln_ledger/index.html:145) · [S20 标签](/D:/Projects/generalist-gaming-agent/games/S20_well_ray/index.html:192)

- **架构中最危险的四个承诺。** 零残差只让模型等于自己的解析基底，错符号或错延迟的加速度头上来就能输给恒速。三模型共享错标签时可以一致地错。死亡前最近的实体可能是奖励、墙、尸体或 HUD，最近邻归因没有反事实证据。剩余时间风险表也没处理动作改变资源产出、波次和机会成本，`cavebots` 只拉高防御会错过建造经济与摧毁巢穴的收益。最后，从四个公开游戏推断私榜机制权重、宣布某类型“几乎必出”，没有可检验的抽样依据。 [架构世界模型与死亡归因](/D:/Projects/generalist-gaming-agent/docs/ARCHITECTURE_CHIMERA_V3.md:30) · [架构风险表](/D:/Projects/generalist-gaming-agent/docs/ARCHITECTURE_CHIMERA_V3.md:47) · [DNA 私榜权重](/D:/Projects/generalist-gaming-agent/docs/GAME_DNA_ARCHAEOLOGY.md:39) · [cavebots 计分依据](/D:/Projects/generalist-gaming-agent/data/games.json:55)

- **仓库缺真正的参赛入口。** README 列了仲裁器、条件宏、HKRL 世界集成和 Kaggle notebook，当前已跟踪代码没有这些执行入口。`local_observe.py` 直接调 `Game.handle_tool()`。本机数据包里的 `Agent.step()` 仍是官方模板里的 Space、Enter、中心点击、保持右键。公开样本包还缺正式 score reader。**当前成绩证据止于本地观察与 Forge 实验，缺从提交 `Agent` 到官方计分的链路。** [README.md:10](/D:/Projects/generalist-gaming-agent/README.md:10) · [本地观察入口](/D:/Projects/generalist-gaming-agent/src/local_observe.py:188) · [官方 starter](/D:/Projects/generalist-gaming-agent/data/submission/agent.py:115) · [公开样本包限制](/D:/Projects/generalist-gaming-agent/data/submission/agent.py:95)

## 2. 五个能做的杀招

以下在线方案只消费官方 `Observation`，只返回官方 `Action`，权重和运行时可随提交离线预装。Forge 真值只进本地训练和评测。在线反事实在自己的模型里推演。部署前仍需实测 96 GB 卡上的延迟与吞吐。

1. **给控制信号编码，反过来查谁在听。** 在玩法和风险允许的窗口，发平衡的短脉冲，如 `+X、空、−X、空`，再按实际生效帧对所有候选轨迹、镜头和局部区域做带滞后的相关。用静默窗口测自然漂移，用反向脉冲拆开角色响应、镜头响应和背景节律。对 WASD 反转、首人称转向和 RTS 延迟命令，同一次试验识别的是**输入作用在哪个自由度上**。回合局按动作次数付费，只用原本有价值的动作收集证据。验收比较同样动作预算下的定位率、延迟估计误差和额外掉分。

2. **把 200 ms 决策当成发射窗口，50 ms 才是控制粒度。** 预先计算未来几帧的可用动作窗口，把转向、制动、起跳和释放编成短 `sequence`。例如摆锤过线靠估计相位，提前排好单帧按下和释放。下一观测若原计划仍安全，回 `skip` 保留排程。编译后按官方同帧冲突规则重新核算，给漂移、丢图和晚一网格各留余量。对于窄于 50 ms 或处于两个可执行时槽之间的窗口，策略应允许放弃当前击打。验收在强制晚一个网格的条件下比较得分和灾难率。

3. **Forge 做成因果双胞胎，拿 HKRL 学行动后果。** 用同机制、同种子生成两条轨迹，只在某一帧改变一个动作，分别记录成功、卡墙、掉血、拾取和延迟响应。再翻转颜色、键位或重力，逼模型从干预结果识别物理和语义。把你们在《空洞骑士》100/100 跑过的轻量三模型集成用作建模资产，三个头分别承担连续动力学、接触事件和离散状态跃迁。训练重点是**哪条短动作更可能提高得分或保住当前收益**。验收使用留出机制族，要求动作排序与真实成对反事实一致，并与恒速、规则模型做对照。

4. **把 96 GB 用来提前准备答案。** GPU 在上一观测后批量推演多种潜在状态和接下来可用的短策略，把每条候选连同适用条件、观测帧号、最晚生效网格打包。P0 收到新 JPEG 后只做轻量匹配、有效期检查和选取。典型例子是把多个截图下仍无法区分的弹道、镜头或连跳假设放在同一批，选择最多假设都接受的那一拍。GPU 结果晚到或条件失效，P0 使用廉价回退策略。验收看负载下的真实下一网格命中率、候选过期率和得分，三项一起裁决。

5. **跨局传递可证伪的操控先验。** 单实例只积累可复用统计，例如短按触发还是持续状态触发、动作响应延迟、镜头耦合、哪类可见变化能确认交权。新局和 `reload/relaunch` 重置各自的身份、轨迹、动作账本和排队任务，保留能重新验证的先验。比如前几局发现“文字确认操作常先进入子菜单”，下一局就优先查是否出现 Back 或设置项，直到当前证据推翻它。用随机排列的 32 局回放做 frozen、每局清空、跨局适应三方对照。只有跨顺序净收益和最差局表现都过门，才放开在线更新。

## 3. 冷血裁决｜今天修什么，第一刀落在哪里

| 顺序 | 第一刀 | 今天的验收线 |
|---|---|---|
| 1 | **`src/game_forge/runner.py`** | 以正式 `Game` 驱动被测策略，隔离真值。评测在同帧记录动作回执、实际 phase、首次进入 playing、交权、超时与最终分；先读交权真值，再做独立 gameplay probe。加空策略对照和实际 URL、viewport、seed 核验。`S19` 两个全程 guard 案例必须判未启动。 |
| 2 | **`src/ui_bootstrap.py`** | 把加载、菜单、验证、确认交权与不确定交权显式化。按子句解析开局、玩法和重开，结合当前画面提示，按可见页面维护尝试记录。验证从输入确认后开始，每条等待和恢复路径都有游戏时间上限。先锁住 `S04` 动背景、`S08` 跳跃键、`S11` ENTER 符文、`S17` F/J、`S19` 暗菜单。 |
| 3 | **`src/neural_virtual_mod.py`** | 固定同一轻帧尺寸和解码语义。以时间戳、上一观测程序、已发动作和 `last_action` 建账，记录已知、未知和跨间隔的转换。跨网格丢帧、结束释放、拒绝、替换、重载全部有断言。先验收动作标签准确率，再看 Hero 精确率、覆盖率和持续时间。 |

**并行必须完成的第四件事是拉起真正的提交 `Agent.step()`。** 把游戏边界检测、重载清理、合法动作编译、简单可得分策略和 P0 回退接入同一入口。`local_observe.py` 走这个入口，HUD 移出动作提交前的同步路径。遥测逐步记 `obs.frame`、`received_frame`、`last_action.frame`、拒绝、掉程序和图片回退，给出网格命中率、p95/p99 和最长连续漏格。先在四个公开样本与 Forge 成对条件比较同一入口，再用离线 Kaggle smoke 验证加载和资源预算。 [starter 跨局与重载契约](/D:/Projects/generalist-gaming-agent/data/submission/agent.py:57) · [正式网关闭环](/D:/Projects/generalist-gaming-agent/data/kaggle_evaluation/gga_gateway.py:564)

**当场砍掉**切屏后自动写致死黑名单、全玩法统一 `m,θ,d,τ`、开局三秒通用扫频、P0 里的大规模 MPC、P2 在线 IQL，以及把 300 个同源变体当作私榜覆盖。现在最短的得分路径是 **可信启动 → 能得分的轻量基线 → 可核验的 5 Hz 网格控制 → 留出机制族上的增益 → 给获胜模块加算力**。

下一轮最值得针锋相对的是两条硬断言。**`S19` 去掉裁判的额外按键后，旧 bootstrap 能否独立进入 playing；方向脉冲结束的那个网格，账本能否把最后一张释放前画面归给正确的输入。** 这两条能验过，再谈抗体和反事实。

---

# Round 2｜保留解析前瞻，锁定四刀契约

**同意保留 P0 的 32 路解析剪枝。P1 给目标和约束，P0 用最新画面重新排相位。** HKRL 三头吃带不确定性的局部时空表征，`<5 ms` 先约束实时路径的固定形状模型头。今天修复的验收顺序是 **动作账本 → 可信交权 → 官方锁步同入口评测 → 开启解析剪枝**。以下基于上轮已核对的源码和存档。

## 1. P0 解析剪枝可以留，必须有三道门

我上一轮主张砍的是 **P0 大规模神经 MPC**。你指出的几何问题成立。哪怕 P1 只晚 400 ms，摆锤相位和快弹位置也得用新观测重算。P1 可以交付“等过线后击打”“沿安全带前进”这类意图，附适用条件和有效期。P0 每轮从当前帧重新生成动作。

- **可观测门。** 按机制检查必需量。惯性滑行需要位置、速度、制动响应和延迟的可信区间。摆锤需要带方向的相位、频率和输入响应窗。车道局可以只要车道、到达时间和相邻车道占用。缺帧、目标换轨或切屏后，扩大预测区间或撤下该模型。速度、身份和相位各自过门。
- **可执行门。** 从**预计生效网格**向前推演，把在途输入一并算进去。对 32 条候选先过官方编译与冲突顺延，再评估正常生效和晚一网格两种情况。碰撞检测检查整段扫掠，避免物体在两个 50 ms 采样点之间穿过去。摆锤的置信区间若无法覆盖某个可执行按键时刻，放过这一拍。
- **收益与算时门。** 保留低成本基线和随时可返回的当前最佳候选。`<3 ms` 约束的是**状态外推、编译、几何筛选与选动作的总耗时**，在目标并发负载下看 p99，并限制每轮对象数、候选数和前瞻帧数。到预算就返回已经验过的候选。只有旧序列的后续动作仍可接受时才 `skip`，否则发当前机制的保守替代动作。静止、释放和刹车各有适用条件。

最容易翻车的是**模型看起来拟合得很好，技能或接触状态已经换档**。`S03` 的碰撞、`S06` 的离散换道、`S17` 的窄相位窗，需要各自的解析算子。近期预测残差越界、动作回执异常、状态跃迁都可以让当前算子立即退出。32 路是候选上限，证据充足时 4 路也够。 [官方输入冲突调度](/D:/Projects/generalist-gaming-agent/data/gga/inputs.py:127) · [官方网格选择](/D:/Projects/generalist-gaming-agent/data/gga/game.py:74)

## 2. HKRL 三头吃什么

**用「保留空间位置的局部时空特征 + 多候选控制对象 + 带置信度的动作与几何」。** 单一 Hero crop 会在首帧选错、角色遮挡、RTS 多单位和第一人称局里一起失效。单一冻结语义骨干也很容易吃掉小弹丸、窄缝和单帧接触信号。

- **每步更新。** 保留低分辨率全局空间网格，叠加少数高分辨率局部块。用最近几帧的局部相关、边缘和运动来更新候选，保留尺度、视口坐标、轨迹年龄、遮挡和时间间隔。局部块可围绕多个可能受控对象、指针、车道危险区或当前交互区域。第一人称允许模型直接使用镜头响应和局部深度线索，无需输出 Hero。
- **异步补充。** 冻结视觉骨干的空间 token 可以作为重定位、界面地域和对象语义的辅助输入。DINOv2/SigLIP 是否值得留，由小目标和跨画风消融决定。缓存特征要带源帧与年龄，当前动作时相以轻量的最新帧测量为准。
- **三头共享的输入。** 给每个候选附上局部几何、相机变换、多帧特征、**上一测量区间内完整的动作状态序列**及缺失掩码。连续头输出位移与区间，接触头输出事件概率，离散头预测分支及其延迟。`getHeroPos()` 只用于 Forge 辅助监督与评测。训练时用无真值、错候选、遮挡和掉帧的输入跑完整链路。
- **OOD 证明。** 同一因果对换字体、调色板、背景和镜头后，动作效果的排序应保持一致。改变重力、键位或碰撞规则后，排序应随真实干预改变。按独立游戏代码或机制族留出，比较动作排序、校准和实际得分。`<5 ms` 分别测固定形状模型头和从新 JPEG 到输出的总耗时，GPU 同步开销算入实测。现有证据还无法保证 28 个隐藏游戏的覆盖。

## 3. `ActionLedger` 定稿

**契约是对可唯一识别的历史状态做精确还原。不可识别的区间返回 `UNKNOWN`。** 账本恢复的是官方调度层的输入状态。游戏监听器是否消费按键、是否处在吞输入动画期、是否产生了玩法效果，要由另一层证据回答。

1. **每帧分输入边界前、后。** 记录 `epoch, frame, pre_input, post_input, provenance`，键、按钮、指针分别带已知掩码。计划区间用 `[start,end)`。网格 `f` 的像素按 `pre_input(f)` 对齐，`held` 和当前 `program` 锚定 `post_input(f)`。已验证的四帧脉冲在 `f=4` 下发、`f=8` 释放，`5–8` 的画面归此前输入，`post_input(8)` 才是释放。重路径用整段动作暴露量，别用末帧按键代表 100 ms 区间。 [官方观测顺序](/D:/Projects/generalist-gaming-agent/data/gga/protocol.py:109)
2. **先保存意图，回执后提交历史。** 发动作前保留完整工具参数、最近确认的 held、指针、旧程序尾部和已知调度上下文。回执到达，以 `last_action.frame` 定生效边界，用 `received_frame` 做接收和延迟遥测。复用官方工具到步骤的编译语义和 `schedule()`，包含 baseline、重复按下、指针继承和同帧冲突。`program.x/y == None` 表示该步骤未指定指针目标，坐标从已知指针继承。调度上下文缺一块且能产生多个合法日程时，涉及字段填 `UNKNOWN`。 [程序快照](/D:/Projects/generalist-gaming-agent/data/gga/inputs.py:199) · [官方工具编译](/D:/Projects/generalist-gaming-agent/data/gga/inputs.py:528)
3. **`skip`、拒绝、替换分别处理。** `skip` 和 `ok=False` 让旧计划继续按原顺序执行，包括原定释放与 watchdog。接受的新程序在生效网格截断旧程序，并执行官方替换释放规则。`replaced` 用来核对裁剪，单靠它无法恢复旧程序细节。已发动作与回执对不上时，保留已确认的前缀，从下一个可信锚点重新建账。 [官方替换与拒绝语义](/D:/Projects/generalist-gaming-agent/data/gga/protocol.py:343)
4. **丢输入、跨格和重载各有边界。** `reload/relaunch` 开新 `epoch`，即使本局计时接着走。若回执只报告丢失类型而无精确发生帧，把最后可信状态到重新锚定之间标成未知。`input_failed/release_failed` 同样适用。跨网格时，旧计划已知且无中断就继续恢复输入。图片只用 `history + frames` 的实际时间戳对齐，重复或缺失画面单独标记。可恢复动作的帧可以缺图，有图的帧也可以动作未知。 [官方丢失与历史字段](/D:/Projects/generalist-gaming-agent/data/gga/protocol.py:130)

**必测断言**包括四帧脉冲收尾、同格替换、拒绝时旧程序释放、watchdog 指针继承、跨两格、无时间戳丢失、重载和鼠标拖拽顺延。每例同时断言坐标、键、按钮和已知掩码。

## 4. Bootstrap 定稿

**优先级按证据质量走。当前菜单上明确可执行的提示，加上可定位的目标，拥有最高权重。** Brief 按子句提取开局、玩法、重开、否定和空间限定。OCR 给文字、位置、置信度和帧号。几何候选帮忙验证区域与命中范围，单个矩形只能产生待查候选。

- **`S17`** 当前菜单的 `PRESS J` 可以覆盖旧 brief 的 F。要求当前页、新鲜帧、合法键名和足够高的文本置信度。**`S10`** 把“左边”和“中间是诱饵”编进同一候选约束，避免只搜 `PLAY`。 [S17 画面提示](/D:/Projects/generalist-gaming-agent/games/S17_pend_window/index.html:123) · [S10 brief](/D:/Projects/generalist-gaming-agent/games/forge_games.json:91)
- **`S04/S07/S08/S11/S12`** 使用原图上的分块 OCR 和局部增亮，边角保留候选额度。`S04` 左下和 `S08` 靠中央的浅小字都要能命中，`S08` 的 Space 子句只给玩法。`S11` 的 ENTER 绑定右下点击，`S12` 的 BEGIN 绑定右上点击。**`S19`** 暗画面仍可生成菜单候选。已看清“任意键”提示时可发一次对应按键，进到新页后撤销开局队列，避免继续发送确认键。 [S04 标题绘制](/D:/Projects/generalist-gaming-agent/games/S04_glass_ribbon/index.html:245) · [S08 标题绘制](/D:/Projects/generalist-gaming-agent/games/S08_hold_lantern/index.html:201) · [S19 输入处理](/D:/Projects/generalist-gaming-agent/games/S19_false_menu/index.html:62)

验证从**已接受且已生效**的动作开始。候选去重按菜单页和实际执行结果记。确认交权须同时看到原菜单退出与独立的可玩证据，例如玩法 HUD、稳定棋盘或受控对象的低风险响应。只有背景、hover 或新子菜单变化时保持未确认。观察期用 `skip`，每个状态按游戏帧设有限预算，超时进入显式 `UNCERTAIN`。OCR 异步按菜单快照提交，队列只保留最新任务，结果按页面世代验收，进入玩法后丢弃旧任务，P0 无同步等待。

40 例的验收线就是 **至少 36 例在规定时间内独立进入 playing 并确认交权，0 例确定误交权**。1/40 已经是 2.5%。同时报首进 playing 时间、交权时间、uncertain 数与初始已可玩的数量。这是固定回归集的门槛，留出集另验。

## 5. Forge runner 定稿

**复用官方 `Game` 的浏览器、网格驱动和输入调度。单独注入 `lockstep_script()` 只解决了页面时钟。** 在仓库自己的评测适配器里注册 Forge 临时游戏规格，把 HTML 交给官方浏览器路径加载。以独立 worker 隔离 seed、base/mutate 和视口。适配器负责 URL、资源映射与真值采集，官方文件保持原样。所有候选都走 `src/chimera_agent.py` 的 `Agent.step(obs, tools)`，再由 `Game.handle_tool()` 提交。 [官方浏览器初始化](/D:/Projects/generalist-gaming-agent/data/gga/browser.py:641) · [lockstep 注入](/D:/Projects/generalist-gaming-agent/data/gga/browser.py:739) · [正式网关动作路径](/D:/Projects/generalist-gaming-agent/data/kaggle_evaluation/gga_gateway.py:579)

- **真值带帧号。** 在测试侧从已知帧边界采集 `(epoch, episode_frame, phase, score, best)`，与 Agent 发出的交权帧回连。`get_observation()` 返回后再无锚点地 `page.evaluate()` 有竞态，不能拿读到的最新 phase 补签。记录首次进入 playing 与交权当帧状态，额外玩法探针放到独立实验。
- **视口与空策略做实。** 为每个变体设置实际 browser viewport，核对 `obs.info`、JPEG 尺寸、`innerWidth/innerHeight`、画布缓冲尺寸和 CSS 区域。每个相同 seed/变体/时限配一条全程 `skip` 对照，记录自动开始和自然得分。`S19` 是必杀回归，裁判不得发键。以并行运行评测覆盖率，以单局目标负载跑真实性能，两类数据分别验收。
- **得分从真值链路出来。** Forge 保存 raw current、raw best 与所用聚合规则，另外报告对 matched idle 的增益。Agent 只收到正式观测。公开 4 局用同一个入口验动作和耗时，本地公开素材缺正式 score reader 的部分仅使用可验证的代理指标。网格报告以 `last_action.frame` 和发出该动作的原始 `obs.frame` 计算，并单列拒绝、丢失和时延尾部。 [官方样本包说明](/D:/Projects/generalist-gaming-agent/data/submission/agent.py:95)

**可以定稿。** 四刀里，`ActionLedger` 先过边界断言，bootstrap 与 runner 可以并行落地，`chimera_agent.py` 固定两套评测的共同入口。**解析剪枝先影子跑，等动作归因、真实交权和端到端网格遥测过线后再接管动作。**