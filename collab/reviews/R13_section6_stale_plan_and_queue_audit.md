# R13 · Section 6.3–6.4 过期计划复核与队列审计

对照冻结说明第 6.3–6.4 节。结论：单飞请求加一个可替换待处理槽、以及完成时的代际 / 场景 / 对象复核都已经在现有代码里。这次不改 `controller.py`，避免和并行改动冲突。状态年龄由 `promotion_gate.state_age_stats` 读取控制器已经写下的 completion 遥测。

## 6.4 队列：一个在飞，一个可替换

`AsyncCompilerWorker` 的文档写明只有一个后端线程、一个正在执行的请求和一个可替换的排队请求（`src/game_compiler/compiler.py:370-371`）。结构上就是 `max_inflight=1, max_pending=1`，没有另起同名常量：

- `_pending: _Work | None` 与 `_active: _Work | None` 各只有一个槽（`compiler.py:381-382`）。
- `offer` 在锁内直接覆盖 `_pending`。同一代际记 `replaced_pending`，跨代际记 `discarded_pending`（`compiler.py:430-440`）。
- 工作线程把 `_pending` 挪进 `_active` 后才编译，编译期间新的 `offer` 只能填回那一个待处理槽（`compiler.py:533-542`）。
- 代际失效会在开工前丢掉旧的 `_pending`（`compiler.py:535-538`），`invalidate_epoch` 递增代际（`compiler.py:450-452`）。
- 更新的 `offer` 会抬高 `_sequence`。在飞任务回来时若序号或代际已经变，结果不进入 `_result`（`compiler.py:557-566`）。

场景切换时控制器调用 `worker.invalidate_epoch()`，并清掉 inbox（`src/game_compiler/controller.py:751-771`）。

## 6.3 旧计划：时间、场景、对象、前置与中断

完成时刻的状态年龄已经记在 completion 上：`issued_frame = completed.stamp.frame`，`observed_frame = stamp.frame`（`controller.py:802-812`）。`state_age_frames = observed_frame - issued_frame`，`stale` / `expired` 状态来自 `poll_result`。

`poll_result` 在消费时做三道拒绝（`compiler.py:463-486`）：

- `work.epoch != self._epoch[0]`
- `stamp.same_generation(result.stamp)` 不成立（episode 与 scene 代际，`src/game_compiler/contracts.py:49-55`）
- `stamp.frame >= expires_at_frame`

拒绝时计划与编译策略都置空，状态改成 `stale` 或 `expired`。控制器仍会把这条遥测放进 `_completions`，但 `_accept_policy_result` 要求 `status == "ready"` 且 `artifact.is_current(stamp)`（`controller.py:1206-1210`，`compiler.py:159-160`）。过期或跨场景的策略不会挂上。

场景本身会抬高 `scene_epoch`。`FrameViewBuilder.build` 在 ledger 代际变化或 `scene_cut` 时递增场景代际（`src/game_compiler/frame_view.py:155-171`）。下一帧 `same_generation` 失败，worker 被 `invalidate_epoch`，inbox 清空。

对象标识不写进策略 JSON。DSL 计划在派发前由 `MacroRuntime` 复核：

- `start` 要求同代际、未过期，且前置条件为 TRUE、中断条件未触发（`src/game_compiler/macro.py:96-133`）。
- `tick` 在代际变化时 `invalidate("epoch_changed")`（`macro.py:173-174`），中断与不变量继续每帧检查（`macro.py:189-193`）。
- 带 `target_handle` 的步骤要求该 handle 在生效帧上 `is_current`，否则 `target_expires_before_dispatch`（`macro.py:284-288`）。`TargetHandle.is_current` 核对可见性、episode、scene 和 `expires_at_frame`（`contracts.py:77-84`）。

`_PlanInbox.take` 再查一次 episode / scene，并拒绝过期计划（`controller.py:94-106`）。策略执行侧每帧用当前画面重建 `PolicyWorldState`，不用编译时的对象坐标（`controller.py:1486-1524`）。

`_accept_policy_result` 里的布局指纹只在完成戳等于派发戳时写入缓存（`controller.py:1215-1218`）。它不是第二次像素比对。场景是否仍是当时那一幕，靠 `scene_epoch` 和 `is_current`。

## 具体缺口（本次不改代码）

1. **锁竞争会丢掉最新请求。** `offer` 拿不到锁就记 `lock_contention` 并返回，旧的 `_pending` 留着（`compiler.py:415-417`）。这和“待处理槽永远换成最新状态”有一个窄窗口差距。改动会碰到编译线程，这次只记录。
2. **状态年龄窗口是最近 64 条。** `_completions` 是 `deque(maxlen=64)`（`controller.py:550`）。`stats()["recent_completions"]` 上的 p50/p95 不是整局。`state_age_stats` 按调用方传入的列表计算，不把这个上限悄悄放大。
3. **在飞请求不会中途取消。** 它会跑完，再因序号或代际被丢弃（`compiler.py:557-564`）。这符合“最多一个正在执行的请求”，多出来的代价是已经开始的那次 GPU 时间，不是一串过期截图排队。
