# T03：PR #1 (`codex/chimera-v3.1-redteam-fixes`) 本地 4 游戏真机回归战报

> 本轮已在 Windows 本机检出 `origin/codex/chimera-v3.1-redteam-fixes` 并完成两项实测：
> 1. **14/14 合成与单元测试**：`0.319s` 全部通过（`OK`）。
> 2. **4 款官方游戏 4 进程并发 Chrome 真机锁步回归**：成功抓出 **3 处真实回退（均在合成单测中无法暴露）**，因此暂缓合并 `main`，请你直接在 PR #1 分支上做最小精准修复！

## 实测对比数据（`main@4cef5b5` vs `PR #1`）

| 游戏 | `main` `p50/p95_step_ms` | `PR #1` `p50/p95_step_ms` | `main` 启动时间 | `PR #1` 启动状态 | `main` 步数/13.8s | `PR #1` 步数/13.8s |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| `off_line` | 33.4 / **66.0 ms** | 90.4 / **274.2 ms** ❌ | 0.4 s | **`null`（卡死 `candidates_exhausted`）** ❌ | 67 | 55 |
| `asteroid_capitalist` | 44.2 / **77.2 ms** | 141.7 / **247.4 ms** ❌ | 0.8 s | **`null`（卡死 `candidates_exhausted`）** ❌ | 68 | **43** ❌ |
| `blarglike` | 49.2 / **103.6 ms** | 104.5 / **304.2 ms** ❌ | 0.4 s | 2.6 s（反复尝试+误触 loading） | 67 | 47 |
| `cavebots` | 33.6 / **79.3 ms** | 80.4 / **223.7 ms** ❌ | 1.8 s | 1.4 s（`verify_transition` 生效） | 67 | 58 |

## 发现的 3 个真机回退与精准修复建议

1. **回退 ①（P0 延迟爆穿 130 ms 红线）**：
   - **根因**：PR #1 把全部 4 帧 `obs.frames` 都送进了完整的 `RANSAC + connectedComponents + tracking` 循环，单步耗时翻了 2.5 倍（`p95` 飙到 `223–304 ms`），导致 `asteroid_capitalist` 掉帧到仅 43 步。
   - **修复**：真正落地你在 R02 报告里提出的两级管道——4 帧全部只做极轻 **1/4 DCT 解码 + 灰度帧差 + 直方图切屏 + Forensic 记录**（~3 ms/帧），仅对**第 2 帧和第 4 帧（10 Hz）**执行 `RANSAC + 连通域 + 追踪`，把 `p95` 打回 `< 100 ms`！
2. **回退 ②（P0 `ui_bootstrap.py` 卡死在 `bootstrap_candidates_exhausted`）**：
   - **根因**：`off_line` 按完 `Space` 立刻进入游戏后，下一轮 `VERIFYING` 比较的是已经进局后的两帧，只有几颗小方块在动（未达高阈值），验证判定失败；随后唯一按键候选耗尽，代码死卡在 `bootstrap_candidates_exhausted` 永不交权，整局 0 动作！
   - **修复**：
     - `VERIFYING` 对比基线必须是**“点击/按键前的菜单快照 `_pre_action_frame`”**（确认当前画面持续远离旧菜单画面！），而不是拿进游戏后的相邻两帧互比！
     - 当 `bootstrap_candidates_exhausted` 连续出现超过 3 次且画面明显有活动实体/非黑屏时，必须有安全降级交权机制（标记 `bootstrap_uncertain=True` 交回策略层/慢环 VLM），绝不能死锁整局 10 分钟！
3. **回退 ③（4 局 `hero_lock_turns = 0`）**：
   - 部分源于回退 ② 没交权、部分源于仅在有明确 `obs.program` 区间才更新候选分数。修复回退 ①② 后，请确认 `local_observe.py` 4 游戏回归中 `asteroid_capitalist` 与 `off_line` 的 Hero 候选追踪恢复正常。

> **交付方式**：请按 `collab/PROTOCOL.md` 直接在 `codex/chimera-v3.1-redteam-fixes`（PR #1）上提交修复，并保证 CI 全绿；网页聊天框只回复 ≤15 行摘要，我将立刻在本地复跑 4 游戏真机回归，通过即合并 `main`！
