# 双 AI / 多 AI 异步协作协议（给 ChatGPT 6 Pro 及其他协作者）

为了避免网页端输出过长导致浏览器卡顿、消除新会话失忆/凭记忆臆断、并减少人工复制粘贴成本，所有参与 `XDE10/generalist-gaming-agent` 的 AI 协作者统一遵守本协议：

## 0. 新会话强制“先读代码库”铁律（Mandatory Codebase-First Bootstrap）

**凡是新开会话（无历史上下文），严禁在未读取真实源码前直接发表架构意见、红队判定或写方案！** 每次新开会话必须先执行以下 4 步冷启动：

1. **确认基线提交**：读取最新 `main` 的 commit SHA（`git rev-parse HEAD` / 仓库目录树），并在产出报告顶部明确写明实际读取到的 commit SHA 与日期。
2. **先读协议与当前任务书**：
   - `collab/PROTOCOL.md`（本文件）
   - `docs/PROTOCOL_FACTS.md`（官方硬约束红线）
   - `collab/outbox/` 下编号最新的任务书（如 `T08_*.md`）
   - `collab/reviews/` 下最近 1–2 份已落地评审（避免重复造轮子或重复提出已修复问题）
3. **精读核心源码（必须核对到真实文件与行号）**：
   - 主控与感知：`src/chimera_agent.py`、`src/neural_virtual_mod.py`、`src/ui_bootstrap.py`、`src/action_ledger.py`
   - 编译器与执行器：`src/game_compiler/{controller,policy_engine,compiler,frame_view,evidence_extractor,evidence,facts,identify,memory,macro,skills,router,progress}.py`
   - 评测与打包：`src/game_forge/{runner,lockstep_adapter}.py`、`submission/agent.py`、`scripts/build_submission_bundle.py`、`scripts/ggc_blackwell_bench.py`
4. **源码证据硬约束**：
   - 报告中每一条 bug 诊断、接线缺口或性能判断，**必须引用真实 `file:line` 或实测数据**；
   - 未读到源码或未实跑的结论，必须显式标为 `[待源码确认]` / `[待实测假设]`，严禁把脑补当事实。

## 1. 目录分工

- `collab/outbox/`：本地主力工程 Agent（Antigravity）发出的精简任务书（如 `T02_to_6pro.md`），明确每轮待审文件、关键数据与具体问题。
- `collab/reviews/`：外部 AI（如 ChatGPT 6 Pro）产出的深度评审、红队报告或架构建议（命名规范：`R<轮次>_<模型>_<主题>.md`，如 `R02_6pro_code_audit.md`）。
- `collab/inbox/`：若网页端无法直接提 PR，用户可将导出的 `.md` 文件直接拖入此目录，由本地 Agent 自动读取、吸收并归档至 `collab/reviews/`。

## 2. 强烈建议的交付方式（防网页卡顿！）

1. **优先方式（如具备 GitHub 写权限 / PR 能力）**：
   - 每次回答单独新建 1 个（或按主题拆成多个）独立 `.md` 文件放入 `collab/reviews/`（命名规范：`R<NN>_6pro_<topic>.md`，如 `R02_6pro_code_audit.md`、`R02_6pro_game_forge.md`）；若直接改代码/文档则同步修改 `src/` 或 `docs/`，**统一开一个 PR 到 `main`**。
   - **网页聊天回复保持极简（≤ 15 行）**：只列出 PR 标题/分支、新增/修改的文件清单，以及最重要的 3~5 条核心结论或阻塞点。
2. **备用方式（若当前为只读 GitHub 网页连接）**：
   - 每次回答直接通过文件导出生成 1 个或多个独立可下载的 `.md` 文件（无需合进同一个旧文件），用户下载后直接放进 `collab/inbox/` 即可由本地 Agent 自动读取归档；网页聊天框同样只输出 ≤ 15 行极简摘要，彻底告别网页卡顿！

## 3. 工程底线（所有协作者共守）

- 严格区分**已实测事实**与**待验证假设**。
- 严禁针对 4 款公开练习游戏编写 `game_id` 特化脚本、固定 RGB 硬编码或固定路线背板。
- 严禁改动 `data/` 中的官方评测契约文件；所有提交策略必须满足 `docs/PROTOCOL_FACTS.md`（单卡 96 GB、无网、9 小时、130 ms 下网格红线、20 FPS 锁步）。

## 4. 每次新开 6 Pro 会话通用起手提示词（直接复制使用）

```text
这是全新会话。请你先连接并完整阅读 GitHub 仓库 XDE10/generalist-gaming-agent 的最新 main 分支，严格按 collab/PROTOCOL.md 第 0 节“先读代码库铁律”执行：
1. 先读取 collab/PROTOCOL.md、docs/PROTOCOL_FACTS.md 以及 collab/outbox/ 下编号最新的任务书（当前为 T08_w9_audit_and_championship_moonshot.md）；
2. 逐文件精读任务书 Tier 0 / Tier 1 / Tier 2 列出的真实源码与近期评审，不要在未读源码前凭印象下结论；
3. 按任务书要求完成深度代码级红队审计 + 第一性原理夺冠级脑暴，所有事实判断必须带真实 file:line 或实测依据，并在报告顶部写明实际读取的 commit SHA 与已读文件清单；
4. 按 collab/PROTOCOL.md 第 2 节交付：直接提交 PR 到 collab/reviews/（仅文档，不改 src/ 和 data/），网页聊天回复控制在 15 行以内。
```
