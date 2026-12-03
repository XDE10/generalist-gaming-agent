# CHIMERA R16 深度开发交接

- 本地独立工作区为 D:/Projects/generalist-gaming-agent-r16-6pro。GitHub 分支为 codex/r16-6pro-next。基于证据分支 da189d8579faabec0f741c28e104ad1e88cb652f，移植 PR #15 的英雄识别提交 1fb5df9。预算候选仍通过 scripts/prepare_r16_budget_candidate.py 单独构建，默认预算没有全局改掉。禁止合并 main。
- R16 原始实现使用 21b22b1abdb7dbef0847f31a7b346bc41fa2f24f，见 [PR #14](https://github.com/XDE10/generalist-gaming-agent/pull/14)。英雄独立改动见 [PR #15](https://github.com/XDE10/generalist-gaming-agent/pull/15)。实验数据继续收录在 [证据分支](https://github.com/XDE10/generalist-gaming-agent/tree/codex/r16-g4-evidence/collab/reports/r16-g4)。
- 官方提交 59306034 已在 2026-12-03 22:24:04 新加坡时间接收。分数直接查 [Kaggle 提交](https://www.kaggle.com/competitions/generalist-gaming-agent/submissions)。不要将本地 placeholder 或服务验收输出当成成绩。
- 正式版入口冷启动 462.455 秒，生产策略通过回归。单条 Qwen 请求总耗时约 1.53 秒，首字约 339 毫秒，NEXTN 草稿接受 120/225。官方单帧动作通过只代表协议兼容。证据根在 collab/reports/r16-g4/qwen-offline-smoke-followup/official-v1。
- 原生产默认每局 16 次、6 秒、25% 保留。独立预算候选采用 32 次、180 秒、25% 保留及 request_wall。PR #15 只改变粗网格无法解释运动时的精细回退，保留独立动作回执门槛。CPU 回归分别是预算 31 项测试 / 46 子项和英雄 40 项测试 / 55 子项。
- 必读资料在 docs/R16_QWEN_OFFLINE_PROFILE.md、docs/R16_QWEN_C0_G4.md、collab/reviews/R17_6pro_qwen_c0_implementation.md。网盘还含 6Pro 最终研究方案、C0 初步绑定及实测摘要。完整源代码以后者所指的 GitHub 分支为准。新实测以最新证据分支为准。
- 本机验证命令使用 D:/Projects/generalist-gaming-agent/.venv/Scripts/python.exe，PYTHONPATH 设为 D:/Projects/generalist-gaming-agent/data，执行目录为独立工作区。网页端看不到本地机器和虚拟环境，通过已授权的 GitHub 或 Drive 读取。
- 没有打包 data/、模型、密钥、运行权限或私人游戏原件。C0 历史 120 秒校准与正式 600 秒指标不同，严格绑定尚未完成。
