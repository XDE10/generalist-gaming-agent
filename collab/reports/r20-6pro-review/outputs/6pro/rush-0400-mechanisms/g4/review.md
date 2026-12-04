# [正在跑的实验] 正式双对照裁决与不足证据

## [正在跑的实验] 最后一次真实只读查询

[正在跑的实验] 设备上已配置 Kaggle CLI 查询开始 2026-12-04T11:43:45.185237+00:00、结束 11:43:48.396869+00:00，对应新加坡时间 **2026-12-04 19:43:45–19:43:48**。命令 kaggle competitions submissions -c generalist-gaming-agent --csv，exit 0，两个目标行都存在。原件在 D:/Codex/Artifacts/gga-rush-6pro-audit-tmp/crate_evidence/official-live-query-final.json；较早 19:14 查询原件未覆盖。这是该时点状态，不宣称之后仍未变化。

| 证据状态 | submission | 描述 | 此次查询状态 | publicScore | privateScore |
|---|---:|---|---|---|---|
| [正在跑的实验] | 59335053 | Original 0388 generic no routes Flash-Next | SubmissionStatus.PENDING | 空 / null | 空 / null |
| [正在跑的实验] | 59335054 | PR18 generic no routes Flash-Next | SubmissionStatus.PENDING | 空 / null | 空 / null |

[正在跑的实验] Δ_public=S59335054−S59335053 仍为 null，不能填 0 或宣布 PR18 正式输赢。没有读取/打印凭据、登录浏览器或新提交。

## [提案] 正式出分后的定量裁决

[提案] 先验证两行 COMPLETE、publicScore 有限，并用 launch / submission / artifact 清单核对实际源 SHA、模型、wheel、无样例路由和执行完整性。错误/超时/缺分不按 0 补入；如果路由或推理预算不同，就不能解释成 PR18 控制逻辑的单因素效应。

| 证据状态 | 结果 | 工程裁决 |
|---|---|---|
| [提案] | 任一 PENDING / ERROR / 空值 | 差值空位，只跟踪真实状态，不提前改默认分支 |
| [提案] | Δ_public≤0 | 保留 restart-only；PR18 整体不进入 rush，独立 CPU 修复仍可保留 |
| [提案] | 0<Δ_public<0.010 | 单次小幅正差，不宣称稳健显著；优先分解组件；复测须冻结 artifact |
| [提案] | Δ_public≥0.010 | 官方对照支持该 PR18 artifact 整体改善；仍执行 Crate/Survivor 护栏，不能将增益全归回执文字或未消融组件 |
| [正式榜分] | 某正式 publicScore 实际>0.400 | 只为该 submission / artifact 登记突破 |
| [正式榜分] | 后续正式 publicScore 实际≥0.450 / ≥0.500 | 才登记相应里程碑，开发/CPU 数字不能替代 |

[提案] 0.010 是工程决策带，不是统计显著性阈值。16 局公榜汇总没有逐局配对方差，不能据此给可靠显著性结论；两种开发 seed 也不足以推导私榜置信界。任何单次公榜差值都不是泛化下界。

## [开发对照] 既有证据与因果缺口

[开发对照] 已落盘同卡三局 600s 原版均分 0.553492、PR18 0.466455，差−0.087037；Crate 579→344 主导差值。六款 180s 的−0.0052 与后续 Crate 344/344 是不同预算/轨迹，不与三局 600s 均分拼接。后续 344/344 trace 为 3600 帧 / 180s，历史说明文字中的“600s”应纠正。依据同目录 Crate 证据审查及 c047ac77 / crate-ablation 原始报告。

[开发对照] Crate 319 后平台有已送达输入及位移/撞墙记录，不能说整个区间只重复同一顶墙程序。旧 trace 缺 Coach PLAN/ACT/CODE 原文、controller 生命周期、scene/crop 和 no-op 基线；controller_active_grids=0 无法区分 CODE:none、编译拒绝、运行异常或其它未记录原因。送达、视觉响应、可归因效果、分数变化四层分开；缺口保持 INSUFFICIENT_EVIDENCE。

[CPU 功能验证] 本轮最终 59 格 RTC 未过联合门，Eyes 完整路径 p95 也未过门；schema 测试只证明 gate 按合同拒绝/接受输入。脚本已准备不等于已经完成 G4 对照，本轮不批准组合候选提交。

## [提案] 为什么最小矩阵不等同榜分预测

[提案] 确认固定六开发游戏×两 seed×两臂，24 episode；均分默认只包括预注册五评分游戏的 10 个配对差值。Cave 无 reader，保留 null，单独考核漏格/非 reload 恢复，四个 Cave episode 仍必需。输出显式分母，运行后不得删游戏或改分母。

[提案] Survivor≥2050、Crate≥540、Sigil≥24、Blarglike≥5、Asteroid≥1260、Cave missed<20%、开发均分增益≥0.02、安全计数0 是减少开发回归与执行风险的放行门。它们无法决定公榜未知游戏混合、策略适配、采样波动或私榜分布，不保证>0.400，也不外推0.450–0.500；下一冻结 artifact 的正式返回分才回答目标是否实现。

[提案] gate 通过后再完成离线通用性、路由和依赖审查，将唯一 artifact SHA 交既有打包入口。未确认截图/回执或评分单位就保持 BLOCKED；runbook.md 提供 hash 绑定审阅表和 attach 命令，明确补证路径，不会自动把未知置零。

