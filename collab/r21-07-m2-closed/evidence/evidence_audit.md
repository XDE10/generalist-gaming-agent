# R21-07 附件独立证据复算

## 审计范围与结论

本报告只证明附件的完整性、68 帧正向准入绑定、历史 M1/M3 轨迹核算以及 M5 离线计划的一致性。生产代码未改动，未操作 GPU、Colab 或 Kaggle，未启动任何外部路由。新冻结 Git SHA 的 M1 59 格和 G4 四局仍须重新运行；附件中的旧结果不授予新 SHA 放行。

可复算入口为 `recompute_handoff_evidence.py`；机器可读结果为 `evidence_audit.json`。脚本使用显式异常检查，因此 `python -O` 不会移除准入检查。

## 附件完整性与 68 帧准入

- ZIP 中 89 个受 `sha256-manifest.json` 约束的成员逐一 SHA256 一致；manifest 自身与 ZIP SHA256 另外记录。
- `admission-gate-manifest.json` SHA256 为 `923f0c19f06cabbee94008ca159bd55a1e92442e55e5479210c14ed01924c989`，与 `snapshots68.json` 中绑定值相同。
- `manifest.snapshots.candidates`、`snapshots68.rows`、`approved_asset_ids` 和 `source-mapping.frames` 的唯一 ID 集合均为相同的 68 项。每项的准入状态、split、相对路径以及 frame SHA256 都一致。
- 34 个场景、每场景两帧：`wild_stress` 10 帧，`replicated_dev` 58 帧。先完成全部正向准入元数据检查，再打开和解压帧数据；封存帧读取数为 0。
- 所有帧现位于 `handoff/snapshots/<asset_id>/F_curr.jpg`，可以直接运行本轮 M2 评测。
- 原 inventory CSV 和每帧 `pack.json` 未包含于附件，报告保持“绑定已准入 manifest”的证据范围，不声称重新开展原始来源准入审查。

## M1：从 59 条原始轨迹独立复算

每条耗时使用 `1000 * (agent[1] - agent[0])`；p50 为普通中位数，p95 为 nearest rank，即排序后第 `ceil(0.95 * 59)` 项。

| 指标 | 独立复算 | 与 receipt 一致 |
|---|---:|---|
| p50 | 26.917900002445094 ms | 是 |
| p95 | 45.14069999277126 ms | 是 |
| max | 48.773100003018044 ms | 是 |
| eligible grids | 59 | 是 |
| missed grids | 0 | 是 |
| accepted non-skip | 24 | 是 |
| nonterminal non-skip | 23 | 是 |

轨迹帧号严格为 `4, 8, …, 236`，所有 gap 均为 0。该轮为 240 帧的 CPU 功能验证，actor 使用 350 ms mock latency，Coach 关闭，score reader 缺失，`passes_joint_gate=false`。

历史产物身份为 notebook SHA256 `23c9ea539d09a9b063e685792c2d669bae078a13431d54e90f18795c38fd16d3`、agent SHA256 `f536566c9e1a0344a4fe55f954da2201acb4f8f9857c2bb61fa38a2bb17d1df3`。附件未提供可由这些字节独立绑定的 Git commit SHA。此成绩应保留为旧产物历史证据。

## M3：600 秒历史对照的口径分离

`pair.json`、两个 summary、两个 trace 与 `m3-verified.json` 的 SHA256 和共享字段完全一致。每局 12000 帧、每 4 帧决策、起点第 4 帧，得到 2999 个可决策格。由相邻帧号独立推导的缺格数与 trace.gap 求和相同，末尾缺格均为 0。

| 指标 | baseline | RTC | RTC − baseline |
|---|---:|---:|---:|
| 实测 trace 行数 | 2857 | 2999 | +142 |
| 独立推导 missed grids | 142 | 0 | −142 |
| summary raw score | 2142 | 2054 | −88 |
| summary controller active grids | 2733 | 2807 | +74 |
| summary Coach calls | 91 | 83 | −8 |
| trace Coach event entries | 91 | 82 | −9 |

这里验证的是历史 `s21_survivor_draft`、seed 42 的 R20 开发比较。baseline agent SHA256 为 `1d9c5e715f71470e17e05ff71d702bdd69d05422b2b1ea80c256779e8974e4a6`；RTC agent 为 `6af17949ed2a989997870e077656947d6d5437078ee28ca2e8a80554e4d1af08`。原始分数来自 summary 的 `forge_best_score`，所附 trace 没有可独立重算分数或 controller active grids 的字段。它们的摘要一致性和哈希已经核验，数值没有冒充独立逐帧重算。

RTC 的 Coach summary 声称 83 calls，而 events.coach 只有 82 条；附件未提供解释末尾一次调用的事件记录。此差异不影响已经独立重算的 0/2999 漏格，但应保留为历史 Coach 证据缺口。

## profile：诊断记录与正式性能门分开

附件明示 `DIAGNOSTIC_ONLY`，每条件只有 5 warmup + 12 timed samples；并且其额外 forced-tier 部分绕过提前返回，仅用于估算条件阶段耗时。不能把该部分作为生产路径总耗时。

24 条生产诊断帧均 `ui_cache_hit=false`，同条件 12 个 JPEG SHA256 均唯一。以下 p50/p95 已由 raw samples 重新核算，与 JSON 汇总值一致（四位小数舍入容差）：

| 条件/子项 | p50 ms | p95 ms |
|---|---:|---:|
| small evidence_ui | 1.9608 | 3.6405 |
| small resample | 0.3478 | 0.4309 |
| small hash | 0.0368 | 0.1114 |
| small ledger | 0.3750 | 0.5437 |
| small ui_candidates | 1.0532 | 2.6096 |
| worst evidence_ui | 7.2650 | 14.9514 |
| worst resample | 2.3283 | 7.4364 |
| worst hash | 1.5545 | 2.2839 |
| worst ledger | 0.5099 | 0.7220 |
| worst ui_candidates | 2.5999 | 5.0327 |

提示中的 `2.13 ms / 3.02 ms` 无法由这个 profile 的汇总口径复现，应该找到对应正式性能记录，或在相同机器、同一预登记计量方法下重测旧代码和新代码。本报告不把各子项 p95 相加当成总 p95。

## M5：离线无路由清单

计划状态为 `offline_plan_only`，基准为 `0aca786d82c85077809b7ad34b66ac287003dd1e`。路由约束保持一致：

- 独立 lane `r21-07`，独立 root `/content/gga-b-r21-07`，coordinator 最后参数为 `r21-07`。
- 允许共享 symlink 仅 `prep.json`、`drive.conf`、`harness`、`official`、`browsers`。
- `upstream`、`upstream/o1` 和 `GGA_O1_DIR` 在禁止清单中；禁止复用 `argon-coordinate.py b` 路径。
- 四局资产清单与 episode 顺序集合一致；本轮没有打开或运行四局资产。
- 六开关为 RTC_PREFETCH=1、RTC_OPEN_HOLD_FIX=1、BORROWED_EYES_CTL=1、EYES_R4=1、DEFEAT_MODAL_HANDOFF=0、CONTROLLER_AUDIT=1。

附件只含计划，并未包含四个 trusted runner 文件、模型 bootstrap 源文件或现场 serving receipt。故确认的是静态清单一致性，不是部署包字节与实机服务链验收。计划自己的 pending items 仍包括：同候选五门全绿、warm Cell20 receipt、四局 durable mirror SHA、controller release authorization，以及禁止复用旧 R21-06 ZIP。本轮未触发任何网络服务、GPU、Colab 或 Kaggle 操作。

## 附件函数的缺陷核实补充

对完整 137 行函数检查可确认 D1–D4 机制存在：120×160 得到步长 1×1；周期扫描双层子区间循环内反复排序增长的 gaps，最坏复杂度还带排序的 log 因子；tier2 对差分数组 peak 下标没有恢复到采样图边界下标，行与列都需要统一坐标约定；固定 20 支持数与工作图尺寸无关；tier3 将二次抽样后的 blob 像素数与一次抽样面积比较，填充判定量纲不一致，且使用 4096 桶。D5 需在真实 `_be_observe` 调用链上剖析，附件函数本身不能完成证明。
