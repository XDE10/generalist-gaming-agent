# R21 Ultimate：正确性修复通过，动态性能门失败

**限定范围CPU正确性 PASS_SCOPED；主动态性能 FAIL_SCOPED；生产/B仍BLOCK。本轮未达成全部硬目标，不能发布为“5×–10×提速已完成”。**

授权分支仅 `codex/r21-02-6pro-review-fixes`。本轮基点 `5fcdf1af943510dba67e487fc83a0ca1410b5fa0`，前代代码提交 `e55ab6cccdefc6e6dcf839b780056a976dd98da3`。审计日期 2026-12-05（Asia/Shanghai）。

| 对象 | SHA256 |
|---|---|
| 当前 entry.ipynb | `5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64` |
| 当前 agent.py | `fd09249fd2a55f13b29aa6acfeedcaaeec816d1bf0e252daa9293a25f0883dda` |
| 前代 entry.ipynb | `fa9ad9b1a4a441f3673fa5e91fff7589241cb4b0b74413c26b701cbdd2d7d4eb` |
| from-5fcdf1a.patch | `61cc4c79a4cbb987003e48b2ac00ec3f58ea9f83d8ab8564b111710633b3f9b3` |

## 冻结与回归

[两次干净构建](inspection/r21-ultimate/build-reproducibility.json)分别用普通Python和-O，16个输出文件逐字节一致。冻结目录为 `review-fixes/eyes-r4-fix/`。只改0-based Cell 6/10/13/15/19/20的source，其他source、metadata、outputs保留；官方生产Cell20未运行。

[最终回归](inspection/r21-ultimate/final-regressions/summary.json)为普通13/13、-O 13/13；每轮207个具名检查全绿。严格runner把测试体和runtime_loader fixture均以compile(optimize=0)编译保留assert，候选仍按真实解释器-O编译，并用sentinel验证两侧。此前harness版本的结果另存 `regressions-before-harness-guard-fix/`，不替代最终结果。

四类已知阈值翻转在固定/随机域归零；1,320组热点属性比较13,428,090个颜色通道，零不符。单次当前JPEG共享RGB、精确small/motion/evidence与追踪契约有对照。冗余集成胶水58→29（减半），Cell13总行数3717→4142；没有把搬入类的方法正文当成删掉一半代码。

## 主动态暖态p95（ms）

以下为with_cycle_calls分支；两分支全部1,080行/2,160测量均保留并受门约束。small为320×240；worst为每步独立1920×1080满噪JPEG。

| 模式 | 图像 | 完整感知 p95 | 完整门（严格小于） | Eyes p95 | Eyes 门 |
|---|---|---:|---:|---:|---:|
| 开局（含 Scene） | small | 10.702548 | 35.0 | 1.177919 | 1.5 |
| 开局（含 Scene） | worst | 60.320379 | 35.0 | 4.860596 | 1.5 |
| 对局（跳过 Scene） | small | 6.350965 | 5.0 | 1.193001 | 1.5 |
| 对局（跳过 Scene） | worst | 54.442753 | 25.0 | 3.958112 | 1.5 |

small Eyes通过1.5ms门；worst Eyes、small对局完整路径、worst开局/对局完整路径均失败。完整阶段与边界见 [AUDIT.md](AUDIT.md) 和 [主报告](inspection/r21-ultimate/final-performance/report.json)。普通和-O校验器均返回失败；[999ms毒化负例](inspection/r21-ultimate/final-performance/negative-999ms.json)被拒绝。

静态相同bytes的60样本诊断为small/worst 1.282333/20.740255ms；未见历史端点worst为79.341170ms。这些只作诊断。前代是720p静态复用口径，不能与本轮1080p动态边界直接相除宣称5×。5×–10×及动态速度硬目标仍FAIL。

## 证明、缺证与复现

[完整审计](AUDIT.md)、[变更历史](CHANGELOG.md)、[机器审计](audit.json)、[缺证](missing-evidence.json)、[汇总与证据SHA](inspection/r21-ultimate/final-summary.json)。因果证明见 [CAUSAL_INVARIANTS.md](inspection/r21-ultimate/CAUSAL_INVARIANTS.md)，生命周期/菜单/并发见 [LIFECYCLE_AND_REFACTOR_PROOF.md](inspection/r21-ultimate/LIFECYCLE_AND_REFACTOR_PROOF.md) 与 [独立审查](inspection/r21-ultimate/LIFECYCLE_INVARIANTS_REVIEW.md)。改写前五份根文档逐字节归档于 [predecessor-docs](inspection/r21-ultimate/predecessor-docs/)，旧失败证据未删除。

M1官方SDK/原59格runner、M2冻结68帧准入、M3历史142→0原始轨迹、M5生产依赖/实际加载/Cell20均保持BLOCK。CPU可见EFFECT不等于分数增长，纯观察的隐藏因果不可识别性仍明确保留。未修改main，未读取封存盲测源码，未操作GPU/Colab/Kaggle。

从本目录运行，输出用新目录：

```bash
python review-fixes/run_r21_regressions.py review-fixes/eyes-r4-fix/entry.ipynb --out repro-r21-regressions --jobs 1
python review-fixes/benchmark_r21.py review-fixes/eyes-r4-fix/entry.ipynb --legacy-verifier frozen-source/eyes-r4/verify_r4.py --out repro-r21-performance
python review-fixes/r21_performance_gate.py repro-r21-performance --candidate review-fixes/eyes-r4-fix/entry.ipynb --output repro-r21-performance/validated.json
```

性能失败的非零退出是正确审计结果，不能用测试套件全绿冲销。

## 发布回执

代码/证据提交 [`0aca786d82c85077809b7ad34b66ac287003dd1e`](https://github.com/XDE10/generalist-gaming-agent/commit/0aca786d82c85077809b7ad34b66ac287003dd1e) 已推送至授权分支，`remote_receipt_status=VERIFIED_CODE_COMMIT`。714个包内文件对象与完整清单匹配；7个关键blob完整回读逐字节一致，含entry、agent和2.36MB配对原始计时。授权目录外565个文件对象及main ref保持不变。见 [remote-verification.json](remote-verification.json)。随后仅追加本回执及关联元数据；源码、冻结产物、测试和计时不变。

生产preflight已在普通和-O模式实际执行，均exit=1、decision=BLOCK；执行记录见 [production-preflight-executions.json](inspection/r21-ultimate/production-preflight-executions.json)。

最终独立复核见 [FINAL_INDEPENDENT_REVIEW.md](inspection/r21-ultimate/FINAL_INDEPENDENT_REVIEW.md)，包含原始分位数独立复算、两次构建身份和-O fixture断言检查。
