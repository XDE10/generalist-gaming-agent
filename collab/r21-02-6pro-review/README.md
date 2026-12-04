# R21 G1–G4 修复与复验

**CPU 回归 PASS_SCOPED；本轮性能 FAIL_SCOPED；生产/B 保持 BLOCK。**

授权分支：`codex/r21-02-6pro-review-fixes`，基点 `ccd2f0f180211dcb6b6850ccd0b511f99b44556c`。当前候选 SHA256：`fa9ad9b1a4a441f3673fa5e91fff7589241cb4b0b74413c26b701cbdd2d7d4eb`。

详审见 [AUDIT.md](AUDIT.md)，变更见 [CHANGELOG.md](CHANGELOG.md)，远端回读见 [remote-verification.json](remote-verification.json)。

## 冻结与重建

| 对象 | SHA256 |
|---|---|
| 原始 f0 基线 | `f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493` |
| ccd2 上一版候选 | `a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea` |
| 当前 entry.ipynb | `fa9ad9b1a4a441f3673fa5e91fff7589241cb4b0b74413c26b701cbdd2d7d4eb` |
| 当前 agent.py | `ec855fa119d48d244ca9b9bc9d04065e7ec839e9a823d288016feb0e29fd06cd` |
| a4dc→当前增量补丁 | `265ede483161fe0bf5f85df03a791f9e7e7b9822227189b8999ec12f81f7a110` |

两次干净构建、真实 f0 副本 git apply、真实 a4dc 副本增量 git apply、篡改基线/补丁/导出物负例均通过。Cell20 的前缀哈希和发出模块哈希自动刷新；完整文件哈希由外部 manifest 绑定，未声称文件能包含自身最终 SHA。只修改 0-based Cell 6/13/19/20 的 source，原 metadata/outputs/其他 cells 保留。
## 当前暖态 p95（ms）

| 模式 | 场景 | 完整感知 | Eyes r4 |
|---|---|---:|---:|
| opening_scene | small | 9.597153 | 0.666654 |
| opening_scene | worst | 68.483295 | 0.827081 |
| gameplay_scene_skipped | small | 6.803673 | 0.671791 |
| gameplay_scene_skipped | worst | 54.727452 | 0.906729 |

## 已观察到的语义差异

用户指定的 reduce/draft/ctl_vnow 重采样不是旧算法的位级替换。G4 的诊断 PASS 表示这些反例已被可靠复现，不能读作“零漂移通过”。

- 320×240 合成图改变 464 个像素时，delta 从 `0.0032430103` 变为 `0.0040032682`，跨过 FROZEN `0.004`。
- 改变 24,600 个像素时，delta 从 `0.2198257148` 变为 `0.2201343626`，跨过 BIG_CHANGE `0.22`。
- 相同 JPEG 端点，缓存复用 motion 为 `0`，draft fallback 可为 `0.0065775616`。
- 两条强度 17、宽一像素的线，旧/新证据表示的 `>16` 变化计数为 `0/160`，位于 G1 全局数量阈值 `134` 的不同侧；这是表示诊断，未冒充 SDK EFFECT 结算。

结构优化另有精确对照：RGB 最大值、Blob 全字段及顺序、匹配 greedy/ties、历史/static 更新均逐项比较。上述采样差异不因结构检查通过而消失。
## CPU 复现命令

从本目录运行，结果必须写新目录：

```bash
python review-fixes/run_cpu_review.py --out repro-cpu
python review-fixes/benchmark_g1g4.py review-fixes/eyes-r4-fix/entry.ipynb --legacy-verifier frozen-source/eyes-r4/verify_r4.py --out repro-performance
python review-fixes/performance_gate.py repro-performance --output repro-performance/validated.json
```

第一条自动执行全部 CPU 检查，并含两次干净构建。第二条先落盘预登记再采集所有样本，第三条复算并核验源码身份；不达标返回非零。行为测试使用普通 Python（内含断言）；证据校验器分别使用普通模式和 `-O`，其正式门不依赖可优化 assert。

当前冻结输出：`review-fixes/eyes-r4-fix/`。`entry.ipynb.patch` 从原 f0 应用；`from-a4dcf7f5.patch` 从授权父版本应用；旧父版本副本在 `review-fixes/history/a4dcf7f5/`。第一次失败冻结的源码、候选和所有数据分别在 `inspection/g1g4/attempt-1-source/` 与 `inspection/g1g4/final/`，该目录名是历史执行路径，最新选择以 `performance-attempts.json` 的 latest 为准。
## 缺证与保留状态

M6 在 CPU 生产者/消费者链条闭合，新增七组并入 causal-final，总计 25/25。原十八组中两处断言按授权行为变更更新：shop UNKNOWN 后先工作；足够大的 pointer 视觉迁移可成为 EFFECT。新正例走真实 `_send → Compiler → EvidenceLedger`，没有注入 synthetic settlement；使用合成 112×80 PNG/回执，裁图采样另由 G4 验证。

M1（官方 SDK/原 59 格 runner）、M2（冻结 68 帧和准入）、M3（142→0 原始轨迹）、M5（生产依赖/实际加载/Cell20）保持 BLOCK/unverified。G4 零语义漂移为已观察 FAIL。没有操作 main、封存资产、GPU、Colab 或 Kaggle。

机器可读状态见 [audit.json](audit.json)、[missing-evidence.json](missing-evidence.json)。当前全部测试见 [inspection/g1g4/final-v2/suite-summary.json](inspection/g1g4/final-v2/suite-summary.json)，全部计时版本见 [performance-attempts.json](inspection/g1g4/performance-attempts.json)。旧 a4dc 完整耗时 small/worst p95 为 17.966688/111.971694 ms，保存在 `inspection/final/full-perception/`；旧 full `<2ms` 仍单独报告，不改写成历史 Eyes-only 门。

## 远端代码与证据提交

代码/证据提交：[e55ab6cccdefc6e6dcf839b780056a976dd98da3](https://github.com/XDE10/generalist-gaming-agent/commit/e55ab6cccdefc6e6dcf839b780056a976dd98da3)。父提交为 `ccd2f0f180211dcb6b6850ccd0b511f99b44556c`。回读 315 个交付文件的 Git blob 身份，范围外 565 个文件保持原值，另有 8 个关键文件内容逐字节回读。详见 [remote-verification.json](remote-verification.json)。后续回执提交仅更新元数据，候选字节不变。
