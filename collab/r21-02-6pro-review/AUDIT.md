# R21 G1–G4 修复与复验

**CPU 回归 PASS_SCOPED；本轮性能 FAIL_SCOPED；生产/B 保持 BLOCK。**

授权分支：`codex/r21-02-6pro-review-fixes`，基点 `ccd2f0f180211dcb6b6850ccd0b511f99b44556c`。当前候选 SHA256：`fa9ad9b1a4a441f3673fa5e91fff7589241cb4b0b74413c26b701cbdd2d7d4eb`。


## 冻结与重建

| 对象 | SHA256 |
|---|---|
| 原始 f0 基线 | `f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493` |
| ccd2 上一版候选 | `a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea` |
| 当前 entry.ipynb | `fa9ad9b1a4a441f3673fa5e91fff7589241cb4b0b74413c26b701cbdd2d7d4eb` |
| 当前 agent.py | `ec855fa119d48d244ca9b9bc9d04065e7ec839e9a823d288016feb0e29fd06cd` |
| a4dc→当前增量补丁 | `265ede483161fe0bf5f85df03a791f9e7e7b9822227189b8999ec12f81f7a110` |

两次干净构建、真实 f0 副本 git apply、真实 a4dc 副本增量 git apply、篡改基线/补丁/导出物负例均通过。Cell20 的前缀哈希和发出模块哈希自动刷新；完整文件哈希由外部 manifest 绑定，未声称文件能包含自身最终 SHA。只修改 0-based Cell 6/13/19/20 的 source，原 metadata/outputs/其他 cells 保留。

## 实现

G1 在原有完整回执、连续 20FPS 帧、完整表示及两段独立静态基线之后加入 pointer EFFECT。局部/全局阈值按指定公式；动态背景、缺帧、拒收、裁短、微抖保持 UNKNOWN。`score_or_progress_delta=None`。shop UNKNOWN 推进一个点并恢复 work，不加冷却；校准拦截的 unsent 保持索引。

G2 的真实 Coach 请求每次携带当前前十个 `(cx,cy,w,h)` 与可用方向。两个坐标例子明确要求对照画面文字避开 Reset/Credits/Quit。UI 严格层达到三框就返回；不足时才运行宽松层，过滤顶部 HUD、允许一条内线、35 网格去重、总数上限十。实际 42 次 CODE_NONE 的重测与挂载率仍缺真实输入证据。

G3 增加九个指定字符串/set 方法，保持 format/format_map/pow、私有属性、Try/Raise、装饰器、属性写入和间接调用禁项；补充同类 TryStar 禁项。AST 检查不等于进程资源隔离。

G4 完成指定的视图复用、128 槽强引用帧哈希缓存、RGB max3、稀疏 Blob、匹配预筛选、reduce/draft/前帧复用和菜单 Scene guard。第一次完整计时暴露连通域搜索与裁剪归约残余热点。后续在相同热点内加入 content_box RGB max3、ctl_view 的等价众数选择与冗余拷贝消除、按原 seed 顺序重标号的行段/union-find 连通域搜索，以及完整 _decode_rgb 去冗余 RGB 拷贝；对象上限、颜色数量、argmax tie 和每步时钟/历史更新均保留。具体精确对照见 G4 分报告；第一轮失败数据保留。

## CPU 回归

| 组 | PASS |
|---|---|
| rtc-final | 19/19 |
| causal-final | 25/25 |
| identity | 6/6 |
| build-attestation | 9/9 |
| g23-final | 8/8 |
| g4-final | 13/13 |
| admission | 39/39 |
| validator | 45/45 |
| validator-optimized | 45/45 |
| performance-validator | 15/15 |
| performance-validator-optimized | 15/15 |


## 暖态 p95（ms，有 cycle 分支）

本轮严格门：Eyes r4 暖态 p95 <2.0 ms；完整感知 small <10 ms、worst <45 ms；evidence/UI <0.9 ms、crop/view/tracker <18 ms、decode <12 ms。带/不带 cycle 两分支均按预登记检查。两次冻结的 999 ms 毒化样本均被同一真实校验器拒绝，且保持阶段/总和算术一致；这是负例通过，不是性能通过。两次完整原始数据分别保留，不合并或选取较快样本。

| 模式 | 场景 | 完整感知 | Eyes r4 |
|---|---|---:|---:|
| opening_scene | small | 9.597153 | 0.666654 |
| opening_scene | worst | 68.483295 | 0.827081 |
| gameplay_scene_skipped | small | 6.803673 | 0.671791 |
| gameplay_scene_skipped | worst | 54.727452 | 0.906729 |


### 各阶段 p95（不可相加作总 p95）

| 模式 | 场景 | Scene | decode | crop/view/tracker | evidence/UI | state/cycles |
|---|---|---:|---:|---:|---:|---:|
| opening_scene | small | 3.457492 | 0.695466 | 4.732685 | 0.576892 | 0.157272 |
| opening_scene | worst | 14.832405 | 10.516684 | 41.968209 | 0.659133 | 0.214637 |
| gameplay_scene_skipped | small | 0.007862 | 0.846860 | 5.590292 | 0.532036 | 0.144343 |
| gameplay_scene_skipped | worst | 0.009924 | 12.922724 | 41.530435 | 0.760072 | 0.225393 |

这些是 CPU 合成夹具的生产源码调用与测量。官方 SDK 用显式 Action/key-schema surface 代替；模型、Actor/Coach 请求、完整 Controller.call、SDK 交付、真实游戏、生产 Cell20 均不在计时边界。静态 JPEG 复用同一 bytes 对象，属于缓存命中的有利情形，不能外推动态实战耗时。pair/shop 只产提案，未调用 _send，因此这里也不是含活跃 pending 动作归因全路径的实战最坏上界；该机制另有功能回归。

p95 对每条样本内阶段和计算，绝不累加阶段 p95。每个模式/图像有 270 个配对观测（10 cache-cold + 260 warm），每次冻结共 1080 行、2160 分支测量。cold 仅清 UI 与帧哈希缓存，未声称进程或模型冷启动。opening 模式使用真实 SCREEN 菜单提示，持续走实际 Scene 条件；gameplay 模式保留已挂载控制器，Scene 构造次数为零，计时栏仍记录条件判断开销。两分支和冷态全部保留。

## 已观察到的语义差异

用户指定的 reduce/draft/ctl_vnow 重采样不是旧算法的位级替换。G4 的诊断 PASS 表示这些反例已被可靠复现，不能读作“零漂移通过”。

- 320×240 合成图改变 464 个像素时，delta 从 `0.0032430103` 变为 `0.0040032682`，跨过 FROZEN `0.004`。
- 改变 24,600 个像素时，delta 从 `0.2198257148` 变为 `0.2201343626`，跨过 BIG_CHANGE `0.22`。
- 相同 JPEG 端点，缓存复用 motion 为 `0`，draft fallback 可为 `0.0065775616`。
- 两条强度 17、宽一像素的线，旧/新证据表示的 `>16` 变化计数为 `0/160`，位于 G1 全局数量阈值 `134` 的不同侧；这是表示诊断，未冒充 SDK EFFECT 结算。

结构优化另有精确对照：RGB 最大值、Blob 全字段及顺序、匹配 greedy/ties、历史/static 更新均逐项比较。上述采样差异不因结构检查通过而消失。

## 缺证与保留状态

M6 在 CPU 生产者/消费者链条闭合，新增七组并入 causal-final，总计 25/25。原十八组中两处断言按授权行为变更更新：shop UNKNOWN 后先工作；足够大的 pointer 视觉迁移可成为 EFFECT。新正例走真实 `_send → Compiler → EvidenceLedger`，没有注入 synthetic settlement；使用合成 112×80 PNG/回执，裁图采样另由 G4 验证。

M1（官方 SDK/原 59 格 runner）、M2（冻结 68 帧和准入）、M3（142→0 原始轨迹）、M5（生产依赖/实际加载/Cell20）保持 BLOCK/unverified。G4 零语义漂移为已观察 FAIL。没有操作 main、封存资产、GPU、Colab 或 Kaggle。

机器可读状态见 [audit.json](audit.json)、[missing-evidence.json](missing-evidence.json)。当前全部测试见 [inspection/g1g4/final-v2/suite-summary.json](inspection/g1g4/final-v2/suite-summary.json)，全部计时版本见 [performance-attempts.json](inspection/g1g4/performance-attempts.json)。旧 a4dc 完整耗时 small/worst p95 为 17.966688/111.971694 ms，保存在 `inspection/final/full-perception/`；旧 full `<2ms` 仍单独报告，不改写成历史 Eyes-only 门。

## CPU 复现命令

从本目录运行，结果必须写新目录：

```bash
python review-fixes/run_cpu_review.py --out repro-cpu
python review-fixes/benchmark_g1g4.py review-fixes/eyes-r4-fix/entry.ipynb --legacy-verifier frozen-source/eyes-r4/verify_r4.py --out repro-performance
python review-fixes/performance_gate.py repro-performance --output repro-performance/validated.json
```

第一条自动执行全部 CPU 检查，并含两次干净构建。第二条先落盘预登记再采集所有样本，第三条复算并核验源码身份；不达标返回非零。行为测试使用普通 Python（内含断言）；证据校验器分别使用普通模式和 `-O`，其正式门不依赖可优化 assert。

当前冻结输出：`review-fixes/eyes-r4-fix/`。`entry.ipynb.patch` 从原 f0 应用；`from-a4dcf7f5.patch` 从授权父版本应用；旧父版本副本在 `review-fixes/history/a4dcf7f5/`。第一次失败冻结的源码、候选和所有数据分别在 `inspection/g1g4/attempt-1-source/` 与 `inspection/g1g4/final/`，该目录名是历史执行路径，最新选择以 `performance-attempts.json` 的 latest 为准。

## 远端代码与证据提交

代码/证据提交：[e55ab6cccdefc6e6dcf839b780056a976dd98da3](https://github.com/XDE10/generalist-gaming-agent/commit/e55ab6cccdefc6e6dcf839b780056a976dd98da3)。父提交为 `ccd2f0f180211dcb6b6850ccd0b511f99b44556c`。回读 315 个交付文件的 Git blob 身份，范围外 565 个文件保持原值，另有 8 个关键文件内容逐字节回读。详见 [remote-verification.json](remote-verification.json)。后续回执提交仅更新元数据，候选字节不变。
