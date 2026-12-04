# Commit 2: Borrowed Eyes candidate

`[提案]` 默认关闭：`GGA_BORROWED_EYES_CTL=1` 才启用。以 restart-only 基线
`collab/reports/r20-rush-0400/entry.ipynb` 为输入，不需要 RTC 或 defeat 开关。
候选只改通用屏幕状态、控制器接口、完整动作证据和交接；没有游戏ID路由、训练或模型替换。

## 构建与复现

```bash
python ../build_candidate.py --base /path/to/restart-only/entry.ipynb --out /path/to/new/candidate --factors eyes
python test_evidence.py
python test_notebook.py /path/to/restart-only/entry.ipynb /path/to/official-sdk cpu-final.json --skip-benchmark
python profile_cpu.py /path/to/new/profile.json
```

输入基线 SHA256：`7e021ad14989fd289f04fe711fe56a7243ed143cdbee74aa9adcf330351fea99`。
`build.apply_to_cells(nb)` 是供三开关组合器调用的函数；匹配锚点不唯一时直接失败。
[提案] 完整交付候选及权威哈希见 `../candidates/final/eyes/manifest.json`，同目录有自包含Notebook、agent.py与精确代码Diff。
`source-index.json` / `cpu-notebook-results-ui-centers-cloud.json` 保留子任务原始源码与接口验证身份。
`build.py` 的 apply_to_cells 是底层变换；完整打包统一用上面的 build_candidate.py 更新Cell20完整性元数据。
原始 entry-ui-centers.ipynb 哈希只描述子任务的低层构建，不代替最终打包候选。

## 验证与停止标准

`[CPU 功能验证]` 17 项证据/状态回归通过；实际 Notebook 的 8 项 AST/官方 schema/API
功能检查通过。最终8项均为功能检查，包括新增中心二元组解包和范围检查；早期 JSON 的8项则是7项功能加计时采样，不能与最终口径混用，更不是 `<2ms` 性能门通过。
两臂各20张合成静态帧的 dry-run smoke 通过。全部检查没有模型请求和真实游戏得分。

`[CPU 功能验证]` **性能门阻塞**。首次仅提取/UI p95=4.352ms；v2 加4张JPEG哈希后
p50=1.348ms、p95=2.881ms。随后完整 profile 包括 ledger：button/completed p95=4.056ms，
dense/completed p95=4.983ms。等价向量化/相同JPEG哈希复用后的同机复测仍有明显时延波动，
分别为15.244ms、8.680ms，故未宣称稳定提速或通过2ms。原有图像解码/对象tracker还未计入这些
新增开销。已保留全部版本原始结果，停止继续选择更好的一次计时。

`[提案]` 晋级条件：固定 G4 CPU 环境后重新测新增完整状态路径 p95<2ms，并完成600秒
同种子控制器生成和真实分数配对；在此之前仅允许合并默认关闭的实验候选。若误标未知状态、
出现定时程序被截断、宏越过未收到ACK的步骤、输入未释放或旧Coach污染，立即回退。
即使功能通过，生成率/游戏分/正式榜分仍保持空位。

## 为什么最终 NO_EFFECT 更保守

完整20FPS窗口的每帧原始JPEG哈希必须存在且全程一致；还需两段同场景、同crop、同长度、
不重叠且最近30格内的全静态 no-op 背景。动态背景mask不能盖掉动作发生在同ROI的变化。
哈希冲突、缺帧、中途改变后回原图均为 INSUFFICIENT_EVIDENCE。
`score_or_progress_delta=null` 保留隐藏进度未知；此标签只是净可观测状态未变。
每条结果附 `frame_coverage`，用以报告可判定覆盖率。

## GPU批测返回后的静态检查

```bash
python dryrun.py --manifest /path/to/batch-manifest.json --results /path/to/results.jsonl \
  --baseline /path/to/restart-only/entry.ipynb --sdk /path/to/official-sdk --out /path/to/dryrun.json
```

`[CPU 功能验证]` 它实际运行 `ctl_compile → Controller.call → parse_program → Compiler → validate`。
只读取snapshot包内受SHA绑定的20个5Hz决策状态。新控制器动作从未在这些旧帧环境里执行，所以不复用旧
`last_action` 或背景标注来给新动作归因，不推进新宏的ACK游标，不生成NO_EFFECT惩罚。
输出 `static_api_compatible_rate`、弃权、编译/运行异常、合法非skip动作；没有“有效得分控制率”。
`dryrun-fixture/` 的回复与图片都是明确的合成CPU用例，不能算模型控制器合成率。

`[CPU 功能验证]` 每个控制器在独立子进程运行，默认30秒总墙钟限额，包含模块加载与20帧预处理；
超时强制终止并记录 `CPU_PREPROCESS_OR_CONTROLLER_TIMEOUT`，不记作编译异常或 `CODE: none`。
Python行计数守卫无法终止某些native长运算，故硬限不能只依赖 `Controller.call` 自身。

最终功能验证在云端 CPU 对精确 SHA 匹配基线完成，避免干扰 Windows 上的59格双臂：
`cpu-evidence-final-cloud.log` 17/17，`cpu-notebook-results-ui-centers-cloud.json` 8/8。
新增 native factorial 合成控制器在3秒上限的3.012秒后被回收，结果单独保存在
`cpu-dryrun-timeout-bounded-cloud.json`；它只验证静态 dry-run 子进程回收，不是 GGA 在线控制器的硬超时证明。

`[提案]` 对外 `s.ui_buttons` 精确返回 `(x,y)` 中心二元组（0..999）；
宿主内部继续保留六元候选框供检测/冷却使用。此次接口修正未修改 evidence.py，也未重跑性能。

[CPU 功能验证] 整合后的最终候选在Windows再次通过17项ledger、8项实际API与8个组合检查；见 `../cpu/final-validation.json`。`dryrun-fixture-windows/` 和 `cpu-dryrun-timeout-windows.json` 是本机静态子进程复核，不是GPU模型合成率或在线得分。最终二元接口修订后未重新测性能，仍无最终SHA的p95<2ms通过凭证。
