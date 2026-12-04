# G4 后续结构优化独立只读复核

日期：2026-12-04。复核者：RTC/Controller 子代理。此复核只读源码和作者已有结果，没有执行候选、测试或 CPU 性能计时，也没有修改生产补丁。

## 复核对象与结论

基准为首轮完整计时的 `7eb1343de60e01dd4821012be0acb952125d4c7e0ba094afb7ef199c9b0c0a1a`。该轮正式性能结果仍是 FAIL，见 `final/full-perception/report.json`。本复核不能改变该结果。

已逐行检查三项结构调整：

1. `content_box` 的两处 RGB 最大绝对差替为逐通道 max；生产 RGB 输入的算术、阈值和边界计算不变。
2. `ctl_view` 已为 RGB 时不再调用一次冗余 `convert`；仍以 int16 生成独立数组。4096-bin `bincount.argmax` 与原排序 `unique` 的众数选择同样取最低颜色编码；平均颜色选取与像素 argmax 顺序不变。空采样通过原类 `argmax` ValueError 保留，未将极窄图错误伪装成空背景。
3. 初版整数 BFS 保留原 `list(set(zip(ys.tolist(), xs.tolist())))` seed 顺序；padding 映射与固定八邻居顺序一一对应，最终标签及同面积组件排序不变。

三项版读回 SHA-256：`5643afc5dfa8dad5411babff7a40aa5a86b9b58fcd11debc950337c6c3b89951`。这是审查时的补丁版本，不代替最终候选 manifest。

## 发现并已读回修正的两项边界

- **非 RGB 的 `content_box` 兼容性：** 初稿 max3 对部分 RGBA 输入会忽略第四通道，而旧表达式会在广播时失败。例如全零 3×3 RGBA，旧函数不会返回普通空框。修正将非三通道 mask 留在原表达式，且位于原 ring 早退之后；因此不改变原本先返回的输入。作者新增 RGB、L、RGBA 结果或错误类型与消息对照。实际 Agent 调用前已经转换 RGB，此项是函数输入兼容性修正。
- **并列测试不具有可观察性：** 原像素棋盘在 `2*k` 偶步长采样下只采到一种颜色，不能独立证明 mode tie；同色像素也不能观察首次 argmax 的差别。新增 257×257 图在 k=2 时采出两种颜色各 2048 个，并在非采样位置设置异 RGB、同 L∞ 距的 2×2 block，分别断言最低众数及先 dy 后 dx 的像素选择。源码已读回，断言确实区分这些错误。

## 隔离 RLE 提案

文件：`ctl_blobs_rle_proposal.py`；审查时 SHA-256：`c93e8dda11ef3682f40a86535fbad908e87e2a9dcc05059c690e64a75566f479`。

未发现有效有界输入的结构反例。水平 run 的 start/end 在每行一一配对；相邻行的闭区间扩一格重叠正好对应八连通。空行令上一行范围为空，从而断开不相邻行。一条宽 previous run 可以连接多条 current run：全局 scan 只移过已在当前左侧的旧 run，overlap 临时指针独立推进，不会把合法连接消耗掉。

Union-find root 本身的编号不受保证，但提案随后读取原 tuple seed 顺序，以每个组件首次出现的位置重新编号。该步骤恢复原 BFS 的组件标签优先级，因此面积相同的 stable sort 仍保持原顺序。后续 row-major 像素的计数、颜色、坐标、静态比例及 Blob 构造沿用原代码；没有改 `24` 色、每色 `12` 或总数 `80` 的停止条件。

已只读检查作者隔离结果 `rle-isolated-equivalence.json`：12 组 PASS；其中记录 1080 次全部 Blob 字段及顺序对照，另有 diagonal、row-wrap、hole、snake、宽桥和极窄拓扑。结果明确标注为未认证 prototype 的函数替换，不能当作正式构建候选的性能放行。

## 保留的结论边界

本轮没有加入静态图专用 cache，没有跳过 tracker 更新，也没有将生产工作移出计时窗口；`_objects` 的颜色顺序和限额、`_match` greedy/tie 规则、tracker 时间与历史更新保持不变。作者另补 4.8→5.0→5.2 秒静态阈值对照，检查 `blob.static`、seen/history、t、u_prev、moves 和 ghist，而非只比框数。

上述结论只适用于本轮结构调整。此前 G4 的 reduce/draft/index resampling 仍有已观测的 frozen/scene/视觉变化阈值翻转；本复核不支持“整个 G4 零行为漂移”。局部 profiling、隔离 prototype 与正式完整性能门须分别报告。最终新候选仍需由 root 冻结构建和跑既定正式计时，不得沿用首轮候选的 SHA 或把首轮 FAIL 覆盖。
