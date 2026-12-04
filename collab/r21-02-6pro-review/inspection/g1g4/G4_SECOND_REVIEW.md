# G4 第二版热点修复与结构等价复核

**正式第二版组合候选的 G4 功能对照为 13 组通过、0 组失败；已注册的完整性能计时仍在进行，本文不预判结果。** 第一轮 `7eb1343…` 的完整计时失败保留。指定重采样造成的语义差异仍是 `FAIL_OBSERVED_THRESHOLD_FLIPS_IN_SPECIFIED_RESAMPLING`，本次结构修复没有消除或豁免这些差异。

## 冻结身份与范围

正式组合候选 SHA：`fa9ad9b1a4a441f3673fa5e91fff7589241cb4b0b74413c26b701cbdd2d7d4eb`。root 已完成全套 CPU suite；G4 正式结果 `inspection/g1g4/final-v2/g4-final.json` 为 13/13，通过记录绑定下列同一测试 SHA。局部 prototype 仅保留为开发过程证据。

- G4 patch：`f92ee8542bb4265876b9a4da97aaa333f99b57378989830bc9766e7b0a5517c7`。
- 功能测试：`446794f088f0cc47f2f64c63bca32d42d615a20f8fc3c275f9e16237ddd09a21`。
- 局部未签名 prototype：`1d638343a8c1b049123cd961563299ddf19cd98b296c1e0c1ecc6474754dd271`。它只用于本分审计的函数行为对照，保留的旧 Cell20 不由 CPU loader 执行，不能充当正式候选或放行凭据。
- 对照 baseline：`a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea`。root 已按冻结补丁重新构建并完成完整 suite；同一新身份下的注册计时另行裁决。

本轮只追加四处已有热点的结构优化：`content_box` 的 RGB max3；`ctl_view` 的冗余 RGB copy 与颜色 mode 统计；`ctl_blobs` 的连通分量计算；`QwenAgent._step` 的完整 RGB 解码 helper。不跳跟踪帧、不减颜色或对象、不改阈值、不加新缓存或依赖。`CtlTracker.update` 的静态时钟、时间、历史、seen、u_prev 等状态更新仍逐次执行。

## 原因证据与改动

### 连通分量：从逐格 BFS 改为行段合并

第一轮 worst 局部 cProfile 中，`ctl_blobs` 累计占 20 次实际 crop/view/tracker 调用的 851.275 ms。tuple/set/list 的逐格 BFS 是主要 Python 成本。先试整数格子 BFS，降到 643.772 ms，但仍保留逐格 Python 处理；最终改为 run-length + union-find，局部累计为 474.326 ms。

每一行的连续 true 段分别记为闭区间。相邻行仅当区间在横向扩展一格后重叠才合并，因而保留原 8 邻接；空行断开。一条前行宽段可连接多条后行窄段，扫描指针不会误消耗。union-find 根 ID 仅为中间结果，最终按原 `list(set(zip(ys,xs)))` 中最早遇到的 component 恢复 1..n 标签，再进入原逐像素统计。这一步保持同面积组件的稳定顺序以及 Blob RGB、static、中心和框。

### RGB 归约、mode 与复制

`content_box` 在 RGB 路径复用 max3；非三通道仍执行原 mask 表达式，保留原广播错误或早退行为。小图 20 次局部累计由 93.522 ms 降到 13.269 ms。`ctl_view` 对已是 RGB 的输入直接形成独立 int16 数组，避免先复制一张 RGB 图像；4096 bin 的 `bincount().argmax()` 与原 `unique` 排序后的最低色码并列选择一致。空采样显式保留原 `ValueError`，原 block argmax 的 dy/dx 遍历完全不变。

`_decode_rgb(raw)` 先完整 `image.load()`，再对 RGB 返回已解码图像，对非 RGB 使用原 `convert('RGB')`。不用 draft、缩放或缓存。先 load 再判断 mode，也避免以尚未完成解码的模式作决定；返回前不关闭图像或其缓冲区。局部 worst JPEG 的 20 次旧解码中，`ImagingCore.copy` 累计 **18.979 ms**；新完整 load 路径 **0 次 copy**。总 profile 时长 197.834→145.209 ms 同时包含 JPEG decoder 自身波动，因此不把全部差额归给复制优化。

### 局部 profile 对照

下表每项均为 **20 次调用的累计毫秒**，各自有 32 次暖身。cProfile 有额外开销，且样本顺序分开执行；数字用于归因，不是 p95，不是新的正式配对指标。

| 局部边界 | 第一版 | 整数 BFS 中间版 | 最终 RLE 结构版 |
|---|---:|---:|---:|
| small crop/view/tracker | 185.465 | 84.271 | 87.830 |
| small content_box | 93.522 | 12.013 | 13.269 |
| worst crop/view/tracker | 1227.625 | 918.334 | 759.200 |
| worst ctl_blobs | 851.275 | 643.772 | 474.326 |
| worst ctl_view | 244.914 | 172.385 | 180.660 |

对应原始函数列表和 pstats 保存在 `local-profile-7eb/`、`local-profile-v2/`、`local-profile-rle/`；解码归因保存在 `local-decode-profile.json`。完整来源和 SHA 见同名 JSON 报告。

## 精确功能对照与边界

| 检查 | 数量或范围 | 本轮结果与限制 |
|---|---|---|
| RGB max3 | 70 数值/dtype 组合，另有 NaN/Inf/整数边界 | 精确值与 dtype 相等 |
| 完整解码 | 21 个有效图像，6 个错误输入 | RGB/L/P/RGBA/CMYK；JPEG/PNG；1×1、113×81、321×243；像素、模式、尺寸相等；坏头/坏 payload 同型错误；返回后存储可读 |
| 真实解码调用点 | 实际 Agent.step | 确认只调用一次共享 helper，helper 实际运行，没有替换解码输出 |
| ctl_view / crop | 64 view，6 空采样错误，28 crop | 明确最低 mode 并列、first dy/dx argmax；crop union/full/box/fbox 状态一致 |
| Blob | 1080 精确比较 | 全 13 字段和顺序；同面积、90% static；对角、洞、蛇形、边界、宽段桥接、多种 limit/min_n/dtype |
| 匹配 | 90 track snapshot | 包含 150×80；距离/颜色/面积比/shift 边界；greedy、ties、历史/过期顺序 |
| 连续 Tracker | 12 次动态更新，加 6 次静态时钟样本 | 4.8→5.0→5.2 的 static 翻转、seen、t、u_prev 和历史全部相等 |

其余测试继续覆盖 hash 缓存 128 上限、强引用、同帧冲突、可变 buffer/reset；motion 端点复用更新顺序；opening/menu/active-ctl guard 与真实 StartStep；少量实际 Agent 动作回归。这些 CPU 合成测试不代表所有游戏输入或实机 SDK 的完整证明。完整解码只宣称像素、模式、尺寸及已测错误兼容；图像对象 identity 和 metadata 不作等价声明。

## 保留的语义失败观察

本轮没有调整采样算法或分类阈值，以下第一版反例继续存在：

- 320×240 改变 464 像素：delta **0.0032430103→0.0040032682**，跨越 FROZEN 0.004。
- 改变 24600 像素：delta **0.2198257148→0.2201343626**，跨越 BIG_CHANGE 0.22。固定扫描共有 **11** 个两侧变化样本。
- 相同 1280×720 JPEG 端点：复用 motion **0**，draft fallback **0.0065775616**，跨越 FROZEN。
- 两条强度 17 的单像素竖线：账本表示 `>16` 的变化计数 **0→160**，跨过数量阈值 134。这里只证明分类器输入变化，不冒充实际 SDK 的完整 EFFECT 结算。

诊断测试通过，含义是它成功测出并保留了这些差异。它不能将语义失败变成“零漂移通过”。

## 第一轮失败与后续裁决

第一轮完整计时仍位于 `final/full-perception/`，源代码及测试快照在 `attempt-1-source/`，本轮没有覆盖它们，也没有修改 `G4_REVIEW.md/json`。第一轮记录 1080 配对样本、2160 branch 计时；有 cycles 的 opening small/full 为 **16.015119 ms**，opening worst/full **65.680130 ms**，gameplay worst/full **53.945869 ms**，都高于当时注册目标。worst crop/view/tracker 约 **40.27–40.36 ms**，gameplay worst decode **13.462564 ms**。Eyes 自身阶段通过不能抵消完整路径失败。

新的性能结果绑定上述正式组合候选 SHA、真实 `_decode_rgb` benchmark helper 及重新注册记录；此次计时由 root 负责。本文的局部 profile、未签名 prototype 和功能测试不替代该裁决，也不替代原冻结门、缺失夹具、SDK 或生产闭环。
