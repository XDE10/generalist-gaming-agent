# [提案] C1：RTC 尾部预取与请求生命周期

[提案] 默认关闭：`GGA_RTC_PREFETCH=1` 才启用。从固定 restart-only Notebook 独立构建，运行时不依赖 Eyes 或 Modal。实际插入代码见 `rtc_runtime.py` / `apply_rtc.py`；独立 Notebook、agent.py、精确运行 cell diff 与哈希在 `../candidates/final/rtc/`。

[提案] `0<program_left_s<=.35` 时用当前不可变截图和剩余程序快照发起一个后台请求，原程序继续执行。新后缀只能在原程序耗尽后应用；scene/crop、输入所有权、drop、1.2s龄期不符则丢弃。健康控制器产出的合法非skip保持优先，旧Actor请求失效。`COACH_THINK`、模型与sampling保持原值。

[CPU 功能验证] 6项队列/真实TCP取消测试通过。`Future.cancel()`不假定能停止运行线程，取消后仍保留槽位直到线程退出。owned socket会关闭，但服务端scheduler abort未证实；`X-Request-Id`仅跟踪，不假定等于SGLang rid。

[CPU 功能验证] 最终Windows59格350ms固定延迟注入：130ms对照和RTC均为漏格27/59、非skip14/59。RTC请求15次、尾部预取14、应用11、过期3。数值硬门 `<=12` 与 `>=28` **失败**；无GPU得分。原始trace、逐格CSV/图及计时分项在 `../cpu/final-350ms/`；更早失败配对也保留。

[提案] `.35s`阈值在200ms轮询下可能只剩`.2s`才命中，无法保证覆盖350ms请求。一个程序可覆盖多格，不能通过重复提交既有动作提高非skip计数。CPU主路径自身仍常超过200ms，后续热路径优化应另成单变量，不混入本次结果。

[提案] 停止标准：数值门未过不晋级600s；活动程序被替换、跨epoch/crop回复挂载、已消费前缀重播、客户端线程/请求堆积任何一项发生即回退开关。将本候选写入默认关闭的审计分支不表示达到上线或正式提交门。
