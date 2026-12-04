# [提案] C3：完成边界上的 modal/defeat 交接

[提案] 默认关闭：`GGA_DEFEAT_MODAL_HANDOFF=1`。可单独开启；Eyes关闭时嵌入同一个被动EvidenceLedger，Eyes开启时消费同一个observer，避免重复推进窗口。运行时没有游戏ID/标题/文字路由，没有reload，也不重置600s预算。

[提案] 45%画面跳变仅启动怀疑。触发需六个同epoch、完整、校准的NO_EFFECT窗口，并取得当前画面的fresh Coach `SCREEN_STATE: MODAL/DEFEAT`佐证。UNKNOWN/PLAYING不触发；请求龄最多5s，晚到回复不能刷新龄期，crop与画面再次匹配。六个完整周期不等于六个200ms格。

[提案] 到program_left_s=0边界才卸载旧控制器/会话并发release；只有唯一release回执对齐且held为空，才允许既有StartStep至多3次探测、12格窗口。画面离开原modal则停止；恢复后30格冷却。独立开关不修改Coach推理预算。

[CPU 功能验证] 10项合成负例/边界测试通过，包括活动程序、未完成窗口、UNKNOWN/PLAYING、过期请求、小幅modal消失、错误epoch/crop、释放ACK与held、离开modal后禁止后续探测。没有真实CaveBots复活成绩，未完成600s恢复或误触发率验证。

[提案] 独立源码Diff/Notebook/hash在 `../candidates/final/modal/`。未确认恢复前不晋级；任一正常游戏误重开、没有release ACK就探测、活动程序中途替换、陈旧Coach结果使用或未知证据惩罚立即关闭开关并保留现场。
