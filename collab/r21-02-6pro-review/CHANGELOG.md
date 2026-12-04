# R21-02 独立修复变更清单

新候选 SHA256：`a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea`。

原基线 SHA256：`f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493`。原文件与原始结果保留；本清单不赋予旧包任何新结果。

## Notebook 改动

| Cell | 改动 | 目的 |
|---|---|---|
| 6 | 显式冻结六个 GGA 开关，C3 关闭 | 让实际加载的 RTC/open-tail/eyes-r4/audit 配置一致 |
| 13 | Compiler、开放尾承诺、重发节流、Coach token、AST、CODE_NONE/audit、因果账本与 pair/shop 几何 | 修复可执行反例确认的状态与归因错误 |
| 19 | 外层 Agent.step 使用与内部相同的有限承诺视图 | 避免外层 raw busy 再次阻挡可替换开放尾 |
| 20 | 重算声明哈希；检查运行绑定、模块路径/字节；显式 RuntimeError；把身份通过与 CPU 放行分开 | 消除陈旧 proof 与可优化 assert 带来的错误通过表述 |

其余 cell、metadata、outputs 和 Notebook 非 source 字段保持原值。Notebook 外层保留 CRLF。新序列化文件的完整哈希与原对象分开记录。

## 具体行为修复

1. Compiler 每次清理时长状态；开放尾使用实际发出时长。
2. 只有程序、回执、epoch/crop、真实 tail_start_frame 一致时扣除开放尾；缩短/合并/冲突时保护有限动作。
3. 相同开放 hold 继续节流；完成后的 tap/click/clicks/drag/timed hold 可正确重发。
4. Handoff 只取消旧上下文 Coach，不误取消当前格新 Coach 或 Actor；旧结果不回挂。
5. `clicks` 限整数 1–20；拒绝越界、异常数量/坐标及多余参数。
6. AST 阻止 format 私有属性绕过与不受控调用；正常 controller 正例保留。
7. 两次合格 CODE_NONE 进入真实请求升级；未知分数为 None，可信增长/挂载/菜单/新局正确复位。
8. ControllerAudit 实际落盘区分 not_generated、none、compile_failed、mounted、runtime_failed，不保存原代码或敏感异常值。
9. 提案在真正非 skip 发出后绑定 seq/命令/epoch/crop；work_left 仅真实发送才减。
10. target/drag NO_EFFECT 不走 end；end 只消费当次成功，至多实际发一次；UNKNOWN 继续无罚探索。
11. 商店 UNKNOWN 轮询；匹配 NO_EFFECT 只对精确点冷却 15 格，近邻店铺不被通用 bin 冷却误伤。
12. 漏一决策格只丢 pending，保留同场基线/冷却；冲突回执、bool 帧、裁短动作保持 UNKNOWN。
13. 两次合格缺基线未知后限频/限预算采集两个独立中性窗；一像素时钟保持 UNKNOWN。
14. 方向 EFFECT 要求本动作方向、同 track 与对应局部变化；不能借别处时钟证明效果。
15. UNKNOWN 保留但不增加有效负计数，EFFECT 清零，第六次有证据 NO_EFFECT 才触发专用 handoff；sweep handoff 单列。
16. y-band 使用明确 tagged 选择器；默认几何配对对整体平移保持一致，不再把绝对顶部/中部/底部固定作角色。

## 构建、审核与证据工具

- `build_review.py` 固定原 SHA，只改允许的四个 cell，输出新 Notebook、可应用补丁、逐 cell 源、独立 agent.py 和四模块。
- 对真实 CRLF 原件验证 git apply。实际导出文件逐一回读并做篡改负例，拒绝非空输出目录。
- `source_audit.py` 按 writefile magic 语义编译并绑定字节/顺序；身份路由 tripwire 保留不完备声明。
- `asset_admission.py` 先审核元数据和独立批准绑定，拒绝封存/编码变形/路径逃逸/别名/archive 异常。
- `preflight.py` 保留独立 registration、真实分母、原统计口径与严格阈值；合成 schema 正例不能放行。
- 增加 19 组 RTC、18 组因果、6 组源码/身份、9 组构建、39 组准入与 45 组 schema 检查；它们的范围各自独立。
- 补充完整感知边界单次计时保留全部 540 paired rows；观察到明显超标，不选样本或更改门槛。

## 仍有行为与交付边界

pair/shop 的部分结果消费测试使用明确的 synthetic settlement；真实 click/drag EFFECT 未证明。默认几何规则变化的实际候选质量未由冻结 68 帧验证。AST 仍不是进程资源隔离。官方 SDK、生产依赖、Cell 20 实机运行、正式 59 格和 B 仍未验证。因此交付为 **BLOCK**，完整原因与补件在 AUDIT.md、audit.json 和 missing-evidence.json。
