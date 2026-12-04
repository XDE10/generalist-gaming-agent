# G2/G3 独立实现与验证

## 对象与变动范围

本分工基于上一轮最终候选 `a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea`，按本轮用户明确的 G2/G3 条款修改。源码变换为 `review-fixes/patches/g23_patch.py` 的 `apply(nb)`，应在旧 RTC/causal 补丁之后应用。它使用六个精确 AST 节点哈希锚点，拒绝重复应用或来源漂移。

变动仅在 Cell 13 的 `_be_plan`、`be_ui_candidates`、`_CTL_GENERIC_EXAMPLES`、`BE_HELP`、`_CTL_CONTAINER_CALLS`、`_ctl_call_error`。已静态验证 `_be_observe`、`_be_send`、EvidenceLedger、Controller、QwenAgent、production UI cache 的全部函数及 `_be_after_view` 原字节不变。旧补丁与 builder 未修改。

| 对象 | SHA256 |
|---|---|
| G23 补丁 | `6d2c20f3f1386bb167a3bd46bbc43ffe445a5b3b5987ce7c2675855135daf871` |
| 新回归脚本 | `76530f5b253137d48e55d34fc8a7ad706d5b686208309abbdc44432391b82a4c` |
| 仅 G23 的临时合成候选 | `dd8c0fb7234dc8564b4c8e725d0eab5402bc76ab9e444cbda14aff01d4ad256f` |

临时对象只用于本分工验证，尚未重建 Cell 20/manifest，也不代表 root 最终组合候选。最终组合必须以其自身 SHA 重跑。

## G2：当前 UI 信息到真实请求

`_be_plan` 的真实 `args[2]` 每次都加入 `UI_BUTTONS(0..999)` 与 `UNBLOCKED_DIRS`。前者取本次 host 的前十个六元框，输出 `(cx, cy, x1-x0, y1-y0)`；后者取本次 host 的方向列表。即使没有候选或方向，也显式输出空列表。测试从真实 `Agent.step` 捕获传给 `BackgroundCoach.start` 的请求，而后另查当前 host 刷新、超过十框和空集合，未以替换旧 `_plan_request` 的方式制造通过。

通用示例增加两行明确坐标的 pair/work 调用，使用 `clicks ... 12` 和 `work_burst=4`。提示明确要求根据当前截图文字确认控件、替换示例坐标，避开 Reset/Credits/Quit；没有加入游戏名或身份路由。所有新增示例都经真实 controller compiler 编译。

UI 检测保留生产缓存。38/.35 的严格扫描得到至少三框时立即返回，不运行第二扫描；不足三框时才用 22/.22 补框。严格层保留原来的顶部扫描语义，放宽层排除 `top < int(.12*h)`，最多跨一条内部横线或竖线。输出保持六元坐标，按中心点 35×35 归一化网格去重，最多十框。`BE_HELP` 的数量说明同步为十。

新测试用真实 NumPy 操作外层的只计数代理，确认严格早退只分配一次边缘图、放宽分支恰两次；相同 visual/episode/crop 的 production cache 命中不再扫描，三种 key 漂移分别重新扫描。它证明分支和缓存行为，不是毫秒性能结论。

## G3：有限方法扩展与禁项

方法集合只增加用户要求的 `join/startswith/endswith/strip/split/lower/upper/add/discard`。正例实际通过 `_ctl_advice → Controller.call → Agent.step → Compiler/_send`，产生 `hold ArrowRight+ArrowUp` 的 sequence，而不是只检查方法名存在或编译成功。

原 `Try` 禁止规则漏掉 Python 3.12 的 `TryStar`（`except*`）。这是本轮 G3 发现并补上的同类边界：a4dc 真实 compiler 接纳该负例，新补丁拒绝它。共十九种负例覆盖 format 私有读取、format_map、format builtin、pow builtin/math/operator、单/双下划线属性、Try/Finally/TryStar、Raise、装饰器、属性写/删除和三种间接调用。补丁仍不构成可抢占的 CPU/内存隔离沙箱。

## 同脚本结果

| 子组 | a4dc | 仅 G23 临时对象 |
|---|---|---|
| 真实 Coach 请求、当前 host、十框与空值 | FAIL | PASS |
| 通用明确坐标示例与导航提示 | FAIL | PASS |
| 低对比单/双按钮、1–2 个 strict 框后补框 | FAIL | PASS |
| relaxed 顶部 HUD 排除、22/23 对比边界 | FAIL | PASS |
| strict 至少三框早退、production cache | PASS | PASS |
| 最多一条内部线、35 格去重、十框上限 | FAIL | PASS |
| 九方法与 join 实际动作交付 | FAIL | PASS |
| 十九种禁项及 TryStar | FAIL | PASS |

合计 a4dc **1/8 PASS、7/8 FAIL**；仅 G23 临时对象 **8/8 PASS**。原始结果为同目录 `before.json`、`after.json`，两者记录相同测试脚本哈希。`patch-review.json` 记录精确变动节点、旧补丁顺序应用的一致性、重复应用和变异锚点的拒绝。

首次测试把两条相交内部线同时放入 56 像素宽画布，原投影阈值把整个高度聚成一组，尚未到达边缘配对逻辑。该失败保留在 `before-initial-fixture.json`、`after-initial-fixture.json`；最终测试分别使用横线和更宽画布的竖线，直接检验用户要求的一条内部线配对。没有据此声称检测器可识别任意表格或所有 UI 控件。

## 复现与限制

```bash
python review-fixes/tests/test_g23.py review-fixes/eyes-r4-fix/entry.ipynb inspection/g1g4/g23/before.json
python review-fixes/tests/test_g23.py inspection/g1g4/g23/g23-only.ipynb inspection/g1g4/g23/after.json
```

输入图像、host 方向、SDK surface 与 Coach transport 均为明确的 CPU 合成夹具。测试没有调用模型、GPU、Colab、封存资产或生产 SDK。结论是“当前视觉候选和方向已送入真实请求构造链、控制器合法方法可执行”，**不能据此声称根治历史 42 次 CODE_NONE，也不证明真实挂载率或得分改善**。
