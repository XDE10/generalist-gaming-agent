Archive location: the referenced scratch files are preserved under `diagnostics/c3/` in this delivery. The test source has been adopted byte-for-byte; final same-commit regression receipts are indexed by AUDIT.md.

# C3 G23 追加断言迁移：实际十四候选与 Coach 前十项

## 身份与失败收据边界

C2 冻结提交为 `bc624bae8d2b89e9d848940b32cba49dddd24851`，notebook SHA256 为 `942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c`。C2 全回归保留 28/30 通过、两项 G23 失败的原始收据；失败发生在普通与 `python -O` 的同一个 `generic_examples` 第113行：旧测试仍要求帮助文字 `up to 10 candidate center pairs`，而 C2 已将控制器的真实十四候选能力写为 `up to 14`。C2运行期间源文件无变化，不能修改旧收据为PASS，也不能把这一文字断言冲突描述为已发现的运行时坐标故障。

本次仅提议修改测试，未修改任何生产源码。候选路径为 `c3_g23_candidate/test_g23.py`，SHA256：

```
3015d5ffafd989866feeab81d66b6b61f09ebc2208ec9cc0fc5a230af753a0a1
```

旧测试 SHA256 为 `02182ecf2d8ee1236b0b25de9d45b3f6b87630cdb68742aa6bc213f8edf7455e`。可应用的独立补丁 `c3_g23_test.patch` SHA256 为 `0acad9110f78dbf6b52a9b20a41fe0ea4e58fbaeafdf5bdafbac7b80726285ba`。补丁只针对这个测试文件；C3 正式全套及性能仍须绑定新冻结 Git 身份。

## 为什么不能只将字符串10换成14

原条件只能确认某个字符串出现，不能发现控制器实际截掉四个格心、候选次序改变、Coach错误导出十四项，或Coach中心坐标发生偏移。新的条件将帮助声明绑定到实际像素、生产 observation、实际Controller创建的CtlState，以及真正的Coach请求构造。旧的错误数字属于实现绑定文字，应迁移成当前API语义；其它原断言全部保留，不能为了满足旧文字将运行时十四项能力削减回十项。

### 实际验证链

1. 从已知尺寸生成一张15×15、单像素格线的几何棋盘，调用真实 `be_ui_candidates`，要求恰好十四个合法整数六元组。
2. 用先于检测生成的网格位置求独立cell真值；十四个中心必须位于十四个不同的内部格中，并离实际格心小于0.4个pitch。框线、标题或十四个重复点不能通过。
3. 将同一图通过既有PNG fixture交给真实 `Agent.step`。要求生产 `ctl_vnow` 与已知像素逐字节相同、ledger完整六元组与直接检测逐项相同；不向ledger或候选函数注入预制坐标。
4. 经真实 `_ctl_advice` 编译并挂载一个只执行 `s.mem['ui'] = list(s.ui_buttons)` 的控制器。必须由真正 `Controller.call` 创建的CtlState触发这次记录。要求记录到全部十四中心，数值和顺序完全不变；仅挂载但未调用、或手造一个CtlState替身都不能满足检查。
5. 调用该实例真实的 `_plan_request`。解析唯一的 `UI_BUTTONS(0..999)` 字段，要求恰好十项，逐项等于真实十四框的前十个 `(cx,cy,x1-x0,y1-y0)`，并与控制器记录的前十中心完全相同。
6. 帮助声明必须恰好出现一个 `s.ui_buttons:` 行，并为完整十四候选/0..999声明；实际Coach system prompt必须包含它。构造请求后ledger与控制器的十四项不得被截断或改写。

这是一张确定的达界见证，不伪称穷举所有图像。其它既有G23、16个M2和8个invariant性质继续承担候选上限、低对比、平移、cache及其它输入域义务。此新检查不替代任何200-seed性质，也不新增顶层case分母。

## 可直接写入 CHANGELOG 的逐行迁移表

旧行号绑定C2上述旧测试，新行号绑定候选 `3015d5ff…`。

| C2旧位置 | C3新位置 | 更强语义义务与保留范围 |
|---|---|---|
| 99–112：generic导航指导、两段通用示例、真实编译及0..999常量范围 | 99–112 | **原AST逐项相同。** Reset/Credits/Quit/screenshot提示、pair/shop唯一示例、compile和全部坐标断言不删。 |
| 113：仅要求帮助字符串 `up to 10 candidate center pairs` | 113调用，313–315核验 | 改为执行完整 `generic_candidate_bounds`；帮助中必须存在且仅存在一行完整十四候选/0..999声明。数字不从当前检测返回数反推。 |
| 无 | 316–337 | 独立生成15×15棋盘，真实detector恰好十四合法候选；独立格心oracle要求十四不同内部格，不以空输出、框线或重复候选凑数。 |
| 无 | 338–349 | 实际 `_ctl_advice → Agent.step → ledger → Controller.call/CtlState`；view字节、完整boxes及十四中心/顺序逐项保持。仅用普通控制器mem观察真实公开 `s.ui_buttons`，不覆盖候选或状态。 |
| 原first-ten语义另在 `current_coach_request` 已检查 | 350–356追加真实十四来源检查 | 保留原current_coach_request全部AST；新增真实grid来源 `_plan_request` 的唯一UI字段、精确前十中心/宽高，与CtlState逐项一致。 |
| 无 | 357–359 | 实际system prompt包含已核实声明，且构造Coach请求不能改写或截断原十四候选。 |
| 114：generic case报告 | 114–115、360–364 | 保留原报告字段并增加真实十四格、CtlState、Coach前十项和entry path；仍明确不声称真实模型调用或真实游戏mount rate。 |
| 其余13个原函数及8项 `CASES` | 其余函数、367–376的同一注册 | 函数AST与case注册AST完全相同。G23原八个名字及顺序、原414及完整462命名检查分母不变。 |

原严格路径的 `[34,34]` 比较观测、双foreground raising sentinel、缓存逐字节/工作量、低对比delta22/23、内部线、十框矩形cap、方法allowlist及拒绝用例均不改。新helper仅属于测试，不增加生产感知成本或任何性能豁免。

## 实跑证据与 mutation 拒绝

`c3_g23_candidate/identity.json` 保存AST保留检查及输入身份。`runtime_loader.py`是原文件逐字节副本，SHA256 `21adc4c627f645983e43c248af092ebc7d8e88bffcca1283401b2b43d23df6f1`。Runtime从C2 notebook精确复制后单独运行，不读取或修改C2回归期间的冻结源。

| scratch执行 | 结果 |
|---|---|
| 原八个G23 case，普通Python | 8/8 PASS；见 `c3_g23_candidate/normal.json` |
| 同一八case，`python -O` | 8/8 PASS；见 `c3_g23_candidate/optimized.json` |
| 实际grid→CtlState→Coach见证 | 两模式均14个不同内部格、14个完全一致CtlState中心、精确前10项Coach字段 |

此外对**实际Cell13源码**作四种独立mutation，每次加载独立runtime，仅运行同一个 `generic_examples`，不是给新测试传一个预制失败值：

| 故意损坏的真实源码 | 普通 / -O | 命中的明确断言 |
|---|---|---|
| CtlState把host候选截成前十 | 均拒绝 | `real Controller.call/CtlState must preserve all fourteen centers in order` |
| CtlState将十四候选倒序 | 均拒绝 | 同上，说明长度正确仍不足以过门 |
| `_plan_request`把Coach截取改为前十四 | 均拒绝 | `actual Coach request must keep exactly the first ten centers and extents` |
| `_plan_request`将每个Coach中心x加1 | 均拒绝 | 同上，说明只检查数量不能过门 |

详见 `c3_g23_candidate/mutations-normal.json` 与 `mutations-optimized.json`。四个mutation在两模式共8次都因预定语义断言失败，未把其它异常计为成功拒绝。这些mutation只存在于scratch notebook，生产源码未修改。

此记录证明提议测试会抓住具体运行时合同回归；不包含正式性能采样。C2两项旧断言FAIL收据保留，C3合入后仍应完整运行30套，而不是只以这两个scratch的8/8覆盖原失败。
