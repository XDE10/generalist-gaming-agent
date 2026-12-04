# 公开参照与 PR #18 独立源码审查

审查日：2026-12-04（Asia/Shanghai）。范围：只读取源码/公开页面/原始归档；本轮另执行 4 个 CPU AST 最小诊断，网络连接禁止、模型调用 0、GPU 调用 0、真实游戏局数 0。没有修改仓库、现有 Colab 作业、data/ 或封存游戏。

## 1. 可直接用于主报告的结论

1. **事实：公开 0.388 的原始 Notebook 已取到且字节哈希核对一致。** 镜像 `be7b10e28b7a3ad4dc283537bacaf25913b40908`，文件 299556 bytes，SHA256 `d5b8b899f708291b454aff66dc01412e775e9a6badbd7e085e44a0b909c327fc`。三局通用版 provenance 中记录的 9 个保留代码 cell 哈希也逐一相等。可确认三局参照的原始代码身份；不能由此将 0.388 转成去掉样例路由后的正式成绩。
2. **事实：PR #18 当前 Draft head 是 `bd64619a0206bff35b330f47077058982ddb73c1`，base/main 为 `cc67f172fd3a6ff2b93eef66a0f2708c8d6961c2`，head 分支 `codex/gga-0388-public-coach`。** 当前 PR 相对 base 是 4 个新增文件（LICENSE、README、agent.ipynb、kernel-metadata.json），244 additions。相对真正上游原版，代码仅修改三个 cell：FULL_COMMIT、COACH_THINK 开关、ReceiptAwareQwen/重启包装/影子审计；四个样例路由及 solver code 保持原样。PR body 的早期候选 `fa0d428` 不是当前 head，不能混用。
3. **事实 + 本轮 CPU 诊断：PR #18 的审计当前不能校准成“可归因效果”标签。** Cell20 `ActionEffectAudit.record` 在首个后续观测即清 pending；CPU 合成窗口 effective=4、frame8 无变化、frame12 才显效时，结果只有 frame8 的 `no_clear_visual_change`，后续变化不再归到该动作。它使用全幅 32×32 RGB 差分和历史 neutral intervals 的中位数，没有匹配状态的 no-op、scene/crop 版本、12 帧完整窗口。这是现有只读审计的能力边界，不是已上线错误判分；README 已明确不将视觉变化当作因果或得分效果。保持影子模式。
4. **事实 + 本轮 CPU 诊断：reset 没有证实跨局迟到回复污染，但会遗留全局 Coach 槽占用。** 候选 `_new_game` 取消 running future 失败后丢弃旧会话；CPU 证实旧回复只写旧 convo，新 convo 不变。然而 `BACKGROUND_COACH.current` 是全局单 worker，直到旧请求结束前 `available()==False`，新局/重启后的 Coach 被阻塞。代码 HTTP 超时为主请求 150s，格式回退再 60s；特定 HTTP400/422 还可重试主请求，不能把75s陈旧过滤误当作请求取消期限。现有 GPU 归档没有量出该分支发生频率，先增加 blocked-slot 时长字段。
5. **建议：先修观测、可复现执行与真实推进的对齐，再讨论排序和模型替换。** 三局通用版在 Sigil/Crate 的 controller_active_grids 都为0，得分来自整套 Actor/Coach/启动链，不能归功于动态控制器；Survivor 虽 controller active=2457，但两条旧路径也归一满分，须用原始分、有效输入帧和进度保护上界。

## 2. 主来源、访问缺口与版本

### 2.1 Kaggle 页面

本轮分别打开比赛主页、rules、leaderboard、code、discussion，网页工具都返回“0 readable lines”；原作者 Notebook 打开返回 inaccessible。未观察到实际登录页，准确缺口是“正文抓取不可读”，不能断言用户尚未登录。

- https://www.kaggle.com/competitions/generalist-gaming-agent
- https://www.kaggle.com/competitions/generalist-gaming-agent/rules
- https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard
- https://www.kaggle.com/competitions/generalist-gaming-agent/code
- https://www.kaggle.com/competitions/generalist-gaming-agent/discussion
- https://www.kaggle.com/code/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor

可读取的一手组织者材料：

- https://generalistgaming.org/faq/ ：10分钟/游戏，32游戏平均，归一化0到1并封顶；4公开练习、28隐藏；单GPU离线运行；记忆可跨游戏保留。
- https://generalistgaming.org/benchmark/ ：截图+公开描述，键鼠输入，实时不停，32局。
- https://generalistgaming.org/competition/ ：单GPU离线、32局、完整规则另指 Kaggle。

**未知/须补：**完整比赛规则、当前Kaggle排行榜、公开/私有排行榜具体拆分及外部资产许可条件，不能用组织者概览代替正式规则正文。上游 Notebook markdown 自述公共16局含4样例，最终私榜无样例；这属于作者说明，本轮未由Kaggle规则正文独立复核。没有使用第三方排行榜或检索摘要推导任何隐藏实现。

### 2.2 固定源码链接

- 上游 Notebook：[be7b10e 原版](https://github.com/XDE10/generalist-gaming-agent/blob/be7b10e28b7a3ad4dc283537bacaf25913b40908/references/gga-0388-stateful-coach/gga-0-388-stateful-thinking-coach-fast-actor.ipynb)。文件为单行 JSON；下文引用 **0基 Cell 编号与该 Cell 内源码行号**，不伪造 GitHub 多行定位。
- 上游许可：[LICENSE](https://github.com/XDE10/generalist-gaming-agent/blob/be7b10e28b7a3ad4dc283537bacaf25913b40908/references/gga-0388-stateful-coach/LICENSE#L1-L202) 与 [README](https://github.com/XDE10/generalist-gaming-agent/blob/be7b10e28b7a3ad4dc283537bacaf25913b40908/references/gga-0388-stateful-coach/README.md#L1-L10)。镜像携带 Apache-2.0 以及作者/组件署名；原 Kaggle 许可字段目前不可读，权重许可需单独核对，不能由 Notebook LICENSE 外推。
- 上游配置：[kernel-metadata.json](https://github.com/XDE10/generalist-gaming-agent/blob/be7b10e28b7a3ad4dc283537bacaf25913b40908/references/gga-0388-stateful-coach/kernel-metadata.json#L1-L27)。Qwen autoround 与 albucino drafter 挂载、Pennyroyal2.5.3、SM120 cache、RTX PRO6000、internet=false；Docker SHA `9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435`。
- 当前候选：[bd64619 agent.ipynb](https://github.com/XDE10/generalist-gaming-agent/blob/bd64619a0206bff35b330f47077058982ddb73c1/references/gga-0388-stateful-coach/agent.ipynb)；[README](https://github.com/XDE10/generalist-gaming-agent/blob/bd64619a0206bff35b330f47077058982ddb73c1/references/gga-0388-stateful-coach/README.md#L1-L14)。
- 通用版排除路由：[c85e6d prepare](https://github.com/XDE10/generalist-gaming-agent/blob/c85e6d246b0c77b876ef3b5af792d6d982c8abcc/collab/reports/r19-public-reference/prepare_r19_public_reference.py)；[provenance](https://github.com/XDE10/generalist-gaming-agent/blob/c85e6d246b0c77b876ef3b5af792d6d982c8abcc/collab/reports/r19-public-reference/public-reference-provenance.json)；[汇总](https://github.com/XDE10/generalist-gaming-agent/blob/a4cd22fa2111c284f9a820cafe780e98a607f6d9/collab/reports/r19-public-reference/PAIRED_RESULTS.md)。

### 2.3 运行证据边界

三局通用版 prepare 文件直接取原版 cells[:20]，只把 cell6 FULL_COMMIT=False 改True，原代码 cells8/10/13–19哈希不变，删除 cells20–33（含4样例路由和最终官方serve），另加Forge诊断驱动；显式拒绝 `from solvers`/`import solvers`，观察 info 删除 game_id/title/genre。它是独立开发驱动，不能将运行身份写为 PR #18 当前候选。

PR #18 body 自报六项回执测试、三项重启测试、两项思考开关测试，最后审计7/7、回归5/5、官方启动集成通过；这些测试脚本/输出未进入当前PR diff，本轮只将其列为作者报告，不算本轮重跑。新 G4 是否存在由主审最后时点复核；缺失时不得用三局旧归档代填。

## 3. 公开通用链逐项复原

|机制|源码/默认值|可确认运行范围|独立移植/消融建议|
|---|---|---|---|
|启动探测|上游Cell19 Agent(TwoTierAgent)，开局15s自由探测；候选Cell20 L221–255，在reload/relaunch后重置相对启动时钟|三局首non-skip都为12；无首个真实推进帧|独立保留说明文字/像素生成候选，严禁搬4个ID/brief路由；启动成功率、误重启、有效actor秒数单变量|
|Actor|Cell10 backend timing ACT_SECONDS=.25、56tokens、15s HTTP；Cell13 QwenAgent每次最新裁剪图+教练notes+最近4输入+no-op警告|Sigil/Crate通用非skip683/736，controller active0|先对齐receipt和场景的历史，再测试Actor空答fallback；不要把更多non-skip作为得分替代|
|Coach|默认每15s，controller运行每6s；frozen/大变动/loop时最小6s；全局单请求线程；陈旧阈值75s|原版代码及运行身份确证；没有独立gain消融|仅改触发/预算时保留prompt、模型、控制器；记录request→reply→accept→dispatch全链|
|有状态记忆|64k context；44k后trim保留3轮，早期图删除；journal8轮、4000字、每字段400字符|代码存在；3局整套运行|有状态/无状态同token预算；以来源留出评估，不能从整套分数归因|
|视觉上下文|Actor单当前图，Coach约8s/3s/now；已对话时最近2图，加scene前图与CHANGES；全套当前crop坐标，1024side、最小448放大|源码已见；动态差分不是teacher标签|按crop签名和viewversion记录；视觉上下文单变量，保留输入节奏|
|编程控制器|Cell13 ctl_compile AST限制、最多3000字符/20000执行行、call>.12s失败；256side blobs；s.mem持久；每0.2s运行；3次错误停；8次静止停；75s未renew停|Survivor active2457；Sigil/Crate为0|独立测试控制器enable；低分两局的整套优势不能解释为控制器收益|
|输入编译/节奏|0–999→crop像素映射；sequence带尾release；短程序最长5s目标；commit保护最多1.5s；末尾open hold1.6s，同命令1s重发|receipt有non-skip统计，缺逐段实际hold覆盖|按计划/回执/实际held三时间轴；高频skip区分hold执行与真空闲|
|失败恢复|序列连续拒绝3次后单工具；新场景/拒绝/静止/错误/DONE退回Actor；后端最多重启2次；empty Actor可重放最近“画面变动”程序|代码存在；高分保护尚需独立AB|回执筛选独立开关，保留旧行为比较；可见背景不准使唯一动作被永久降权|
|并发预算|SGLang MAXREQ=2、CUDAgraph batch2、MAMBA_CACHE16；Coach单worker，Actor前台；memory0.94|metadata/runtime身份存在；吞吐需取运行日志|先测actor等待/blocked-coach/占槽成本，不增并发掩盖断点|

**原版文档与代码不一致处：**markdown写12s旧Coach回复丢弃，实际执行常量75s；审查以代码为准。原版 `_brief` 会带title/genre若存在，但三局诊断驱动明确剥离这些字段。原版和候选代码都在启动时 `random.seed(0); np.random.seed(0)`；Python RNG并未逐game/seed重建，Coach抽样温度0.6且未带请求seed。因此固定浏览器seed不能单独保证模型/控制器轨迹可重放，检查点需冻结已发生输入前缀并保存全部随机源状态。

## 4. PR #18 调用链与证伪矩阵

固定源为上述 bd64619 Notebook。候选Cell14与上游Cell13逐字相同；候选Cell11对应上游Cell10；候选Cell20是新增包装。行号均指解包后cell源码。

|节点/位置|事实或风险及触发|最小验收与状态|
|---|---|---|
|入口Cell34 `GGAInferenceServer().run` →Cell32 Dispatch →Cell20启动Agent → ReceiptAwareQwen|四样例走专用solver，其余通用。三局参照绕过Dispatch|保存入口cell hash、generic-route标志；三局参照排路由有源码证据，PR18默认仍带样例路由|
|Cell20 L204–231 restart|官方drop reload/relaunch 或 elapsed回退时重置控制器、启动菜单、模型会话|候选已修reset；应做running/queued/done Future三状态和同description连续局测试|
|Cell20 L5–12 cancel + Cell14 L1326–1339 BackgroundCoach|cancel不终止running线程；global current继续占唯一教练槽；旧会话被丢弃|本轮阻塞stub实证slot busy，新convo未污染；实局频率未知。禁止仅设current=None再开无限线程|
|Cell14 L1519–1530 pending验收|old.reply≤75s才read_advice；75s不是HTTP取消；旧future抛错只打印200字，随后清空|记录reason/latency/generation/expired_tokens；独立故障注入，不能把空advices等同无模型价值|
|Cell20 L14–38 receipt|要求source≤received≤effective≤obs且source<effective、tool一致；accepted/refused/interrupted/unknown|正常单调帧下重放同receipt已被拒绝（本轮CPU）；没有证实重复派发。仍需episode+request+canonical action hash，错误/缺ID保持unknown|
|Cell14 L1471–1480 run_entry/next_entry|每次“下一观测即生效”的假设推动entry；Cell20只是筛receipt，并未把实际effective_frame用于run_entry推进|需要官方时钟偏移/漏观测/slowActor回执序列测试；现有CPU不足以宣称GPU真实归因已正确|
|Cell20 L55–63 retry/noop|仅accepted可进no-effect/repeat；但“有效”仍是全幅变化阈值，未要求对照|背景周期动画+无作用点击→不得进入可归因正例；延迟唯一有效动作+前4帧静止→不得永久no-op|
|Cell14 L1797–1847 controller交接|stop仅改变内部on/ctl状态；这段未显式释放host已持有输入；随后的Actor可阻塞|必须查真实held/program_left_s和尾release，不可认定发生卡键；测试DONE、scene、error后最终release且不无故切断必要长动作|
|Cell20 L144–169 audit|全幅32×32；第一次后续观测结束窗口；frame-start>16或overlap归unobservable；缺matched-noop与scene/crop字段|本轮延迟effect复现；第一步只做影子schema/12帧分段采样，不反馈策略|
|Cell20 L112–117/190–193 flush|64决策累计快照，前24个样本截断，终点依runner显式flush|取每run/episode最后快照，严禁跨行累加counts；需要unique run/episode ID、final_flush、pending尾样unknown|
|Cell20 L210–219 audit异常|保持原action，但只print异常类型并置audit None|将审计disable原因写独立status/manifest，保证末尾知道coverage不完整，不把“无审计事件”解释为无效果|

## 5. 本轮 CPU 反例与复现

文件 `pr18_offline_probes.py` 仅从 bd64619 原 notebook AST 选取类定义，编译到隔离命名空间，模型和网络全无；环境 numpy2.3.5/Pillow13.0.0。命令 `python pr18_offline_probes.py`，输出 `pr18_offline_probe_results.json`。

- 延迟效果：effective4，frame8 delta0，frame12才可见；pending已于8清空，记录 `no_clear_visual_change:1`、effect0。
- 无关背景闪烁：匹配receipt后全屏亮度变化产生 `visual_change_above_baseline:1`。只证明视觉探测器响应，与README中“不能独立证明因果”一致，不将这个合成样本冒充人类标注。
- reset：running future.cancelled false，新局global slot继续busy；放行旧worker后旧convo收到旧reply而新convo仍空。不能把此风险写成已证实跨局回复覆写。
- 重复receipt：单调帧0/4/8，旧receipt第二次返回时只记录unknown，accepted_non_skip合计1；因此不报现有源码存在该最简单重复消费漏洞。

## 6. 可拆分的最小 diff 草案（未应用）

### D1：审计身份、未知与累计快照——只读，先做

改候选 Cell20/后续应抽到独立 `action_effect_audit.py`，保留 `record(obs, action)` 旧调用与默认off。下列是最小起点，不声称完成12帧重放：

```diff
@@ ActionEffectAudit.__init__
+        self.schema_version = 2
+        self.last_flushed_steps = -1
@@ ActionEffectAudit.flush
-        if self.steps:
+        if self.steps and self.steps != self.last_flushed_steps:
             row = dict(episode=self.episode, steps=self.steps, counts=self.counts,
                        neutral_intervals=len(self.idle), samples=self.samples)
+            row.update(schema_version=self.schema_version, cumulative=True,
+                       ranking_eligible=False, causal_label='INSUFFICIENT_EVIDENCE')
             with open(self.path, 'a', encoding='utf-8') as file:
                 file.write(json.dumps(row) + '\n')
+            self.last_flushed_steps = self.steps
@@ ActionEffectAudit._reset
+        self.last_flushed_steps = -1
```

验收：0/64/terminal连续flush不重复末行；新episode仍可写；旧reader忽略新增字段；audit on/off返回Action及官方receipt完全相同；异常时仍有manifest审计disabled记录。此草案不改变视觉阈值，不能晋级成效果模型。

### D2：12帧事件窗口与matched no-op采集——独立提交

把pending由tuple换为带 `source_hash/source_family/episode_id/request_id/action_hash/effective_frame/scene_signature/crop_box/viewport/coverage/frames` 的记录。留 t0,t+4,t+8,t+12 四帧，直到t+12或场景/覆盖失效才结窗；每条失效写确切reason，未送达/未看到/迟到效果各分开。固定前缀或完整snapshot重放，≤4合法候选+等长no-op，2次重复有分歧第3次，再有分歧unknown；回执去重后才能关联动作。teacher内部进度不写入学生输入。只读实时审计与反事实采集器分文件，不强制在线暂停游戏来补no-op。

验收：上述延迟反例可保留frame12；纯背景在候选与匹配no-op均出现时不算 attributable；crop/scene变化及时unknown；动作覆盖被另一输入打断及时unknown；two-repeat分歧执行第三次并保留全部证据；检索单位按source_family而非帧随机分组。

另附 `pr18_shadow_window_draft.patch`，是针对解包后 Cell20 的最小窗口草案，**未应用、未宣称可直接对单行ipynb做git apply**。草案把pending保留到12帧，记录0/4/8/12，终点/覆盖/上下文缺失单列unknown；`causal_label`始终INSUFFICIENT_EVIDENCE、`ranking_eligible=False`。必须由正式collector填入源于公开观察的稳定scene/crop/viewport上下文，旧调用不提供上下文时保守unknown。它尚不能替代匹配no-op的独立反事实采集，也不能提供人类真值。

### D3：Coach失效请求资源归还——先诊断，后独立修复

增加 request_generation、episode_id、request_wall_deadline、submitted/started/cancelled/finished时间和 `coach_slot_blocked_ms`。reset只使旧代结果失效；运行中的请求要由受支持服务取消接口或统一客户端截止时间终止，不靠Future.cancel。禁止把pool扩为无界或仅清current以掩盖旧计算。把剩余episode预算贯穿 `_plan_request → generate → _converse/_think_plan → HTTP`，在fallback前再次检查deadline；新局Actor始终可行动。具体timeout需先取真实p95/p99请求时长设定，不能把75s过滤直接换成某个拍脑袋HTTP阈值。

验收：running/queued/done Future各2轮reset；旧结果不写新局；MAXREQ/总活跃请求不增加；新局可用actor秒数无退化；slot释放延迟有上界；30次故障注入0泄漏；再跑600s单变量配对。

## 7. 晋级门槛（建议，不是已有结果）

- 高分保护：选≥3来源、3seed、每seed2重复且baseline归一≥0.95的局；候选每对归一下降不超过0.02，原始分比例中位数≥0.98，任何稳定复现的原始分下降>5%立即回滚本改动。Survivor等已封顶局必须同时报告raw/进度，归一同1不算保护通过。
- 低分破零：至少2独立来源、3seed、2重复；baseline0的局中至少2/3seed出现两次一致的可验证正进度和正分；首个有效推进≤120s；只增加accepted动作、背景变化或自动生存得分不得算破零机制成功。
- 排序资格：每同状态checkpoint至少2合法候选具有重复且不同的真实效果；独立source-family开发留出胜稳定排序baseline；召回目标≥95%、背景误报≤20%，召回<88%或误报>20%硬阻断策略接入；支持数不足保影子。12帧未出现效果不能永久排除可能唯一有效的准备动作/延迟动作；unknown不做负标签。排序仅soft bounded penalty+独立开关+原策略回退。
- 600s是开发配对：同源码/seed/viewport/时长/模型权重及推理设置/样例路由状态、交换AB顺序，保全部失败。正式计分另需用户授权、完整规则可复核、冷启动离线包/资源验收和新候选归档；本次源审与CPU诊断不构成正式计分就绪证据。

## 8. 与盲标校准的接口约束

PR18的有状态审计是Cell20 `ActionEffectAudit`，不是Cell14 `AuditTracker`。原始特征为0–255全幅32×32 RGB差分，阈值max(1,2×历史neutral差分中位数)，并依赖先前至少2个neutral interval及receipt/held/program上下文。单帧delta>=0.002分类器没有这些状态与时间对齐信息，不能直接宣称与PR18是同schema AUC/recall对照；缺前史的样本应记“PR18不可评估”。

如果背景负例由delta≤0.001先筛选，再用delta≥0.002的基线评估，FPR=0由筛选不相交直接保证。应按独立人工/来源teacher标签选择纯背景，保留幅度范围、突变和周期样本；否则不能用该FPR通过20%上线门槛。任何模型辅助标签须单独标识，不能充当人类盲审标签。本子审查没有打开blind/或review-key，避免干扰独立盲标顺序。


本轮AST反例直接主来源：[PR18四个CPU探针](./pr18_offline_probe_results.json)、[新目录离线复现凭证](./package-validation.json)。
