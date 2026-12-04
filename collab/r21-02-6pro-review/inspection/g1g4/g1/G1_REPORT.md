# G1：校准后的点击／拖拽视觉转移与商店工作恢复

## 结论与冻结对象

G1 已按用户精确合同实现。新分支能在完整接纳、完整编译表示、连续原始帧、两个独立静态中性窗等既有门条件全部满足时，由真实 `_send → Compiler → EvidenceLedger.begin → be_frame_hashes → EvidenceLedger.observe/_classify` 产生 click、clicks、drag 的 `EFFECT`。这条结果只表示合同规定的、经过中性窗校准的视觉转移；`score_or_progress_delta` 始终是 `None`。它不是游戏得分、任务进展或现实因果干预的证明。

本分支未修改原 `rtc_patch.py`、`causal_patch.py`、正式旧 a4dc notebook、`build_review.py` 或任何性能计时器。根代理负责新的正式构建、完整回归和最终候选哈希。G1 本身只新增严格锚定的 `g1_patch.py`，并扩充已有因果回归脚本。

| 冻结文件 | SHA-256 |
|---|---|
| `review-fixes/patches/g1_patch.py` | `54906ffaa5c6f71a8b1e5ea1fe6a9c19abd9fbc19eb8d76337ea09dcd582c170` |
| `review-fixes/tests/test_causal.py` | `fcbd0735a9d0a027bf5955a49ec2fb2cc575550ef5797a14c29793e53040b82c` |
| 未修改的 `review-fixes/patches/causal_patch.py` | `39218c05c0496fd603a4d147858774c53bf1a5fa4ad7febddec25fc91c406f7e` |
| 旧候选，已另存 `predecessor-a4dc.ipynb` | `a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea` |

在修改前，已完整复读当前 a4dc 的 `EvidenceLedger`、真实 `QwenAgent._send`／`Compiler`、`_be_send`、实际发送绑定和结算消费 helper、pair/shop 两个完整状态机，以及原 18 组回归脚本。

## 生产语义

新增分支位于 `EvidenceLedger._classify` 的方向 tap EFFECT 之后、静态 NO_EFFECT 之前。没有跳过既有的接纳、动作完成、epoch/crop、连续原始帧、完整编译表示、单一操作、两个独立且同持续时间的静态中性窗条件。`background.any()` 仍立即返回 UNKNOWN。

分支直接使用用户要求的 `net_mask = changed & ~background`、局部并集、局部／全局两个阈值的逻辑或：

```python
local_net >= max(8, int(0.03 * local_area)) or net >= max(45, int(0.015 * total_area))
```

命中时 reason 完全保留用户要求的字符串：`calibrated click/drag visual transition above two static neutral windows`。

局部几何约定明确且与 Compiler 的归一化坐标映射一致：中心为 `round(v*(side-1)/999)`；半径为 `ceil(.14*side)`；矩形两端均包含，裁剪到图像边缘，再取布尔并集。112×80 图像的横／纵半径分别为 16、12 像素。重叠的拖拽区域只计数一次。

| 合成目标 | 局部面积 | 局部阈值 | 已检验边界 |
|---|---:|---:|---|
| click/clicks `(500,500)` | 825 | 24 | 23→UNKNOWN；24→EFFECT |
| click `(0,0)` | 221 | 8 | 7→UNKNOWN；8→EFFECT |
| drag `(200,200)→(800,800)` | 1650 | 49 | 48→UNKNOWN；49→EFFECT |
| drag `(400,500)→(600,500)`，区域重叠 | 1400 | 42 | 41→UNKNOWN；42→EFFECT |
| 全图 112×80；所有目标 ROI 外 | 8960 | 全局 134 | 133→UNKNOWN；134→EFFECT |

另有 `(999,999)` 的裁边面积 221、重复相同目标不重复计数、空点集，以及每个固定矩形的逐像素几何断言。预期面积、坐标和变更像素集独立写在测试里，正例没有调用生产 ROI helper 来生成其输入。

商店状态机改变只有两个：`phase == 'shop'` 的结算推进明确排除 `gate == 'unsent'`；其余已结算的 insufficient/rejected/unresolved 与 effect/no_effect 一样恢复 `work_left = burst, phase = 'work'`。只有 NO_EFFECT 设置该精确点击命令的 15 格冷却。UNKNOWN 不新增冷却或负证据。被中性校准 wait 拦截的商店 proposal 未发送，因此保留同一个游标／候选；工作 proposal 被拦截也不会消耗 work_left。`_R4_BE_HELP` 同步说明新语义。

## 真实生产链与负例

新增 7 组后总计 25 组。新增指针阈值组内包含 18 次真实发送及结算，覆盖 native click、sequence clicks、native drag、sequence drag，以及局部和全局阈值上下边界。每条实际编译动作都由同一真实 `Ledger.begin` 绑定 action identity／host seq；每个观测包含合成 PNG 和逐帧 timestamp，调用实际 `be_frame_hashes`，最终经实际 `_classify` 结算。

SDK 时序是显式外部契约 fixture：每个正 duration_ms sequence step 占 `ceil(ms*20/1000)` 原始帧，零时长释放不额外占帧；native 动作为一个四帧决策间隔，sequence 的完整实际时长向四帧格对齐。分类不会提前于完整有限动作的合成完成时刻。该时序不是缺失的官方 SDK 源码或实机测量。

正例没有使用 `synthetic_settlement`。两个真实 pair 路径分别由 target click 与 drag 的实际视觉 EFFECT 产生 `target_success_seq`，实际发出 end 一次，pending 期间不会重复，结算后也不会再次借用该 seq 发 end。另一条完整 pair 路径让一个原始像素每帧在 40／255 间变化：两个决策端点相同、net 为 0，但原始窗动态，因此结果 UNKNOWN，不发 end，并保留先前已证实的负计数。

新门条件反例让同样达到全局阈值的 134 像素变更分别遇到缺中性窗、原始单像素时钟背景、缺帧、真实 receipt 拒绝、编译裁短 clicks、多操作、crop 边界，均保持 UNKNOWN。还保留一个明确标注的“中性窗 metadata 被篡改、却声称静态”的负例，以直接覆盖 `background.any()` 防线；它不是正例证据。场景未变的 UNKNOWN 反例预先设置已确认 bad/cooling/streak，验证不新增也不擦除这些负证据。

商店恢复组的 UNKNOWN 与 rejected 来自真实 `_send` 和真实 Ledger 结算。unresolved 子例只在真实结算后故意篡改结果 command，以验证消费者不借用错误绑定；该输入篡改在 JSON 内明确标注，未当作视觉 EFFECT 正例。

校准拦截组完整走真实状态：两次 work 因缺独立控制窗产生 UNKNOWN，真实 `_calibration_result` 启动两个中性窗。burst=2 时下一步商店 proposal 两次被校准 wait 拦截，之后仍重试同一个商店；burst=3 时剩余一个 work proposal 被两次拦截，work_left 保持 1，之后真正发送工作才降至 0。该组没有手工定位 cycle state，也没有注入 settlement。

## 原 18 组的两处有意预期变更

1. `11_shop_unknown_and_exact_cooldown`：原先 UNKNOWN 后立即轮询下一商店；现在先返回工作命令，实际工作发送完成后才轮询下一商店。原单点 15 格冷却、过期清除的覆盖仍保留。
2. `05_threshold_edges_and_neutral_window_independence`：4032 像素恰为 45% 场景边界，未达到既有 `>45%` 场景重置条件，现在满足新全局视觉阈值，预期 EFFECT。1 像素仍 UNKNOWN，4033 像素仍触发场景边界并 UNKNOWN；过旧、未来、重叠中性窗拒绝断言全部保留。

其余原 16 组覆盖保留。原文件中“局部 click/drag 永远 UNKNOWN”的说明同步改成“阈值以下仍 UNKNOWN；视觉转移不声称进展”。旧 pair 单元消费者测试仍明确标注 synthetic settlement，没有把这类旧测试改称生产者证据。

## 结果、文件和复现

| 对象 | 25 组结果 | 证据 |
|---|---|---|
| 旧 a4dc 按新合同执行 | 18 PASS / 7 FAIL | `before-results.json` |
| G1-only 临时 notebook，SHA `2aa07dea85a63dfa22819d17957e9dc79ee3ed296f5c5702f0e01f28d97b5f77` | 25 PASS / 0 FAIL | `after-results.json` |
| 根代理整合 draft1，SHA `98320dc2c0cd23dee920300c80d558a50f7054b4f4663d4a4ae228e19d60975a` | 25 PASS / 0 FAIL | `integration-results.json` |

旧对象的 7 个失败包括原 18 组中的上述两处授权语义变更，以及缺 ROI helper、真实 pointer EFFECT、真实 pair end、shop 工作恢复、校准拦截不跳商店五个新增缺口。新增完整门条件与单像素时钟负例在旧对象上同样通过。不能把“旧对象 18 PASS”误解为新语义的原 18 组全部通过。

```bash
python review-fixes/tests/test_causal.py inspection/g1g4/g1/predecessor-a4dc.ipynb inspection/g1g4/g1/before-results.json
python review-fixes/tests/test_causal.py inspection/g1g4/g1/candidate-g1.ipynb inspection/g1g4/g1/after-results.json
python review-fixes/tests/test_causal.py inspection/g1g4/integration-draft-1/entry.ipynb inspection/g1g4/g1/integration-results.json
python inspection/g1g4/g1/check_patch_guards.py
python -O inspection/g1g4/g1/check_patch_guards.py
```

G1 构建器的节点 hash 校验和重复应用保护使用显式 `ValueError`，不依赖可被 `-O` 删除的 assert。normal 和 `python -O` 各 5/5：两份独立 apply 一致、三个源节点各自篡改被拒、重复 apply 被拒。保留 `patch-guards-normal.json` 和 `patch-guards-optimized.json`。这是 G1 patch 层验证；完整 notebook 的两次 fresh build、Cell20 prefix/module hash、git apply 和最终对象统一回归由根代理执行。

| 原始结果文件 | SHA-256 |
|---|---|
| `before-results.json` | `77d6fd65f097b234bce31d9f561d6c4e3e13ad7864efe96cf30810b323ea1c07` |
| `after-results.json` | `a1fe93a93e33de736ae9541e5227227135606e5eb018016a44a44b4b2634fd2f` |
| `integration-results.json` | `774270cd8051ab7a907b30237bec90ed11fd88727f99d57b573c60cb52076c2b` |
| `patch-guards-normal.json` | `a8f1ddedbd543a60494be1aa9ee3ee31af80730bbb7caa526d0cd9dc16781a0e` |
| `patch-guards-optimized.json` | `37d2aeb34194d45227d475a4834e99bd84b4025184b6a15c5a29773363408e35` |

## 源位置与范围限制

完整符号图保存在 `source-map.json`，所有行号都是对应 notebook 的 Cell13 源码行号，不能跨 SHA 混用。

| 符号 | 旧 a4dc | G1-only | 整合 draft1 |
|---|---|---|---|
| `EvidenceLedger._classify` | 2584–2631 | 2584–2642 | 2616–2674 |
| `work_and_shop_cycle` | 3346–3396 | 3358–3407 | 3426–3475 |
| `_be_pointer_local_mask` | 不存在 | 3531–3545 | 3599–3613 |
| `_be_send` | 2902–2926 | 2913–2937 | 2978–3002 |
| `pair_interact_cycle` | 3250–3321 | 3262–3333 | 3330–3401 |
| `_r4_bind_sent` | 3477–3493 | 3488–3504 | 3556–3572 |

本次 M6 证明范围限于真实 CPU 生产代码在已声明的合成 SDK／原始帧契约上的闭环。新增精确阈值正例直接向 Ledger 输入 112×80 图像；未把 `_be_observe` 的 crop/resample 路径也算入这些正例，该表示变换路径由 G4 独立等价性／边界回归承担。没有运行模型、GPU、实机、封存资产或游戏帧，没有新增路线／身份分发。性能计时未在本子任务执行。M1/M2/M3/M5 的缺件／未验证状态没有因 G1 改善而取消。

`initial-results.json` 是冻结前测试断言调整的调试输出，不是最终验收证据；最终结果以本报告列出的三个结果文件及根代理最终 fresh-build 回归为准。
