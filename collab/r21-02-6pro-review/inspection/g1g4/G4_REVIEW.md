# G4 源码优化与等价边界复核

**结构优化回归通过；“零行为语义漂移”不成立。** 指定的 reduce/draft/索引重采样产生了可复现的 FROZEN、BIG_CHANGE 和账本视觉 mask 阈值变化。性能目标需由 root 的唯一预注册完整计时裁决，本分审计没有执行完整配对计时或微基准。

最终组合候选：`7eb1343de60e01dd4821012be0acb952125d4c7e0ba094afb7ef199c9b0c0a1a`。比较对象是原 `a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea`。G4 patch SHA：`0775d714bc5f418243bcf10b115ad264253e55c64447e47a84cdb2bd736d0fb7`；测试 SHA：`644f04821e87a5c4abbd66c3eafc48c05581394d10532bce6b29e59d95e0882e`。

## 实现与准确覆盖范围

- `_be_observe` 使用当前裁剪后的 `ctl_vnow`，以中心索引采样到112×80；没有该view时，旧PIL crop/reduce/bilinear路径保持原样。几何crop身份不变，表示本身不是旧像素的近似等价证明。
- `be_frame_hashes` 为不可变bytes增加128项LRU缓存，记录强引用并检查对象identity，保留同帧冲突与120帧窗口语义；bytearray等可变buffer每次重hash。新局与不保留场景的Ledger reset清空缓存。
- `_rgb_abs_max` 在指定RGB热点替换慢归约。输入dtype的原始整数溢出和NaN行为均保留；没有改因果分类阈值。
- `ctl_blobs` 仅对前景像素统计，不再为每种颜色展开整张标签图或tile坐标；保留旧cell标签、set插入顺序及同大小Blob的排序。
- `_match` 只向量化候选拒绝，仍对存活候选使用原标量条件和`math.hypot`，保留距离/track/object索引并列顺序及原greedy匹配。
- `_small` 先reduce再灰度缩放；Pillow不支持直接reduce的P/1模式先转L作为兼容fallback。`_small_jpeg` 使用draft；`_small_motion` 在选择两个端点后更新`_prev_obs_bytes`，`prev_small`仍由原_step在日志归因后更新，新局清空。
- `Agent._needs_menu_scene` 是真实入口和benchmark共享的guard；尚未记录opening时仍识别。之后仅opening时间窗内或Coach菜单提示、且没有active controller时构造Scene；否则clear on_menu。原StartStep候选、等待、commit保护与证据失效调用保留。

## 精确结构对照

最终组合候选上的`test_g4.py`为10组通过、0组失败。其含义由每组scope限定：

| 检查 | 对照数量 | 核验内容 |
|---|---:|---|
| RGB max3 | 70 | 数值、dtype、非连续array；另测NaN/Inf及有符号abs边界 |
| sparse Blob | 870 | 输出顺序、center、bbox、n、RGB、static逐字段相等；4个同大小组件与90%static阈值 |
| greedy matching | 90 | 包含明确150×80最大规模、ratio/颜色48/距离120/shift阈值、ties、历史和过期顺序 |
| 连续Tracker | 12步 | 同输入view下track/history、静态mask、scene shift一致 |

其余组覆盖缓存强引用/128上限/冲突/可变buffer/reset、PIL fallback、motion端点复用与更新顺序、opening边界、Coach菜单/active ctl/真实StartStep，以及少量实际Agent.step动作轨迹。它们不是所有输入上的完整语义证明。

## 非等价的独立可证伪例

所有图像均为新造合成数据，不涉及封存资产。

1. 320×240图像改变464个像素：原delta为 **0.0032430103**，新delta为 **0.0040032682**，跨过`FROZEN_EPS=0.004`。
2. 同尺寸改变24600个像素：原delta为 **0.2198257148**，新delta为 **0.2201343626**，跨过`BIG_CHANGE=0.22`。本组预定扫描共记录11个阈值两侧变化样本。
3. 相同1280×720 JPEG端点，缓存复用路径motion=**0**，draft fallback路径motion=**0.0065775616**，跨过FROZEN。这说明端点复用与draft近似表示并非完全可交换。
4. 320×240黑图上两条一像素宽、强度17的竖线：原PIL表示的`>16`视觉变化计数为**0**，新ctl_view/索引表示为**160**。新旧落在G1全局视觉数量阈值`max(45,int(.015*80*112))=134`的不同侧。此处证明的是分类器输入阈值变动，不将该诊断冒充完整SDK执行的EFFECT结算。

15种尺寸/内容组合里，`_small` reduce/draft相对旧表示的最大MAE约**0.02994**（0..1）；账本表示最大MAE约**127.63**（0..255，高频棋盘）。因此报告明确写`semantic_equivalence_status=FAIL_OBSERVED_THRESHOLD_FLIPS_IN_SPECIFIED_RESAMPLING`。诊断组PASS表示成功检测并保留差异，不能写成“零漂移PASS”。

## 证据与复现

- `inspection/g1g4/final/g4-final.json`：最终组合候选10组原始结果及完整像素/阈值数据。
- `inspection/g1g4/G4_REVIEW.json`：最终哈希、定位、准确范围和关键反例。
- `inspection/g1g4/g4-standalone-frozen.json`：只叠加G4的中间源码隔离验证，明确不是最终组合候选。

复现命令：

```bash
python review-fixes/tests/test_g4.py --baseline inspection/final/full-perception/entry-under-test.ipynb --candidate inspection/g1g4/final/candidate/entry.ipynb --out inspection/g1g4/g4-reproduction.json
```

该baseline路径是上一轮补充计时保存的独立a4dc冻结副本，已再次核验SHA；复现时仍应核对输出中的baseline身份。最终性能与M门裁决由root汇总，本分审计不改分类、UI提议、Prompt、AST或G1 shop路径。
