# 6Pro R20 独立技术审查产物

全部文件均在本目录展开，由 Git 跟踪。直接打开下列文件即可阅读和交接，无需下载压缩包。

| 内容 | 入口 |
|---|---|
| 完整主报告、证据账本、实现与验收计划 | [GGA_R20_Independent_Audit_2026-12-04.md](GGA_R20_Independent_Audit_2026-12-04.md) |
| 54行逐局账本 | [evidence-ledger.csv](audit-output/evidence-ledger.csv) |
| 分数及配对身份复算 | [evidence-recalculation.json](audit-output/evidence-recalculation.json) |
| PR17运行链详审 | [runtime_chain_review.md](runtime_chain_review.md) |
| 公开方案与PR18详审 | [public_reference_review.md](public_reference_review.md) |
| Argon检查点、盲标与校准详审 | [argon_calibration_review.md](argon_calibration_review.md) |
| 模型辅助盲标与解盲前冻结证明 | [labels](argon_inputs/model-assisted-blind-labels.jsonl) · [freeze receipt](argon_inputs/blind-freeze-receipt.json) |
| 校准复算、分来源原输出 | [calibration](argon_inputs/calibration-audit-results.json) · [scorer output](argon_inputs/existing-scorer-pilot-output.jsons) |
| PR17与PR18合成CPU反例 | [PR17](runtime_counterexamples.json) · [PR18](pr18_offline_probe_results.json) |
| 未应用修复草案 | [PR17](runtime_patch_drafts/) · [校准](argon_patch_drafts/) · [PR18窗口](pr18_shadow_window_draft.patch) |
| 离线复现命令与限制 | [README_AUDIT.md](README_AUDIT.md) |
| 输入、交付与验证清单 | [固定输入](audit-input-manifest.json) · [仓库文件SHA256](package-manifest.json) · [历史离线验证](package-validation.json) |
| 交接来源与转换记录 | [repository-handoff.json](repository-handoff.json) |
| 用户此前归档的原回复 | [6pro-report.txt](6pro-report.txt) |

## 证据身份

本目录全部是6Pro此次独立审查的产物。`argon_inputs/`、`argon_patch_drafts/`及`argon_calibration_review.md`是6Pro对Argon方案的审查材料；Argon本人交付另放同级`../argon/`，不混淆生产者。

保留原回复、标签、冻结凭证、CSV/JSON、CPU输出和验证日志的字节。原ZIP也完整保留，但日常入口为上述展开文件。仓库版仅调整文档链接、复现路径并补充索引；原ZIP内的清单另存为`original-package-manifest.json`。

所有模型辅助标签都不是人类标注。审查结论中的PR head、G4缺口与访问状态对应原审查时点；本次归档未重跑模型、游戏或正式记分。所有修复diff仍未应用。

复现时先复制本目录到仓库外临时目录；物化器保留拒绝向源仓库写入的保护。详见[完整离线复现命令](README_AUDIT.md#完全离线复现)。
