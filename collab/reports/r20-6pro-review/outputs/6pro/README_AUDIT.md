# R20 独立审查交付包

审查日期：2026-12-04（UTC+08:00）。仓库接收路径：`collab/reports/r20-6pro-review/outputs/6pro/`。

先读 `GGA_R20_Independent_Audit_2026-12-04.md`。它包含一页结论、版本/得分账本、运行链、检查点协议、盲标校准、竞争假设、两周实验计划、补丁和回滚条件。三个子报告提供函数级和 Cell 级细节。

## 实际做过与未做过

本轮读取固定 GitHub 源码和归档，独立复算54个有效 scored row，并运行6个PR17合成CPU用例、4个PR18合成CPU用例及校准脚本/selector反例。新标签为107条模型辅助视觉判断，另2条因旧标签提前暴露留空；人类标签为0。没有运行模型、真实游戏、GPU或正式记分，没有修改仓库源码、data/、Colab任务或现有分支，没有创建或发布PR。

所有patch均为未应用审阅草案。尤其 `pr18_shadow_window_draft.patch` 针对Notebook解包后的Cell20，不能直接对单行ipynb文件执行git apply。Argon selector草案尚未完成ABAB回执聚合；新反事实采集CLI尚不存在。具体限制以主报告为准。

## 文件说明

- `audit-output/evidence-ledger.csv`：54行可配对的真实归档结果；正式59306034等汇总身份另见主报告，不混入逐局行数。
- `audit-output/evidence-recalculation.json`：分数复算、配对身份、45局汇总、跨批哈希差异。
- `runtime_counterexamples.json` / `pr18_offline_probe_results.json`：本轮CPU原始结果。
- `argon_inputs/model-assisted-blind-labels.jsonl`：109行，其中107已标、2留空；绝不能作为人类标注。
- `argon_inputs/blind-freeze-receipt.json`：解盲前冻结SHA和时间；labels字节必须匹配。
- `argon_inputs/calibration-audit-results.json` / `existing-scorer-pilot-output.jsons`：解盲后离线复算，非正式人类准确率。
- `audit-input-manifest.json`：28个固定输入的仓库路径、SHA、大小、SHA256与输出路径。只含报告/代码输入，不含封存游戏/data资产。
- `access-and-version-checks.json` / `pr-snapshot.json`：本轮PR身份和指定G4分支查询响应；404只表明当时未见归档，不能推断作业未运行。
- `runtime_patch_drafts/`、`argon_patch_drafts/`及PR18 patch：独立提交草案，默认保持旧行为或纯影子。
- `package-manifest.json`：当前仓库版文件校验清单；`original-package-manifest.json`：原ZIP内的历史清单；`package-validation.json`：审查时新目录离线复现的结果。

原仓库代码和原始档案以固定SHA引用，不复制进交付ZIP。下面的物化命令从已经准备好的本地Git对象读取28项输入，总计6,501,317字节；无需也不会fetch。仓库中的展开报告使用相对链接，可直接在线浏览；原ZIP按原字节保留，文字结论相同。`package-validation.json`和日志中的绝对路径记录原运行环境，作为历史凭证保留。

## 完全离线复现

环境需要Python 3.10+、numpy、Pillow，以及支持user/network namespace的Linux；依赖须事先准备。`prepare_audit_inputs.py`只用stdlib和git。若环境禁止unshare，停止并改用等价的断网隔离容器，不可去掉离线约束继续跑。命令不访问data/、不启动模型或游戏，也不联网安装依赖。

在仓库内运行以下命令。它先将审查文件复制到仓库外临时目录，历史结果保持不变：

```bash
GGA_AUDIT_REPO="$(git rev-parse --show-toplevel)"
GGA_AUDIT_WORK="$(mktemp -d /tmp/gga-r20-audit.XXXXXX)"
cp -a "$GGA_AUDIT_REPO/collab/reports/r20-6pro-review/outputs/6pro/." "$GGA_AUDIT_WORK/"
cd "$GGA_AUDIT_WORK"
unshare -Urn python -B prepare_audit_inputs.py --repo "$GGA_AUDIT_REPO" --dest .
unshare -Urn python -B audit_evidence.py --evidence-root evidence --output-dir rerun-evidence
unshare -Urn python -B runtime_counterexamples.py
unshare -Urn python -B pr18_offline_probes.py
unshare -Urn python -B argon_inputs/audit_packet_offline.py
```

Git对象缺失、源哈希不符或输入文件已有不同内容时，物化命令会失败，拒绝自动下载或覆盖。输出目录不可位于原仓库内。上述后面三个脚本只会重写临时副本内的同名CPU结果；仓库原结果保留用于比较。运行校准脚本需要解盲key，因此这是复算已完成的盲审，不能再声称是新一轮盲标。

期望主要不变量：public均分0.46645502645502646，R19/旧版均分0.3333333333333333；45行长跑、15配对点、39行零派发、三臂均分0.13333333333333333；模型辅助标签36/53/18，2条留空，SHA256为785d1b34408c704223e9ddaed4041ac492f3badbb5765d3370ad015be16f9812；4个来源留出折阳性检出13/13、6/10、11/11、2/2。

## 后续权限与验收

当前候选尚无完整、精确head绑定的验收，不具备本审查要求的正式记分条件。先CPU诊断，再独立分支/独立提交与Draft PR；GPU、600秒配对、正式记分和发布须另获授权。禁止H100、main合并、游戏ID/标题策略、读取封存集，保持现有Colab作业不变。600秒开发配对不是Kaggle正式成绩；0.466455开发均分不能换算为预期榜分。

效果评分或排序若接入决策，必须通过独立人类校准及跨来源效果门。若模块始终是影子审计，则其校准缺口不阻断其他已独立验收的候选，但不能宣称该模块已有效。
