BLOCK

# R21-02 独立修复与放行审计

本交付遵循用户补充授权：R21 原候选尚未生成，继续复现旧基线并独立生成。新候选位于 `review-fixes/eyes-r4-fix/entry.ipynb`；源代码修复与正式 B 放行分别裁决。当前不得据此开始 B 或 Kaggle 提交。

优先阅读 [AUDIT.md](AUDIT.md)、[audit.json](audit.json)、[CHANGELOG.md](CHANGELOG.md)、[missing-evidence.json](missing-evidence.json) 和 [B 计划](b-plan.json)。全部证据的字节清单见 `package-manifest.json`；远端提交与回读核验见 `remote-verification.json`。

## 冻结身份

| 对象 | SHA256 |
|---|---|
| 原附件 ZIP | `308a38abce8a86b0716db6b733a1b294ccf606720919b0f4a1b5ccb8dceb4996` |
| 原基线 | `f0f8910f932a4d76b4bd7097a165f47ba4ee9975ef031a3d34cae12dd37a7493` |
| 独立新候选 | `a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea` |
| 独立导出 agent.py | `b501dda1ed5b48d8a2478fc2ac40cba3cdc5434ef5ce8404b78c0419785530b0` |

源码仅修改 0-based Cell 6、13、19、20。原附件的 20 个 manifest 文件保留原字节；`frozen-source` 只是输入，不能覆盖。外置旧 builder/verifier 仅用于来源和历史复现，新构建不调用可能生成 routed arm 的旧 `build_beta.py`。

候选代码与证据提交：`2bcc00934bd6720d7f0465fba13cd01cd30c9198`。后续回执提交不修改候选源码。

## 环境和安全的 CPU 复现

本次解释器 Python 3.12.16，NumPy 2.3.5，Pillow 13.0.0，Linux x86_64。命令从本目录执行。Git 仅用于检查/应用补丁。运行结果写新的 `repro-results`，现有证据保持不动。

```bash
mkdir repro-results
python review-fixes/build_review.py --output repro-results/rebuilt
python review-fixes/tests/test_build_attestation.py frozen-source/eyes-r4/candidate.ipynb review-fixes/eyes-r4-fix/entry.ipynb repro-results/build.json
python review-fixes/tests/test_source_identity.py review-fixes/eyes-r4-fix/entry.ipynb --manifest review-fixes/eyes-r4-fix/manifest.json --output repro-results/identity.json
python review-fixes/tests/rtc_regressions.py --candidate review-fixes/eyes-r4-fix/entry.ipynb --out repro-results/rtc.json
python review-fixes/tests/test_causal.py review-fixes/eyes-r4-fix/entry.ipynb repro-results/causal.json
python review-fixes/test_preflight.py > repro-results/admission.json
python review-fixes/test_gate_evidence.py > repro-results/schema.json
python -O review-fixes/test_gate_evidence.py > repro-results/schema-optimized.json
```

预期：干净重建 SHA 与上表一致；构建 9/9、源码/身份 6/6、RTC 19/19、因果 18/18、准入 39/39、证据校验器 45/45。这里的数字是不同范围的测试组数，不可相加解释成正式 14 项门。行为测试必须使用普通 Python；其中包含 Python assert，不能用 `-O`。单独使用 `-O` 的是 fail-closed 证据校验器测试，验证其正式检查没有依赖可被优化掉的 assert。

真实 Notebook 的 Cell 10、13、15、16、18、19 在显式合成 SDK surface 中执行；外部模型和 manager 使用测试夹具。Cell 6 安装、Cell 8 模型启动、Cell 20 实机/服务器检查未执行。测试的 `ControllerAudit` JSONL 会保存在 RTC 输出旁。

### 修复前对照

```bash
python review-fixes/tests/rtc_regressions.py --candidate frozen-source/eyes-r4/candidate.ipynb --out repro-results/rtc-baseline.json
python review-fixes/tests/test_causal.py frozen-source/eyes-r4/candidate.ipynb repro-results/causal-baseline.json
```

这两条应退出 1，分别复现旧基线 6/19 与 0/18 的定向测试通过数。它们是针对缺陷设计的反例集，不是旧模型全部能力的评估。

### 可应用的 Notebook 补丁

```bash
mkdir repro-results/patch-copy
cp frozen-source/eyes-r4/candidate.ipynb repro-results/patch-copy/entry.ipynb
git -C repro-results/patch-copy apply --check ../../review-fixes/eyes-r4-fix/entry.ipynb.patch
git -C repro-results/patch-copy apply ../../review-fixes/eyes-r4-fix/entry.ipynb.patch
```

补丁保留原文件外层 CRLF；应用后的 SHA 必须等于新候选。`source.patch` 供逐 cell 代码审阅，Notebook 实际交付以 `entry.ipynb.patch` 为准。构建器拒绝非空输出目录，防止混入旧产物。

### 补充完整感知计时

```bash
python review-fixes/benchmark_full_perception.py review-fixes/eyes-r4-fix/entry.ipynb --legacy-verifier frozen-source/eyes-r4/verify_r4.py --out repro-results/full-perception
```

这是纠正计时边界的单独诊断，不是冻结正式门的替代证据。本次只跑一次，完整保留 540 paired rows、两分支共 1080 个测量；small/worst 各 10 cold、260 warm，seed 7。small/worst 有 cycle 暖态 p95 分别 17.966688 / 111.971694 ms。原始证据见 `inspection/final/full-perception/`。重复运行只用于独立复现，不能挑最快结果代替本次数据。

### 缺证时关闭放行

```bash
python review-fixes/preflight.py review-fixes/eyes-r4-fix/entry.ipynb review-fixes/eyes-r4-fix/manifest.json cpu-evidence-incomplete.json --output repro-results/cpu-preflight.json
```

预期退出 1、decision=BLOCK：尚无独立完整预注册和正式门证据。未来完整材料必须通过单独 `--registration` 绑定候选、commit、runner、test suite、fixture、68 项准入与依赖审计。schema 成功只说明身份字段/算术一致，仍需独立核查采集过程；合成正例永远不能授权放行。

## 历史结果复现

`inspection/provenance/run_legacy_verifier.py` 只对随附旧 verifier 做运行时路径重定位，函数源码未改，`ROUTE_NB=None`。这个历史 harness 的输出目录固定；如需重跑，先把本交付复制到一次性目录后执行，避免覆盖这里保留的历史原始证据。旧 verifier 的 pass 不等于当前门通过。

`inspection/legacy-mechanism-tests/` 保留旧 17 项 Evidence 与 6 项 RTC 的源文件、日志和结果。缺失的旧 `rtc_runtime.py` 是从基线 Cell 10 后缀重建的临时对照件，报告未将其称作 c45 原文件。

## B 与生产范围

[b-plan.json](b-plan.json) 固定顺序、seed、帧数、阈值与独立部署路径，但 `execution_authorized=false`、`runner_argv=null`。实际 B runner 和输入闭包尚未提供；这里不编造可执行实机命令。独立 `agent.py` 导出已编译并绑定四个本地模块哈希，未做生产 SDK 集成；它的启动/重启函数明确拒绝启动模型服务器。

本交付没有读取/解包封存资产，没有 GPU/Colab/Drive 凭据操作，没有 Kaggle 提交，没有修改 main 或合并分支。
