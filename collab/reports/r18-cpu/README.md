# R18 CPU evidence index

## Authoritative committed run

- Tested code: `dc57d3e1048c464fa7eb7e29970a581f386820b5`.
- Starting handoff: `06dc4b19913cee8c4124206934d8050a4a7806cc`.
- Branch: `codex/r16-6pro-next`; PR base: `codex/r16-qwen-profile`.
- [Summary](committed-validation/summary.json), [source file digests](committed-validation/source-files.json), [per-test results](committed-validation/unit-tests.json), [raw test log](committed-validation/unit-tests.log).
- **210 focused tests: 203 passed, 0 failures, 0 errors, 7 skips.** The seven real protocol/integration checks remain unverified because `gga`/`cv2` are absent.
- Tests took 3.083952 seconds; the wrapper took 5.245064 seconds. Source was committed and unchanged during validation. `data/` was unchanged.
- [Actual preflight](committed-validation/preflight.json): 3/5 pass. The official game catalog and historical Blackwell archive are missing. These gates were not disabled.
- [Official entry](committed-validation/official-entry.json) and [32-episode short soak](committed-validation/soak.json): `BLOCKED_PREFLIGHT`, not executed by the final wrapper. No verified ZIP, GPU result, model contribution score, or Kaggle submission was produced.

The code-file digest is
`5f0a59701eb65b4a833a82b9bae84e747c1126acfc1834821bae4f4684e8b3a2`.
The following report-only commit does not alter those code bytes.

```bash
git checkout dc57d3e1048c464fa7eb7e29970a581f386820b5
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
python -B scripts/run_r18_cpu_validation.py --output-dir artifacts/r18/cpu-validation
```

The output directory must be empty/new. Missing preflight inputs intentionally
produce exit 1. Actual official entry and 32 × 120-step checks run only after
preflight passes; the 24-second synthetic lifecycle episodes are not scored
600-second evaluation episodes. The wrapper never installs dependencies or
loads model weights.

## Earlier diagnostics retained without rewriting history

| Artifact | Scope and observed outcome |
|---|---|
| `full-suite.log` | Initial uncommitted full unittest discovery, before final integration fixes, with `-W error`: 614 tests, 10 failures, 73 errors, 18 skips. Of 83 failure/error blocks, 75 involve unavailable `gga`/`cv2`/`torch`, 7 are pre-existing Pillow `getdata` deprecations escalated by `-W error`, and 1 is missing preflight assets. This is neither a final full-suite pass nor evidence that all remaining failures are fixed. |
| `preflight.json` | Initial actual preflight: 3/5 pass; same missing catalog/archive blockers. |
| `final-validation/` | Despite its original directory name, this is the **first integration attempt** on dirty source: 210 tests, 202 pass, 1 fail, 7 skip. The explicit-null request-kind rejection regression was found here and fixed with a distinct host-only sentinel. It is superseded by `committed-validation/` above, not deleted. |
| `ablation-tests.json`, `ablation-tests.log` | Earlier focused ablation/scheduler/C0/hero/orchestrator run: 56 pass. Its owned source hashes identify that earlier snapshot, before the final request-kind fix. The final focused run covers the changed request-identity and recovery paths. |
| `ablation-plan.json` | Actual CLI-generated 27-task plan; `PLAN_ONLY_INPUTS_UNBOUND`. No real games/model assets/calibration are fabricated. |
| `ablation-audit-blocked.json` | Actual comparator refusal (exit 2) for that unbound plan. It is a negative audit check, not a gameplay result. |
| `historical-evidence-audit.md` | Historical Drive/repository evidence, durations, raw file hashes, and limits on inference. |
| `ablation-readiness.json` | Earlier external-input and dependency inventory. |

The attempted CPU dependency download was rejected by automatic approval review
under the user's offline constraint. No substitute official module, alternate
download, `data/` modification, GPU launch, cloud-task change, or credential
transfer was used. The 108 MB archive and model weights were not downloaded.

## Experiment handoff

The full procedure is [R18_CONTROL_ABLATION.md](../../../docs/R18_CONTROL_ABLATION.md).
It freezes baseline, hero-only, budget-only, their combination, and incremental
control/temporal/memory/program treatments under Qwen W4A16 + NEXTN, plus the
Gemma BF16 C0 control. The same selected games, three seeds and 600 seconds are
required. Both policy availability and receipt-confirmed input coverage are
reported, with genuine zero-consult games retained. No new normalized scores
are present in this delivery; only a later official Kaggle result can establish
the >0.400 objective.
