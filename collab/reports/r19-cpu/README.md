# R19 CPU evidence index

These are actual offline CPU runs and contract checks, not model scores or official gameplay results.

## Final code and result

- Tested commit: **`845956420da1daba38cf5f73277488cd89536fa2`**.
- Runtime implementation: `f5bcf41df827755f391ad1f02e71e5e799189d19`; the final commit adds strict clean-source and passing-regression requirements to experimental promotion.
- [Final machine summary](committed-validation/summary.json): **432 tests, 424 pass, 0 fail, 0 error, 8 skip**, source clean and unchanged; `data/` unchanged.
- [Exact per-test results](committed-validation/unit-tests.json) · [raw test log](committed-validation/unit-tests.log) · [222-file source manifest](committed-validation/source-files.json).
- [Network isolation proof](committed-validation/network-isolation.json) · [16-cell CPU fault report](committed-validation/fault-report.json) · [fault gate CLI audit](fault-gate-audit.json).
- [Real preflight](committed-validation/preflight.json): **3/5 pass**, blocked by missing `data/games.json` and `runs/cpg_eval_48.tar.gz`. Its nonzero exit code is expected and is retained.
- [Official-entry disposition](committed-validation/official-entry.json) · [32-game disposition](committed-validation/soak.json): **not executed**, `BLOCKED_PREFLIGHT`.
- [Direct soak preflight](direct-soak-preflight.json): a separate direct-entry check, no agent/browser started, `agent_instances=0`, `steps_completed=0`.
- [Unbound experiment plan](screen-plan-unbound.json): `PLAN_ONLY_INPUTS_UNBOUND`, no scores; [runbook](../../../docs/R19_EVIDENCE_ABLATION.md).
- [Implementation and handoff](../../reviews/R19_6pro_causal_control_implementation.md) · [external evidence readiness](../../../docs/R19_EVIDENCE_READINESS.md).

The 8 explicit skips need the real official GGA package; OpenCV is now available. They do not constitute passing official actuation, full Chimera lifecycle, or browser integration. Model/GPU loading, 600-second comparisons, frozen Gemma BF16 C0, the official public score, and top-ten rank remain unverified.

## Retained iteration history

Counts are testsRun / pass / fail / error / skip. These are successive software verification runs, not independent gameplay samples.

| Directory | Recorded starting commit / source state | Counts | Recorded overall status |
| --- | --- | --- | --- |
| [initial-integration](initial-integration/summary.json) | `5afb5bcc7d40` / dirty=true | 370 / 362 / 1 / 0 / 7 | BLOCKED_PREFLIGHT |
| [second-integration](second-integration/summary.json) | `5afb5bcc7d40` / dirty=true | 430 / 421 / 0 / 1 / 8 | FAIL |
| [precommit-verification](precommit-verification/summary.json) | `5afb5bcc7d40` / dirty=true | 432 / 424 / 0 / 0 / 8 | BLOCKED_PREFLIGHT |
| [f5bc-runtime-validation](f5bc-runtime-validation/summary.json) | `f5bcf41df827` / dirty=false | 432 / 424 / 0 / 0 / 8 | BLOCKED_PREFLIGHT |
| [committed-validation](committed-validation/summary.json) | `845956420da1` / dirty=false | 432 / 424 / 0 / 0 / 8 | BLOCKED_PREFLIGHT |

The first run retains a hero-wiring failure even though its old wrapper chose `BLOCKED_PREFLIGHT` as the top-level status. The revised wrapper reports `FAIL` when a unit test fails. The discovery assertion now uses the actual first verified frame (12), and the official schedule assertion is separately skipped without real GGA.

The second run's single error was an existing process-identity fixture reading `/proc` during child startup. It was fixed with a real child stdout readiness handshake; the production liveness/environment verifier was not relaxed.

`precommit-verification` contains the byte-identical runtime tree before the local Git object was reconciled to the already-pushed GitHub commit; it explicitly records the old HEAD and `source_dirty=true` and is not the final commit-bound proof. `f5bc-runtime-validation` is a clean exact-commit run of that implementation. The final `committed-validation` proves the subsequent stricter experiment gate at `8459564…`. Only the final fault report satisfies the current clean-source/regression contract.

Raw reports retain their original paths and identities. Some directories were copied or renamed for archival; recorded output paths are historical and have not been rewritten.

The raw unittest logs retain one trailing space at an interrupted progress line per run (five archived lines total). Full `git diff --check` reports those log bytes; source/document checks excluding raw `*.log` pass. Logs are deliberately not whitespace-normalized because their exact bytes are bound by the evidence hashes.

## Reproduction and environment

Preparation was explicitly authorized for test-only pytest 8.3.5, pytest-subtests 0.14.1, and opencv-python-headless 4.11.0.86 in a separate venv. NumPy 2.3.5 and Pillow 13.0.0 were inherited from the existing host; no model, GPU library, or official GGA substitute was installed. See [preparation manifest](preparation.json).

```bash
git checkout 845956420da1daba38cf5f73277488cd89536fa2
/abs/prepared-venv/bin/python -B scripts/run_r19_cpu_validation.py   --output-dir /abs/new-r19-cpu-output
```

The runner requires Linux `unshare`, creates a new user/network namespace, enables only loopback for local HTTP fixtures, records the kernel network state, and runs actual preflight before validation. It installs nothing. The output directory must be new/empty. With the same missing official assets it intentionally exits 1 while recording successful CPU tests and blocked official gates.

The source and log hashes in the final fault report bind the measured 0.5/1.5/3/6-second CPU delays to the tested code. Those artificial delays and canonical release proposals are not model latency, verified physical input execution, or game score improvements. Server admission, unavailable serving counters, and absent death/stuck measurements remain unknown.
