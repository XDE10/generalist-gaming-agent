# GGA 0.388 reference and receipt-aware candidate

- Upstream by **kindasomethin**. The unmodified Notebook is preserved in the [baseline commit](https://github.com/XDE10/generalist-gaming-agent/tree/be7b10e28b7a3ad4dc283537bacaf25913b40908/references/gga-0388-stateful-coach), with its original contributor credits.
- The current Notebook keeps the original Qwen coach, dynamic controller and four public practice-game solvers. It adds a bounded journal of official input receipts to the coach and excludes refused, interrupted or unconfirmed actions from automatic replay and the no-effect cache.
- Six local receipt-logic tests passed. Kaggle GPU execution and score are pending. The original 0.388 is the author's public result for the upstream Notebook.
- The candidate remains configured as a private, offline test on Kaggle with the upstream RTX PRO 6000 model/runtime mounts. Model files and competition data remain on Kaggle.

[Original Kaggle Notebook](https://www.kaggle.com/code/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor) · [Apache License 2.0](LICENSE)

## Optional action-effect audit

Set `GGA_ACTION_EFFECT_AUDIT_PATH` to a writable JSONL path (for example, `/kaggle/working/action-effect-audit.jsonl`) to observe the generic agent. Keep the variable unset for ordinary runs. The audit preserves every returned action and records matched receipts, interrupted or unobservable windows, and visual changes after the effective frame. It uses neutral intervals as a motion reference. These observations describe the frames and cannot on their own establish a causal or scoring effect.

Rows are cumulative snapshots within an episode. The audit appends one every 64 observed decisions and on a detected episode reset. An experiment runner can call `agent.action_effect_audit.flush()` on the generic agent after the last step to persist the final partial interval. Rows contain bounded diagnostic samples and aggregate counts.
