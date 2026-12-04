# GGA 0.388 reference and receipt-aware candidate

- Upstream by **kindasomethin**. The unmodified Notebook is preserved in the [baseline commit](https://github.com/XDE10/generalist-gaming-agent/tree/be7b10e28b7a3ad4dc283537bacaf25913b40908/references/gga-0388-stateful-coach), with its original contributor credits.
- The current Notebook keeps the original Qwen coach, dynamic controller and four public practice-game solvers. It adds a bounded journal of official input receipts to the coach and excludes refused, interrupted or unconfirmed actions from automatic replay and the no-effect cache.
- Six local receipt-logic tests passed. Kaggle GPU execution and score are pending. The original 0.388 is the author's public result for the upstream Notebook.
- The candidate remains configured as a private, offline test on Kaggle with the upstream RTX PRO 6000 model/runtime mounts. Model files and competition data remain on Kaggle.

[Original Kaggle Notebook](https://www.kaggle.com/code/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor) · [Apache License 2.0](LICENSE)
