# Public practice games, generic PR 18

Two private Kaggle notebooks run the four public practice games offline in disjoint shards. Each uses seed 42 and 12,000 frames. The agent is pinned to bd64619 and excludes the public sample-specific routes. These are development evaluations outside competition submission.

[Launch receipts](launch.json) pin the notebook revisions and Kaggle statuses. [CPU smoke](cpu-smoke-summary.json) covers browser, SDK, and input receipt checks at 24 frames on all four games.

The participant SDK does not ship the public game score readers. The runner records score status and preserves timestamped HUD image hashes with the action receipts. Any score read from visible HUD samples will be reported with separate provenance and sampling coverage.
