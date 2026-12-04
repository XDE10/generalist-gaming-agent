# Public practice games, generic PR 18

Two private Kaggle notebooks run the four public practice games offline in disjoint shards. Each uses seed 42 and 12,000 frames. The agent is pinned to bd64619 and excludes the public sample-specific routes. These are development evaluations outside competition submission.

[Launch receipts](launch.json) pin the notebook revisions and Kaggle statuses. [CPU smoke](cpu-smoke-summary.json) covers browser, SDK, and input receipt checks at 24 frames on all four games.

The participant SDK does not ship the public game score readers. The runner records score status and preserves timestamped HUD image hashes with the action receipts. Any score read from visible HUD samples will be reported with separate provenance and sampling coverage.

## HUD verification

[HUD verification](hud-verification.json) records the visible readings and the Kaggle output paths, frames, timestamps, and SHA-256 values supporting them. All 124 JPEGs matched the hashes in the run receipts. The SDK score fields and mean in [summary.json](summary.json) remain null.

- Asteroid Capitalist showed $1,050 at 80 s, the highest amount in the sampled images. The terminal image showed $410 after resets.
- Blarglike showed a sampled high score of 4 at 360 s. The terminal screen displayed current score 1 and high score 4.
- CaveBots showed one Easy defeat with a battle duration of 133 s. Its earlier and final attempts lacked a sampled settlement. The SDK best survival time is unknown.
- Off Line showed a sampled live display maximum of 77 at 480 s and a terminal live display of 32. These are the screen's units.

All four episodes reached the endpoint. The runner recorded 1,108, 826, 1,930, and 88 skipped decision points respectively, out of 2,999 nonterminal points per game. In particular, CaveBots missed approximately 64% of the possible decisions. This receipt limits conclusions about why it lost.
