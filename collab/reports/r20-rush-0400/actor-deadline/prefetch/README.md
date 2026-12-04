# CPU Actor tail-prefetch experiment

This experiment keeps the previous 130 ms Actor wait and starts one next request when the SDK reports up to 350 ms of a running input program. The foreground returns SDK `skip`, which preserves the input program. It holds any completed reply while the program remains in its tail and uses the existing freshness and epoch checks when normal Actor decision resumes. The controller still has priority, and background HTTP requests are allowed to finish.

## Acceptance fixture

CaveBots on the local Chromium SDK at seed 42 for 240 frames, or 59 eligible decision grids, with a fixed 350 ms simulated Actor response of `tap ArrowUp` and the Coach disabled. The regular 130 ms artifact is the comparator. Effective commands count SDK-accepted, non-skip replies with an effective frame. This fixture does not expose CaveBots score or simulate real model contention.

The promotion thresholds are at most 12 missed grids and at least 28 effective non-skip commands. The previous 130 ms run had 31 missed grids and 14 effective commands. Two initial parallel runs timed out at the SDK wall limit before the terminal frame. See `summary.json` for the separate retry and gate decision and `verify.log` for the deterministic prefetch checks.

The full prefetch retry reached frame 240 but failed both gates. It missed 42/59 grids and delivered 5/59 effective non-skip commands. Five observations had 100–150 ms of a running program remaining (frames 12, 20, 28, 36 and 176). Two prefetches were submitted. Of eight total Actor requests, one reply applied and six were discarded as stale. The latest game's score was unavailable in the SDK reader.

The wall-time comparison is sensitive to host performance. The prefetch run's median controller-view build and tracker update were 254.9 ms and 190.1 ms, compared with 141.9 ms and 84.3 ms in the historical control. The fixed-latency Actor median was 354.6 ms versus 350.6 ms. The same-session control, if complete, is reported separately in the summary. The tested patch did not qualify for promotion.

## Reproduction

Apply `actor-prefetch.patch` to the preceding 130 ms candidate `agent.py`, or run `build.py` next to the local CPU fixture used by the preceding experiment. Set `RUSH_GAME_ROOT` to that fixture, `RUSH_BASELINE_FIXTURE=1` and `RUSH_PREFETCH_AGENT` to the generated `agent.py`. Run the generated `g4-game.py prefetch cavebots 240 prefetch.json` with the project Python environment. The test `verify.py` reads the generated `actor_deadline.py`; it checks single flight, deferral until the Actor decision, reuse without a foreground wait, screen freshness and cross-game reset.

