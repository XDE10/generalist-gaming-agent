# RTC tail prefetch experiment

The branch's restart-only entry stays available. This directory is an opt-in experiment
built against the existing 130 ms Actor comparator. The generated notebook and G4
agent contain matching tested code sections. Enable the RTC changes with
GGA_RTC_PREFETCH=1. The component logic is off by default.

On the pinned 59-grid CaveBots fixture (seed 42, 240 frames, simulated 350 ms
Actor response, no Coach), v3 completed with 9 missed grids and 24 accepted
non-skip actions. The series preserves the unsuccessful v1, v2 and v4 outputs.
v3 meets the missed-grid threshold but falls short of the 28 non-skip command
threshold. The G4 promotion and leaderboard submission are gated and did not run.
The fixed Actor response does not establish game score or live model behavior.
