# Two-tier button candidates and controller compatibility

This isolated candidate is based on the exact E probe agent bytes. Set
`GGA_UI_BUTTON_FALLBACK=1` for optional supplemental geometry. `s.blobs` is
a compatibility property calling `s.moving()` and returns the same list of
existing Blob objects. No controller decision, sandbox rule or runtime host
is changed.

The strict detector runs first. Three or more strict boxes bypass the loose
detector entirely, keeping the exact strict order and the original 14-box
limit. With fewer than three strict boxes, color-channel contours are ranked
by rectangularity and edge support, and may supplement up to ten total
boxes. Supplemental boxes centered in the top 12% of the normalized crop,
overlapping already selected boxes, or under click cooldown are rejected.

The same 68 frames and current runtime crop produced:

- Zero-candidate frames fell from 21 to 3, meeting the maximum of 7.
- Twenty-four frames had at least three strict boxes and all were unchanged.
  Thirty-three of the other 44 frames received supplemental boxes.
- Two frames still had 14 boxes. Both are Word Pluck frames that already
  had 14 strict candidates. No supplemented frame exceeded ten. Requiring
  zero 14-box frames conflicts with requiring the qualifying strict results
  to be retained exactly.
- Three empty frames are Breakout at 15 seconds and Cruel Mines at 15 and
  20 seconds.
- Visual review found additional Hanafuda cards and some Minesweeper grid
  cells. It also found false button interpretations in 2048 and Gomoku;
  the Relic Retry button remains missed because its strict result has four
  boxes and bypasses fallback. These counts are candidate coverage, not
  measured click precision.

The runtime test executed a real sandbox-compiled controller accessing
`s.blobs`, checked the strict prefix across all 68 frames, cutoff, overlap,
cooldown and the fallback-off path.

Composer 2.5 was dispatched into an isolated copy. It reached proposed-edit
stage, but the headless process refused to perform Edit. The verified patch
was completed by the fallback implementation. No live G4 files or branches
were modified in this task.
