"""Focused compatibility and frozen-branch checks using the real controller."""
import json
from pathlib import Path

from audit import m

here = Path(__file__).resolve().parent
before = json.loads((here.parent/'vision-check/baseline.json').read_bytes())['per_frame']
after = json.loads((here/'audit.json').read_bytes())['per_frame']
assert len(before) == len(after) == 68
for strict, current in zip(before, after, strict=True):
    assert (strict['game'], strict['time_s']) == (current['game'], current['time_s'])
    old = strict['buttons_0_999']
    new = current['buttons_0_999']
    assert new[:len(old)] == old
    assert current['s_has_blobs_attr']
    if len(old) >= 3:
        assert old == new
    else:
        assert len(new) <= 10 and all(box[1] >= 120 for box in new[len(old):])
        assert all(not m._buttons_overlap(a,b) for i,a in enumerate(new[len(old):],len(old))
                   for b in new[:i])

frame = m.np.zeros((48,48,3), dtype=m.np.int16)
prev = frame.copy()
frame[16:32,16:32,0] = 255
state = m.CtlState(frame,prev,{},1.0,1,'')
assert state.blobs == state.moving() and state.blobs
assert state.blobs[0].x == state.moving()[0].x
assert state.blobs is not state.moving()
action, reason = m.ctl_compile("def control(s):\n    return 'wait 100' if s.blobs else ''")
assert action and not reason
assert m._limited(action, (state,)) == 'wait 100'

eyes = m.BorrowedEyes()
eyes.cooling[eyes.target((550,550))] = 9
def fake_rectangles(_):
    return ((300,110,260,90,340,130),(550,550,510,510,590,590),
            (750,650,710,610,790,690),(745,645,700,600,790,690))
original = m._rectangle_candidates
m._rectangle_candidates = fake_rectangles
try:
    picture = m.Image.new('RGB',(48,48))
    r = eyes.button_candidates(m.np.zeros_like(frame),7,picture)
    assert r == ((750,650,710,610,790,690),)
    m.GGA_UI_BUTTON_FALLBACK = False
    assert not eyes.button_candidates(m.np.zeros_like(frame),7,picture)
finally:
    m._rectangle_candidates = original
    m.GGA_UI_BUTTON_FALLBACK = True

print('Verified strict-prefix preservation on all 68 frames, fallback geometry/cooldown, flag-off branch, and a real sandboxed s.blobs controller.')
