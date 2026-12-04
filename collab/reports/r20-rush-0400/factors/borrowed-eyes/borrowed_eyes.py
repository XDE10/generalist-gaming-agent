BORROWED_EYES_CTL = os.environ.get('GGA_BORROWED_EYES_CTL') == '1'
BORROWED_EYES_HELP = """
Optional controller state provided by this host:
  s.ui_buttons: current high-contrast rectangle candidates as (x, y, x0, y0, x1, y1), all on the 0–999 grid.
    Candidates are visual hints, not proved buttons. The host temporarily omits recently verified no-effect targets.
  s.unblocked_dirs: ArrowUp/Down/Left/Right directions whose last fully executed trial moved the tracked player.
    An empty tuple means no direction has been verified in that cycle.
  return s.step_macro(["tap ArrowLeft", "wait 100"]) to submit up to four bounded actions in one ordered program.
  s.request_handoff("specific reason") releases inputs and asks for a new controller. Then return "".
The feedback distinguishes INSUFFICIENT_EVIDENCE from NO_EFFECT. Revise using the observed failure, not the proposed input.
For a visible defeat/results page open right now, begin the SCREEN field with GAME_OVER.
"""
_BORROWED_DIRS = {'ArrowUp': (0, -1), 'ArrowDown': (0, 1), 'ArrowLeft': (-1, 0), 'ArrowRight': (1, 0)}


class BorrowedEyes:
    """Track attributable controller outcomes only after their SDK programs have completed."""

    def __init__(self):
        self.pending = None
        self.previous = None
        self.idle = deque(maxlen=8)
        self.baselines = deque(maxlen=32)
        self.cooling = {}
        self.last_dead = None
        self.last_bad = deque(maxlen=6)
        self.dirs = ()
        self.end_confirmed = False
        self.needs_baseline = None
        self.calibration = None
        self.calibrated_frame = -1000

    @staticmethod
    def pixels(image, crop):
        return np.asarray(image.crop(crop).resize((112, 80), Image.Resampling.BILINEAR), dtype=np.int16)

    @staticmethod
    def delta(first, second, point=None):
        if point is not None:
            h, w = first.shape[:2]
            x, y = (point[0] * w // 1000, point[1] * h // 1000)
            area = np.s_[max(0, y-9):y+10, max(0, x-13):x+14]
            first, second = first[area], second[area]
        return float((np.abs(first - second).max(axis=2) >= 26).mean())

    @staticmethod
    def similar(first, second):
        return float(np.abs(first - second).mean()) <= 6.0

    def button_candidates(self, cur, frame):
        rgb = cur[::2, ::2]
        edge = _np.zeros(rgb.shape[:2], dtype=bool)
        edge[1:] |= _np.max(_np.abs(rgb[1:] - rgb[:-1]), axis=2) >= 38
        edge[:, 1:] |= _np.max(_np.abs(rgb[:, 1:] - rgb[:, :-1]), axis=2) >= 38
        h, w = edge.shape
        result = []
        for blob in ctl_blobs(edge, limit=60, min_n=10):
            if not (38 <= blob.w <= 510 and 26 <= blob.h <= 480):
                continue
            if not 0.35 <= blob.w / blob.h <= 9.0:
                continue
            x0, x1 = blob.x0 * w // 1000, blob.x1 * w // 1000
            y0, y1 = blob.y0 * h // 1000, blob.y1 * h // 1000
            box = edge[y0:y1+1, x0:x1+1]
            sides = (box[:3].any(axis=0).mean(), box[-3:].any(axis=0).mean(),
                     box[:, :3].any(axis=1).mean(), box[:, -3:].any(axis=1).mean())
            if sum(side >= 0.36 for side in sides) < 3:
                continue
            xy = ((blob.x0 + blob.x1)//2, (blob.y0 + blob.y1)//2)
            cell = self.target(xy)
            if any(until > frame and max(abs(cell[0]-a), abs(cell[1]-b)) <= 1
                   for (a,b), until in self.cooling.items()):
                continue
            result.append((*xy, blob.x0, blob.y0, blob.x1, blob.y1))
        return tuple(result[:14])

    @staticmethod
    def target(xy):
        return tuple(value // 35 for value in xy)

    def start(self, obs, action, ops, text):
        if action.tool == 'skip' or obs.frame is None or all(op['op']=='wait' for op in ops):
            return
        points = [tuple(op['xy']) for op in ops if op['op']=='click']
        keys = [op['key'] for op in ops if op['op']=='tap']
        held = [op['keys'][0] for op in ops
                if op['op']=='hold' and len(op['keys'])==1 and not op['buttons']]
        direction = (keys + held)[0] if len(keys + held)==1 and len(ops)==1 else None
        self.pending = {
            'sent': obs.frame, 'tool': action.tool, 'cmd': text[:160], 'start': None,
            'point': points[0] if len(points)==1 and len(ops)==1 else None, 'direction': direction,
            'crop': self.previous[2] if self.previous else None, 'camera': [0.0, 0.0],
        }

    def _record_idle(self, obs, frame, current, crop):
        receipt = obs.last_action or {}
        neutral = (receipt.get('tool') in ('skip', 'wait') and receipt.get('ok') is True
                   and not (receipt.get('dropped') or receipt.get('notice') or receipt.get('replaced'))
                   and not obs.held.get('keys') and not obs.held.get('buttons') and obs.program_left_s == 0)
        if not neutral:
            self.idle.clear()
            self.calibration = None
            return
        if self.calibration is not None:
            until, reference, original_crop = self.calibration
            if (frame > until or crop != original_crop or not self.similar(current, reference)
                    or self.delta(current, reference) > .025):
                self.calibration = None
        for prior_frame, prior, prior_crop in self.idle:
            if prior_crop == crop and prior_frame < frame:
                self.baselines.append((frame-prior_frame, prior, current, crop))
        self.idle.append((frame, current, crop))

    def observe(self, obs, image, crop, player, shift=(0.0, 0.0, 0.0)):
        if obs.frame is None:
            return None
        frame = int(obs.frame)
        crop = crop or (0, 0, *image.size)
        current = self.pixels(image, crop)
        self.cooling = {k: until for k,until in self.cooling.items() if until > frame}
        receipt = obs.last_action or {}
        prior = self.previous
        self.previous = frame, current, crop
        if receipt.get('dropped') or (prior and prior[2] != crop):
            self.idle.clear()
            self.baselines.clear()
            self.cooling.clear()
            self.dirs = ()
            self.last_dead = None
            self.needs_baseline = self.calibration = None
        item = self.pending
        if item is None:
            self._record_idle(obs, frame, current, crop)
            return None
        if receipt.get('dropped') or receipt.get('notice') or item['crop'] != crop:
            return self._result(item, frame, obs, 'INSUFFICIENT_EVIDENCE', 'drop, notice, or crop change')
        if item['start'] is None:
            first = receipt.get('frame')
            if receipt.get('tool') != item['tool'] or receipt.get('ok') is not True or not (
                    isinstance(first, int) and item['sent'] < first <= frame):
                return self._result(item, frame, obs, 'INSUFFICIENT_EVIDENCE', 'unmatched effective receipt')
            # The SDK publishes the exact grid frame before applying its inputs.
            before = current if first == frame else None
            if before is None:
                fps = int(obs.info.get('fps', 20))
                images = {round(t*fps): raw for t,raw in [*obs.history, *obs.frames]}
                if first in images:
                    raw = Image.open(io.BytesIO(images[first])).convert('RGB')
                    if raw.size == image.size:
                        before = self.pixels(raw, crop)
            if before is None:
                return self._result(item, frame, obs, 'INSUFFICIENT_EVIDENCE', 'missing effective pre-input frame')
            item.update(start=first, before=before, start_player=player if first==frame else None)
        else:
            if receipt.get('replaced') or (receipt.get('tool') != 'skip'
                    and receipt.get('frame') != item['start']):
                return self._result(item, frame, obs, 'INSUFFICIENT_EVIDENCE', 'program was replaced')
            if shift[2] >= CTL_SHIFT_MIN:
                item['camera'][0] += shift[0]
                item['camera'][1] += shift[1]
        if frame <= item['start'] or obs.program_left_s > 0:
            self.idle.clear()
            return None
        if obs.held.get('buttons') or obs.held.get('keys'):
            return self._result(item, frame, obs, 'INSUFFICIENT_EVIDENCE', 'input still held')
        first_player = item['start_player']
        if (player is not None and first_player is not None and player[2] == first_player[2]
                and item['direction'] in _BORROWED_DIRS):
            x, y = _BORROWED_DIRS[item['direction']]
            gx, gy = item['camera']
            dx, dy = player[0]-first_player[0]-gx, player[1]-first_player[1]-gy
            if dx*x+dy*y >= 6 and abs(dx*y+dy*x) <= max(8, abs(dx*x+dy*y)):
                self.dirs = (item['direction'],)
            else:
                self.dirs = ()
        else:
            self.dirs = ()
        frames = frame-item['start']
        comparators = [(a,b) for dt,a,b,bounds in self.baselines if bounds == crop
                       and abs(dt-frames) <= int(obs.info.get('grid_frames', 4))
                       and self.similar(a, item['before'])]
        if len(comparators) < 2:
            outcome = self._result(item, frame, obs, 'INSUFFICIENT_EVIDENCE', 'no matched neutral baseline')
            self._consider_calibration(item, frame, obs, current, crop, frames)
            return outcome
        self.needs_baseline = None
        point = item['point']
        full = self.delta(item['before'], current)
        background = max(self.delta(a,b) for a,b in comparators)
        local = self.delta(item['before'], current, point)
        local_background = max(self.delta(a,b,point) for a,b in comparators) if point else background
        excess, local_excess = full-background, local-local_background
        detail = f'visual excess {excess:.3f}/{local_excess:.3f}, matched neutral windows {len(comparators)}'
        if self.dirs or excess >= 0.012 or (point and local_excess >= 0.032):
            return self._result(item, frame, obs, 'EFFECT', detail)
        elif background <= .04 and local_background <= .10 and excess <= .004 and local_excess <= .010:
            return self._result(item, frame, obs, 'NO_EFFECT', detail)
        return self._result(item, frame, obs, 'INSUFFICIENT_EVIDENCE', detail)

    def _consider_calibration(self, item, frame, obs, current, crop, duration):
        grid = int(obs.info.get('grid_frames', 4))
        # A genuinely moving or long-running controller is left alone. Two completed,
        # visually static repeats justify measuring a brief neutral baseline, not
        # classifying either previous attempt as having no effect.
        static = 0 < duration <= 2*grid and self.delta(item['before'], current) <= .004
        if not static or frame-self.calibrated_frame < 80*grid:
            self.needs_baseline = None
            return
        previous = self.needs_baseline
        self.needs_baseline = item['cmd'], current
        if previous is not None and previous[0] == item['cmd'] and self.similar(previous[1], current):
            self.calibration = frame + 3*grid, current, crop
            self.calibrated_frame = frame
            self.needs_baseline = None
            self.idle.append((frame, current, crop))

    def calibrating(self, frame):
        return self.calibration is not None and frame < self.calibration[0]

    def _result(self, item, frame, obs, status, detail):
        self.pending = None
        self.idle.clear()
        if status == 'NO_EFFECT':
            self.last_bad.append((item['cmd'], detail))
        else:
            self.last_bad.clear()
        point = item['point']
        if status == 'NO_EFFECT' and point is not None:
            target = self.target(point)
            same = self.last_dead is not None and self.last_dead[0] == target
            same = same and self.similar(self.last_dead[1], item['before'])
            if same:
                self.cooling[target] = frame + 10 * int(obs.info.get('grid_frames', 4))
                self.last_dead = None
            else:
                self.last_dead = target, item['before']
        else:
            self.last_dead = None
        return status, detail

    def consume_handoff(self):
        if self.end_confirmed:
            self.end_confirmed = False
            return 'visible GAME_OVER confirmed by the current Coach view'
        if len(self.last_bad) >= 6:
            return 'six completed NO_EFFECT programs: ' + '; '.join(
                f'{cmd} ({detail})' for cmd, detail in self.last_bad)
        return ''
