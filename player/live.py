import ast as _ast
import builtins as _builtins
import collections as _collections
import math as _math
import numpy as _np
import re
import re as _re
import sys
import sys as _sys
import time as _time
from PIL import Image
from .actions import _action_text, parse_program
from .sandbox import ScreenPoint, memory_text, _get_public, _public, _public_dir, _set_public, numeric_modules
from .tracking import _cv
from .vision import Blob, CTL_TOL, CtlState, _clamp, vision_modules

CTL_MAX_ERR = 3
CTL_SLOW_S = 0.12
CTL_MAX_LINES = 120000
CTL_RESEND_S = 1.0
CTL_SRC_MAX = 49152
CTL_STILL = 30
CTL_STILL_WARN = 15
CTL_TRACE = 50
_SAFE_BUILTINS = {k: getattr(_builtins, k) for k in (
    'abs', 'min', 'max', 'len', 'range', 'sorted', 'enumerate', 'zip', 'int', 'float', 'round', 'sum', 'any', 'all',
    'list', 'dict', 'tuple', 'set', 'bool', 'str', 'isinstance', 'reversed', 'map', 'filter', 'divmod', 'pow',
    'callable', 'next', 'iter', 'ord', 'chr', 'repr', 'format', 'frozenset', 'slice', 'hex', 'bin',
    'Exception', 'ValueError', 'IndexError', 'KeyError', 'ZeroDivisionError', 'TypeError',
    'ArithmeticError', 'OverflowError', 'NameError', 'LookupError', 'AttributeError', 'StopIteration', 'RuntimeError', 'AssertionError')}
_SAFE_BUILTINS['print'] = lambda *a, **k: None
_SAFE_BUILTINS.update(getattr=_get_public, setattr=_set_public, dir=_public_dir, hasattr=lambda obj,k: _public(k) and hasattr(obj,k),
                      type=lambda x:type(x), complex=complex, ascii=ascii, hash=hash, oct=oct, isinstance=isinstance,
                      issubclass=issubclass, bytes=bytes, bytearray=bytearray, __build_class__=__build_class__,
                      staticmethod=staticmethod, classmethod=classmethod, property=property, super=super, object=object)
_BAD_NAMES = {'eval','exec','compile','open','input','globals','locals','vars','delattr','breakpoint','exit','quit','help','memoryview'}
_MATH_NAMES = {k: getattr(_math, k) for k in dir(_math) if not k.startswith('_')}


_FIELD = _re.compile(r'^\s*\**\s*(SCREEN|SCORE_BOX|SCORE|LEARNED|PLAN|ACT|CODE)\s*\**\s*:', _re.I)
_CTL_FILE = '<controller>'


def _make_point(x, y, w=1, h=1):
    ix, iy = int(round(float(x))), int(round(float(y)))
    iw, ih = max(1, int(round(float(w)))), max(1, int(round(float(h))))
    return Blob(ix, iy, iw, ih, 1, ix, iy, ix + iw - 1, iy + ih - 1)


def _array_import(name, *args, **kwargs):
    if name in ('numpy._core._methods','numpy.core._methods','numpy._core._dtype','numpy.core._dtype'):
        return sys.modules[name]
    raise ImportError('Use the built-in np subset')


class _Budget(BaseException):
    pass


def _limited(fn, args, max_lines=CTL_MAX_LINES, seconds=CTL_SLOW_S):
    left = max_lines
    window = seconds - 0.005
    deadline = _time.perf_counter() + window
    if len(args)==1:
        args[0].budget = lambda: max(0.,min(left/max_lines,(deadline-_time.perf_counter())/window))

    def tracer(frame, event, arg):
        nonlocal left
        if frame.f_code.co_filename != _CTL_FILE:
            return None
        if event == 'exception' and arg[0] in (NameError, UnboundLocalError, AttributeError) and len(args)==1:
            args[0]._caught = f'L{frame.f_lineno}: {arg[0].__name__}: {str(arg[1])[:100]}'
        if event == 'line':
            left -= 1
            if left < 0:
                raise _Budget('too many steps (a loop that does not end?)')
        if _time.perf_counter() >= deadline:
            raise _Budget(f'controller reached its {seconds*1000:.0f} ms budget')
        return tracer
    old = _sys.gettrace()
    _sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        _sys.settrace(old)


def ctl_unlabelled_block(reply):
    if re.search(r'(?m)^install\s*\(\s*control\s*\)\s*(?:```)?\s*\Z', reply):
        return ctl_source(reply) or None
    if reply.count('```') != 2:
        return None
    match = re.search(r'(?ims)^[ \t]*```(?:python|py)[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\s*\Z', reply)
    if not match or not re.search(r'(?m)^def[ \t]+control[ \t]*\(', match[1]):
        return None
    fields = {field[1].upper() for line in reply[:match.start()].splitlines()
              if (field := _FIELD.match(line))}
    if 'CODE' in fields or not {'SCREEN', 'PLAN', 'ACT'} <= fields:
        return None
    return match[0]


def ctl_source(text):
    t = text.strip()
    in_fence = '```' in t
    if in_fence:
        parts = t.split('```')
        if len(parts) >= 2:
            t = parts[1]
            if _re.match(r'^(python|py)\b', t.lstrip(), _re.I):
                t = _re.sub(r'^\s*(?:python|py)\b', '', t, count=1, flags=_re.I)
    lines = [l.rstrip() for l in t.splitlines()]
    ctrl_idx = next((i for i, l in enumerate(lines) if l.lstrip().startswith('def control')), None)
    if ctrl_idx is None:
        return ''
    if in_fence:
        start = next((i for i, l in enumerate(lines[:ctrl_idx + 1]) if l.strip()), ctrl_idx)
    else:
        start = ctrl_idx
        while start > 0 and (not lines[start - 1].strip()
                             or _re.match(r'^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|\s+|#)', lines[start - 1])):
            if not _re.match(r'^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|#)', lines[start - 1]):
                if start < 2 or not lines[start - 1].startswith((' ', '\t')):
                    break
            start -= 1
    end = next((i for i in range(ctrl_idx + 1, len(lines)) if _FIELD.match(lines[i])), len(lines))
    body = lines[start:end]
    lead = min((len(l) - len(l.lstrip()) for l in body if l.strip()), default=0)
    body = [l[lead:] for l in body]
    while body and not body[-1].strip():
        body.pop()
    if body and _re.fullmatch(r'install\s*\(\s*control\s*\)\s*(?:#.*)?', body[-1]):
        body.pop()
    for cut in range(min(12, len(body))):
        src = '\n'.join(body[:len(body) - cut]).rstrip()
        try:
            _ast.parse(src)
            return src
        except SyntaxError:
            continue
    return '\n'.join(body)


def _ctl_lines(src):
    return [(i, l) for i, l in enumerate(src.splitlines(), 1)
            if not l.lstrip().startswith('#')]
_CTL_RETURN = ('control(s) must return an action string, e.g. "hold s+d 200", "" to keep or "DONE" to hand back. '
               's has no press/release/click/key methods. Read perception, write s.mem, return commands.')


def ctl_compile(src):
    if not src or 'def control' not in src:
        return None, 'no def control(s)'
    kept = _ctl_lines(src)
    src = '\n'.join(l for _, l in kept)
    if len(src) > CTL_SRC_MAX:
        return None, f'too long ({len(src)} characters)'
    try:
        tree = _ast.parse(src)
    except SyntaxError as e:
        line = kept[e.lineno - 1][0] if e.lineno and 0 < e.lineno <= len(kept) else e.lineno
        return None, f'syntax error line {line}: {e.msg}'
    modules = numeric_modules(controller=True)
    modules.update(vision_modules(_cv))
    for node in _ast.walk(tree):
        if isinstance(node, _ast.ExceptHandler) and node.type is None:
            node.type = _ast.copy_location(_ast.Name(id='Exception', ctx=_ast.Load()), node)
        if isinstance(node, (_ast.Import, _ast.ImportFrom)):
            if isinstance(node, _ast.ImportFrom):
                if node.level or not all(_public(x.name) for x in node.names):
                    return None, 'explicit public imports only'
                names = [node.module]
            else:
                names = [x.name for x in node.names]
            if not all(name in modules for name in names):
                return None, 'available imports: ' + ', '.join(modules)
        if isinstance(node, _ast.Attribute) and not _public(node.attr):
            return None, f'attribute {node.attr} is not allowed'
        if isinstance(node, _ast.Name) and (node.id in _BAD_NAMES or node.id.startswith('__')):
            return None, f'{node.id} is not allowed'
    def load(name, *args, **kwargs):
        if name in modules:
            return modules[name]
        return _array_import(name, *args, **kwargs)
    g = dict(_MATH_NAMES, np=modules['numpy'], math=modules['math'], random=modules['random'],
             Point=_make_point, Blob=Blob, ScreenPoint=ScreenPoint, __name__='controller', __builtins__=dict(_SAFE_BUILTINS, __import__=load))
    g['Image'] = modules['PIL'].Image
    g['set_score_box'] = lambda *args: g['s'].set_score_box(*args)
    if 'cv2' in modules: g['cv2'] = modules['cv2']
    try:
        _limited(exec, (compile(tree, _CTL_FILE, 'exec'), g), 5000)
    except BaseException as e:
        return None, f'{type(e).__name__}: {str(e)[:80]}'
    fn = g.get('control')
    if not callable(fn):
        return None, 'no def control(s)'
    fn.reads = any(isinstance(n,_ast.Name) and n.id=='look' or
                   isinstance(n,_ast.Attribute) and n.attr=='look' for n in _ast.walk(tree))
    return fn, ''


def ctl_trial(fn, src, samples, tracker):
    if getattr(fn,'reads',False):
        return '', 'Compiled. Text reads run asynchronously on new observations.'
    if not samples:
        return '', ''
    shadow = Controller(fn, src, samples[0][0])
    prev = None
    errors = []
    missing = 0
    for i, (t, view) in enumerate(samples, 1):
        text, error = shadow.call(view, prev, t, tracker)
        missing += shadow.returned_none
        if text and text.upper().startswith('DONE'):
            break
        if error:
            errors.append((i, t, error))
        elif text:
            shadow.last = text
        prev = view
    if missing == len(samples):
        return 'All trials returned None. '+_CTL_RETURN, ''
    if errors:
        last_failed = errors[-1][0] == len(samples)
        first_i, first_t, first_err = errors[0]
        msg = f'frame {first_i} of {len(samples)} (t={first_t:.1f}s): {first_err}'
        if last_failed or len(errors) >= 2 or len(errors) == len(samples):
            return msg, ''
        return '', 'Trial on earlier frame: ' + msg
    return '', ''


class Controller:

    def __init__(self, fn, src, el):
        self.fn, self.src = fn, src
        self.t0 = self.run_t0 = el
        self.ran_s = self.max_streak = 0.0
        self.keeps = self.query_calls = self.hit_calls = 0
        self.scores = []
        self.has_done = bool(_re.search(r'''['"]DONE\b''', src))
        self.cut = ''
        self.feedback_from = (el, 0)
        self.report = self.requested = ''
        self.mem, self.n, self.errors, self.still = {}, 0, 0, 0
        self.last, self.last_t, self.err, self.on, self.stopped = '', -1e9, '', True, ''
        self.trace = _collections.deque(maxlen=CTL_TRACE)
        self.last_seen = {}
        self.observation = self.inspection = self.effect = None
        self.owner = (id(self), el)
        self.first_input = None
        self.pending = None

    def pause(self, el):
        if self.pending:
            if not self.pending[1].cancel():
                self.fn = None
            self.pending = None
        if self.on:
            self.ran_s += max(0.0, el - self.run_t0)
            self.max_streak = max(self.max_streak, el - self.run_t0)

    def resume(self, el):
        self.run_t0 = el

    def review_gap(self):
        base = 16.0 if self.has_done else CTL_PLAN_EVERY_S
        return min(28.0, base * (1.8 ** min(self.keeps, 3))) if self.keeps else base

    def record_score(self, text):
        if not text or text in ('?', 'blank'):
            return
        cleaned = _re.sub(r'\b\d{1,2}:\d{2}(?::\d{2})?\b', ' ', str(text))
        m = _re.search(r'(?:(?<![A-Za-z0-9/._-])-)?\d+(?:,\d{3})*(?:\.\d+)?', cleaned)
        if not m:
            return
        try:
            val = float(m.group(0).replace(',', ''))
        except ValueError:
            return
        if _math.isfinite(val):
            self.scores.append(val)
            return True

    @staticmethod
    def score_summary(scores):
        if not scores:
            return ''
        fmt = lambda v: str(int(v)) if v == int(v) else f'{v:.2f}'.rstrip('0').rstrip('.')
        return f', OCR score {fmt(scores[0])}->{fmt(scores[-1])} (peak {fmt(max(scores))})'

    def activity(self, el):
        ran = self.ran_s + (max(0.0, el - self.run_t0) if self.on else 0.0)
        streak = max(self.max_streak, el - self.run_t0 if self.on else 0.0)
        parts = [f'ran {ran:.0f}s', f'longest uninterrupted run {streak:.0f}s']
        if self.query_calls:
            parts.append(f'raw candidates before filtering on {self.hit_calls}/{self.query_calls} queried frames')
        return ', '.join(parts)

    def summary_metrics(self, el):
        return self.activity(el) + self.score_summary(self.scores)

    def _run(self, fn, s, read):
        env = fn.__globals__
        if read:
            import copy
            s.mem = copy.deepcopy(s.mem)
            def look(*args, **kwargs):
                if fn is not self.fn:
                    raise _Budget('observation expired')
                return read(*args, **kwargs)
            s.look = env['look'] = look
        seconds = 8. if read else CTL_SLOW_S
        env['s'] = s
        try:
            if 'set_printoptions' in self.src:
                with _np.printoptions():
                    return _limited(fn, (s,), seconds=seconds)
            return _limited(fn, (s,), seconds=seconds)
        finally:
            env.pop('s',None)
            if read:
                env.pop('look',None)

    def call(self, cur, prev, el, tracker=None, held=None, busy=False, read=None, pool=None, score=None):
        if self.pending:
            s, pending = self.pending
            if not pending.done() or (busy and not s.busy):
                return '', ''
            self.pending = None
        else:
            s = CtlState(cur, prev, self.mem, el - self.t0, self.n, self.last, tracker,
                         labeler=getattr(_cv, 'connectedComponents', None), held=held, busy=busy)
            s.elapsed = el
            if s._tracker is None and prev is not None and cur is not None and prev.shape == cur.shape:
                s.dt = max(0., el - getattr(self, '_sample_time', el))
            self._sample_time = el
            if read:
                self.pending = s, pool.submit(self._run, self.fn, s, read)
                return '', ''
            pending = None
        t0 = _time.perf_counter()
        why = ''
        try:
            out = pending.result() if pending else self._run(self.fn,s,None)
        except BaseException as e:
            out, why = None, f'{type(e).__name__}: {str(e)[:100]}'
            if isinstance(e, AttributeError) and e.obj is s and e.name in ('press','release','click','key','hold','tap','keydown','keyup'):
                why += '. ' + _CTL_RETURN
            tb, line = e.__traceback__, None
            while tb:
                if tb.tb_frame.f_code.co_filename == _CTL_FILE:
                    line = tb.tb_lineno
                tb = tb.tb_next
            if line:
                kept = _ctl_lines(self.src)
                if 0 < line <= len(kept):
                    why = f'L{kept[line - 1][0]}: {why}'
        dt = _time.perf_counter() - t0
        reason = getattr(s, '_handoff', '')
        if reason and reason != self.requested:
            self.report += ('\n' if self.report else '') + f'{el:.1f}s: {reason}'
        self.requested = reason
        self.returned_none = out is None and not why
        self.n += 1
        if not why and dt > CTL_SLOW_S:
            why = f'call took {dt * 1000:.0f} ms'
        if not why and out is not None:
            try:
                out = _action_text(out)
            except (KeyError,TypeError,ValueError,RecursionError) as exc:
                why = 'invalid controller output: '+str(exc)[:120]
        self.caught = getattr(s, "_caught", "") if not why else ""
        self.last_seen = s.seen
        if s.seen:
            self.query_calls += 1
            if any(s.seen.values()):
                self.hit_calls += 1
        self.samples = s.samples
        self.focus = {q: [b for b in bs if id(b) in s.chosen] for q, bs in s.seen.items()} if s.chosen else {}
        if why:
            self.errors += 1
            self.err = why
            self.trace.append(('(error)', {q: len(b) for q, b in s.seen.items()}))
            return None, why
        out = (out or '').strip()
        line = out
        issues=[]
        self.ops = parse_program(line,issues,tap_keys=True) if line and not line.upper().startswith('DONE') else []
        if not issues or self.ops:
            if score and hasattr(s,'_score_box'):
                score(s._score_box)
            if isinstance(getattr(s, 'mem', None), dict):
                self.mem = s.mem
            self.errors = 0
        elif issues:
            self.errors += 1
            self.err = issues[0]
            return None, self.err
        if issues:
            self.err = issues[0]
        self.trace.append((line, {q: len(b) for q, b in s.seen.items()}))
        return line, ''

    def measure(self, frame, box, el, held, command, ran, started, tick):
        current = {q: self.focus.get(q) or hits for q, hits in self.last_seen.items()}
        before = self.effect
        self.effect = None
        if (started and started.get('owner') == self.owner and (started.get('single') or started.get('chord'))
                and tick is not None and started.get('start') == tick):
            queries = {q: current[q] for q in started['queries'] if current.get(q)}
            self.effect = started, frame, box, el, queries
        if (before and ran is before[0] and ran.get('ack') == 'accepted'
                and tick is not None and 0 < tick - ran['start'] <= 10
                and before[2] == box and before[1].size == frame.size and 0 < el-before[3] <= .5):
            _, prev, _, stamp, queries = before
            sent = ran['cmd']
            left, top, right, bottom = box or (0, 0, *frame.size)
            matches = []
            for key in sorted(queries, key=lambda q: q[0] != 'me'):
                hits, now = queries[key], current.get(key)
                if not sent or key[0] not in ('find', 'me') or not hits or not now:
                    continue
                a, z = hits[0], now[0]
                sites = {(round(left + _clamp(a.x+i*a.w/3,0,999)*(right-left-1)/999),
                          round(top + _clamp(a.y+j*a.h/3,0,999)*(bottom-top-1)/999))
                         for i in (-1,0,1) for j in (-1,0,1)}
                changed = sum(max(abs(v-w) for v,w in zip(prev.getpixel(p), frame.getpixel(p))) > CTL_TOL
                              for p in sites)
                matches.append(f'{key} first match ({a.x},{a.y})->({z.x},{z.y}); '
                               f'{changed}/{len(sites)} old sites changed.')
                if len(matches) == 2:
                    break
            if matches:
                scope = ' Combined input only; individual effects unknown.' if ran.get('chord') else ''
                self.response_note = (f'{stamp:.1f}->{el:.1f}s SDK accepted {sent[:50]!r}.{scope} '
                                      + ' '.join(matches)
                                      + ' Matches can differ. If motion was intended but absent, recheck target.')
        old = self.observation
        self.observation = frame, box, el, self.focus or self.last_seen, self.samples, command
        if not old or old[1] != box or old[0].size != frame.size or el - old[2] > 0.5:
            return
        before, _, t, seen, points, prior = old
        l, u, r, b = box or (0, 0, *frame.size)
        def pos(x, y):
            return round(l + x*(r-l-1)/999), round(u + y*(b-u-1)/999)
        reason = ''
        for q, blobs in seen.items():
            if q[0] not in ('find', 'me') or q not in self.last_seen:
                continue
            for obj in blobs[:3]:
                if obj.static or any(abs(o.x-obj.x) <= max(o.w,obj.w) and abs(o.y-obj.y) <= max(o.h,obj.h)
                                     for o in self.last_seen[q]):
                    continue
                x, y = _clamp(obj.x, 0, 999), _clamp(obj.y, 0, 999)
                reason = f'{q} lost nearby {obj.w}x{obj.h} match'
                break
            if reason:
                break
        patch_only = not reason
        if patch_only:
            if not self.samples or self.inspection or self.focus or len(set(points)) < 3:
                return
            changed = [(x,y) for x,y in points if max(abs(a-b) for a,b in zip(
                before.getpixel(pos(x,y)), frame.getpixel(pos(x,y)))) > CTL_TOL]
            if len(set(changed))*2 <= len(set(points)):
                return
            x, y = changed[0]
            reason = f'RGB changed at {len(changed)}/{len(points)} previous sample sites'
        cx, cy = pos(x, y)
        size = min(256, r-l, b-u)
        left, top = max(l,min(cx-size//2,r-size)), max(u,min(cy-size//2,b-size))
        rect = left, top, left+size, top+size
        if patch_only:
            gx, gy, gw, gh = rect[0], rect[1], size, size
        else:
            gw, gh = _clamp(round(obj.w*(r-l)/1000),1,r-l), _clamp(round(obj.h*(b-u)/1000),1,b-u)
            gx, gy = max(l,min(cx-gw//2,r-gw)), max(u,min(cy-gh//2,b-gh))
        grid = [frame.getpixel((gx + (2*i+1)*gw//6, gy + (2*j+1)*gh//6))
                for j in range(3) for i in range(3)]
        pair = Image.new('RGB', (size*2, size))
        for i, im in enumerate((before, frame)):
            pair.paste(im.crop(rect), (size*i, 0))
        note = (f'Controller check {t:.1f}->{el:.1f}s: {reason} at {x},{y}. '
                f'Fixed-site RGB {before.getpixel((cx,cy))}->{frame.getpixel((cx,cy))}. '
                f'Returns {prior[:55]!r}->{command[:55]!r}; SDK held at second frame {str(held)[:130]}. '
                f'Last image: same patch before | after. After RGB 3x3 over '
                f'{"patch" if patch_only else "old footprint"} row-major {grid}. '
                'Check motion, occlusion or colour change.')
        self.inspection = note, pair.resize((640,320), Image.NEAREST)

    def blind(self, count=30):
        recent = list(self.trace)[-count:]
        return (len(recent)==count and bool(recent[0][0]) and
                all(cmd==recent[0][0] and seen and not any(seen.values()) for cmd,seen in recent))

    def probe_memory(self):
        room, partial = 32768, False
        def take(x, depth=1):
            nonlocal room, partial
            room -= 3
            if room < 0 or depth > 8:
                raise ValueError
            if isinstance(x, _np.generic):
                x = x.item()
            if type(x) in (ScreenPoint, Blob):
                try: room -= len(memory_text(x))
                except RecursionError: raise ValueError
                if room < 0: raise ValueError
                return x
            if type(x) in (tuple, list):
                items = []
                for v in reversed(x):
                    try:
                        items.append(take(v, depth+1))
                    except ValueError:
                        if depth != 1 or type(x) is tuple:
                            raise
                        partial = True
                        break
                return type(x)(reversed(items))
            if type(x) is dict:
                return {take(k, depth+1): take(v, depth+1) for k,v in x.items()}
            if type(x) not in (str, int, float, bool, type(None)) or (type(x) is str and len(x)>room):
                raise ValueError
            if type(x) is float and not _math.isfinite(x):
                partial = True
                return None
            room -= len(repr(x))
            if room < 0:
                raise ValueError
            return x
        values = {}
        for key, value in self.mem.items():
            if room <= 0:
                partial = True
                break
            try:
                k = take(key)
                values[k] = take(value)
            except ValueError:
                partial = True
        return memory_text(values), partial

    def _signal(self):
        v = self.mem.get('log', self.mem or None)
        def show(x, room, depth=0):
            if x is None: return 'None'
            if type(x) in (list,tuple,dict) and depth < 5:
                left, right = {list:'[]', tuple:'()', dict:'{}'}[type(x)]
                if type(x) is tuple and len(x)==1:
                    right = ',)'
                parts = []
                room -= 1+len(right)
                for item in reversed(x.items() if type(x) is dict else x):
                    space = room - (3 if len(parts)+1 < len(x) else 0)
                    if space < 1:
                        parts.append('…')
                        break
                    if type(x) is dict:
                        key = show(item[0],space,depth+1)+': '
                        part = key+show(item[1],space-len(key),depth+1) if len(key)<space else '…'
                    else:
                        part = show(item,space,depth+1)
                    parts.append(part if len(part)<=space else '…')
                    room -= len(parts[-1])+2
                return left+', '.join(reversed(parts))+right
            if isinstance(x, (bool, _np.bool_)):
                return str(bool(x))
            if isinstance(x, (float, _np.floating)):
                return str(float(x)) if isinstance(x, float) else str(x)
            if type(x) is str:
                text = repr(x[:room]) if depth else x[:room+1]
                return text if len(text)<=room else text[:room-1]+'…'
            if isinstance(x, (int, _np.integer)):
                iv = int(x)
                return str(iv) if iv.bit_length() < 256 else '…'
            return '…'
        return show(v,320) if v is not None else ''

    def status(self, el):
        metrics = self.summary_metrics(el)
        if self.on:
            head = f'running for {el - self.t0:.0f} s ({self.n} calls; {metrics})'
        else:
            head = f'paused ({self.stopped}) after {self.n} calls ({metrics})'
        head += ' | CODE: keep '+('continues' if self.on else 'resumes')+' this program. CODE: none stops it.'
        out = [head]
        if self.report: out.append('Review requested: ' + self.report)
        if self.cut: out.append(self.cut)
        if signal := self._signal(): out.append('Program memory (self-reported): '+signal)
        if getattr(self, 'response_note', ''):
            out.append(self.response_note)
        if self.on and self.blind():
            out.append('30 identical commands with zero recorded blob hits. Check actual progress; repair targeting if stuck.')
        if self.trace:
            hits, total = _collections.Counter(), _collections.Counter()
            for _, seen in self.trace:
                for q, k in seen.items():
                    total[q] += 1
                    hits[q] += k > 0
            for q in list(total)[:8]:
                name = (f's.find({q[1]}, tol={q[2]})' if q[0] == 'find' else 's.me()' if q[0] == 'me' else
                        's.blobs()' if q[0] == 'blobs' else f's.moving(tol={q[1]})')
                if isinstance(q[-1],tuple):
                    name = name[:-1]+(', ' if not name.endswith('()') else '')+f'box={q[-1]})'
                last = self.last_seen.get(q)
                shown = (' '.join(f'{b!r} rgb({b.r},{b.g},{b.b})' for b in last[:4]) + (f' +{len(last) - 4}' if len(last) > 4 else '')
                         if last else 'nothing' if last is not None else 'not queried on last call')
                out.append(f'  {name}: nonempty before your filters in {hits[q]}/{total[q]} calls; latest raw candidates: {shown}')
            cmds = _collections.Counter(c for c, _ in self.trace)
            out.append(f'  Most common returns (last {len(self.trace)} calls, see Recent inputs for sends): '
                       + ', '.join(f'{(c or "(keep)")[:60]} x{k}' for c, k in cmds.most_common(4)))
        if self.err:
            out.append(f'  last error: {self.err}')
        if getattr(self,'caught',''):
            out.append('  Last call caught an exception and returned normally: '+self.caught)
        return '\n'.join(out)
CTL_PLAN_EVERY_S = 6.0
