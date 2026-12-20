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
from .tracking import _cv
from .vision import Blob, CTL_TOL, CtlState, _clamp, _vision_np

CTL_MAX_S = 75.0
CTL_MAX_ERR = 3
CTL_SLOW_S = 0.12
CTL_MAX_LINES = 120000
CTL_RESEND_S = 1.0
CTL_SRC_MAX = 49152
CTL_STILL = 8
CTL_TRACE = 50
_SAFE_BUILTINS = {k: getattr(_builtins, k) for k in (
    'abs', 'min', 'max', 'len', 'range', 'sorted', 'enumerate', 'zip', 'int', 'float', 'round', 'sum', 'any', 'all',
    'list', 'dict', 'tuple', 'set', 'bool', 'str', 'isinstance', 'reversed', 'map', 'filter', 'divmod', 'pow',
    'callable', 'next', 'iter', 'ord', 'chr', 'repr', 'format', 'frozenset', 'slice', 'hex', 'bin',
    'Exception', 'ValueError', 'IndexError', 'KeyError', 'ZeroDivisionError', 'TypeError',
    'ArithmeticError', 'OverflowError', 'NameError', 'LookupError', 'AttributeError', 'StopIteration', 'RuntimeError', 'AssertionError')}
_SAFE_BUILTINS['print'] = lambda *a, **k: None


def _public(name):
    return (type(name) is str and not name.startswith(('_','gi_','cr_','ag_','tb_','f_'))
            and name not in ('format_map','format','mro','tofile','fromfile','dump','dumps','ctypes','setflags','resize','data','base'))


def _get_public(obj, name, *default):
    if not _public(name):
        raise AttributeError('private or indirect attribute')
    return getattr(obj, name, *default)


def _public_dir(obj):
    return [k for k in dir(obj) if _public(k)]


def _set_public(obj, name, value):
    if not _public(name) or getattr(type(obj),'__module__','') not in ('compute','controller') and not (
            type(obj).__name__=='function' and obj.__module__ in ('controller','compute')):
        raise AttributeError('set public fields on your own objects')
    setattr(obj,name,value)
_SAFE_BUILTINS.update(getattr=_get_public, setattr=_set_public, dir=_public_dir, hasattr=lambda obj,k: _public(k) and hasattr(obj,k),
                      type=lambda x:type(x), complex=complex, ascii=ascii, hash=hash, oct=oct, isinstance=isinstance,
                      issubclass=issubclass, bytes=bytes, bytearray=bytearray, __build_class__=__build_class__,
                      staticmethod=staticmethod, classmethod=classmethod, property=property, super=super, object=object)
_BAD_NAMES = {'eval','exec','compile','open','input','globals','locals','vars','delattr','breakpoint','exit','quit','help','memoryview'}
_MATH_NAMES = {k: getattr(_math, k) for k in dir(_math) if not k.startswith('_')}


def _controller_modules():
    import math, random, collections, itertools, heapq, functools, bisect, statistics, time, cmath, copy, re, string, decimal, fractions, numbers, difflib
    from types import SimpleNamespace
    modules = {}
    for mod in (math, cmath, random, collections, itertools, heapq, bisect, statistics, re, decimal, fractions, numbers):
        names = getattr(mod, '__all__', vars(mod))
        modules[mod.__name__] = SimpleNamespace(**{k:getattr(mod,k) for k in names if _public(k)
                and k not in ('SystemRandom','namedtuple','seed','getstate','setstate')})
    modules['functools'] = SimpleNamespace(**{k:getattr(functools,k) for k in
                           'cache lru_cache partial reduce cmp_to_key cached_property total_ordering'.split()})
    modules['copy'] = SimpleNamespace(copy=copy.copy, deepcopy=copy.deepcopy)
    modules['string'] = SimpleNamespace(**{k:v for k,v in vars(string).items() if _public(k) and isinstance(v,str)})
    modules['difflib'] = SimpleNamespace(SequenceMatcher=difflib.SequenceMatcher, get_close_matches=difflib.get_close_matches)
    modules['time'] = SimpleNamespace(monotonic=time.monotonic,perf_counter=time.perf_counter)
    modules['np'] = modules['numpy'] = _vision_np()
    return modules
_FIELD = _re.compile(r'^\s*\**\s*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT|CODE)\s*\**\s*:', _re.I)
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


def _limited(fn, args, max_lines=CTL_MAX_LINES):
    left = max_lines
    deadline = _time.perf_counter() + CTL_SLOW_S - 0.005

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
            raise _Budget(f'controller reached its {CTL_SLOW_S*1000:.0f} ms budget')
        return tracer
    old = _sys.gettrace()
    _sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        _sys.settrace(old)


def ctl_unlabelled_block(reply):
    if reply.rstrip().endswith('install(control)') and not re.search(r'(?im)^\s*(?:CODE\s*:|MODE\s*:\s*turns\b)', reply):
        live = re.search(r'(?ims)^MODE:\s*live\s*\n(def control\(s\):.+?)^install\(control\)\s*\Z', reply)
        if live:
            src = live[1].strip()
            try:
                body = _ast.parse(src).body
            except SyntaxError:
                return src
            if len(body) == 1 and isinstance(body[0], _ast.FunctionDef):
                return src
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
    modules = _controller_modules()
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
             Point=_make_point, Blob=Blob, __name__='controller', __builtins__=dict(_SAFE_BUILTINS, __import__=load))
    try:
        _limited(exec, (compile(tree, _CTL_FILE, 'exec'), g), 5000)
    except BaseException as e:
        return None, f'{type(e).__name__}: {str(e)[:80]}'
    fn = g.get('control')
    if not callable(fn):
        return None, 'no def control(s)'
    return fn, ''


def ctl_trial(fn, src, samples, tracker):
    if not samples:
        return ''
    shadow = Controller(fn, src, samples[0][0])
    prev = None
    error = ''
    missing = 0
    for t, view in samples:
        text, error = shadow.call(view, prev, t, tracker)
        missing += shadow.returned_none
        if text and not text.upper().startswith('DONE') and not parse_program(text):
            error = 'unreadable command ' + text[:60]
        if error:
            shadow = Controller(fn, src, t)
        elif text:
            shadow.last = text
        prev = view
    return 'All trials returned None. ' + _CTL_RETURN if missing == len(samples) else error


class Controller:

    def __init__(self, fn, src, el):
        self.fn, self.src = fn, src
        self.t0 = self.renewed = el
        self.cut = ''
        self.feedback_from = (el, 0)
        self.mem, self.n, self.errors, self.still = {}, 0, 0, 0
        self.last, self.last_t, self.err, self.on, self.stopped = '', -1e9, '', True, ''
        self.trace = _collections.deque(maxlen=CTL_TRACE)
        self.last_seen = {}
        self.observation = self.inspection = self.effect = None
        self.owner = (id(self), el)
        self.frozen_frame = None

    def call(self, cur, prev, el, tracker=None):
        s = CtlState(cur, prev, self.mem, el - self.t0, self.n, self.last, tracker,
                     labeler=getattr(_cv, 'connectedComponents', None))
        if s._tracker is None and prev is not None:
            s.dt = max(0., el - getattr(self, '_sample_time', el))
        self._sample_time = el
        t0 = _time.perf_counter()
        why = ''
        try:
            if 'set_printoptions' in self.src:
                with _np.printoptions():
                    out = _limited(self.fn, (s,))
            else:
                out = _limited(self.fn, (s,))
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
        if not line or line.upper().startswith('DONE') or parse_program(line,issues):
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
                'Check motion, occlusion or colour change. '
                'If tracking failed, revise the detector from this evidence and keep working logic.')
        self.inspection = note, pair.resize((640,320), Image.NEAREST)

    def blind(self, count=30):
        recent = list(self.trace)[-count:]
        return (len(recent)==count and bool(recent[0][0]) and
                all(cmd==recent[0][0] and seen and not any(seen.values()) for cmd,seen in recent))

    def _signal(self):
        v = self.mem.get('log')
        def scalar(x, depth=0):
            if x is None: return "None"
            if depth<3 and type(x) in (list,tuple,dict):
                if type(x) is dict:
                    from itertools import islice
                    return '{'+', '.join(scalar(k,3)+'='+scalar(y,depth+1) for k,y in islice(x.items(),5))+'}'
                return '['+', '.join(scalar(y,depth+1) for y in x[-6:])+']'
            if type(x) is float:
                return str(round(x,2))
            if type(x) is str:
                return x[:64]
            if type(x) in (bool, float) or type(x) is int and x.bit_length()<256:
                return str(x)
            return '…'
        return scalar(v)[:200] if v is not None else ''

    def status(self, el):
        if self.on:
            head = f'running for {el - self.t0:.0f} s ({self.n} calls)'
        else:
            recovery = 'CODE: keep resumes it'
            if self.stopped == 'frozen screen':
                recovery += ' once the screen changes'
            head = f'paused ({self.stopped}) after {self.n} calls; {recovery}'
        out = [head]
        if self.cut: out.append(self.cut)
        if 'log' in self.mem: out.append('Last s.mem log: '+self._signal())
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
                        f's.moving(tol={q[1]})')
                last = self.last_seen.get(q)
                shown = (' '.join(f'{b!r} rgb({b.r},{b.g},{b.b})' for b in last[:4]) + (f' +{len(last) - 4}' if len(last) > 4 else '')
                         if last else 'nothing')
                out.append(f'  {name}: found something in {hits[q]} of the last {total[q]} calls; last call: {shown}')
            cmds = _collections.Counter(c for c, _ in self.trace)
            out.append(f'  Controller returns (last {len(self.trace)} calls, see Recent inputs for sends): '
                       + ', '.join(f'{(c or "(keep)")[:60]} x{k}' for c, k in cmds.most_common(4)))
        if self.err:
            out.append(f'  last error: {self.err}')
        if getattr(self,'caught',''):
            out.append('  Last call caught an exception and returned normally: '+self.caught)
        return '\n'.join(out)
CTL_PLAN_EVERY_S = 6.0
