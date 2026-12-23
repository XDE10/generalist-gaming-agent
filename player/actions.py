import ast as _ast
import dataclasses
import json
import numpy as np
import re
from gga.protocol import Action, normalize_key
from .vision import _clamp

try:
    from gga.protocol import NAMED_KEYS as _NAMED_KEYS
    NAMED_KEYS = {str(k) for k in _NAMED_KEYS}
except Exception:
    NAMED_KEYS = set()
NAMED_LOWER = {k.lower(): k for k in NAMED_KEYS}
TRAIL_HOLD_MS = 1600
_ALIAS = {
    'space': 'Space', 'spacebar': 'Space', 'enter': 'Enter', 'return': 'Enter', 'esc': 'Escape',
    'escape': 'Escape', 'tab': 'Tab', 'shift': 'Shift', 'shiftleft': 'Shift', 'lshift': 'Shift',
    'ctrl': 'Control', 'control': 'Control', 'controlleft': 'Control', 'alt': 'Alt', 'backspace': 'Backspace',
    'delete': 'Delete', 'del': 'Delete', 'up': 'ArrowUp', 'arrowup': 'ArrowUp', 'uparrow': 'ArrowUp',
    'down': 'ArrowDown', 'arrowdown': 'ArrowDown', 'downarrow': 'ArrowDown', 'left': 'ArrowLeft',
    'arrowleft': 'ArrowLeft', 'leftarrow': 'ArrowLeft', 'right': 'ArrowRight', 'arrowright': 'ArrowRight',
    'rightarrow': 'ArrowRight', 'pageup': 'PageUp', 'pagedown': 'PageDown', 'home': 'Home', 'end': 'End',
    'insert': 'Insert', '↑': 'ArrowUp', '↓': 'ArrowDown', '←': 'ArrowLeft', '→': 'ArrowRight',
}
_LMB = {'mouse', 'lmb', 'mouseleft', 'leftmouse', 'leftclick', 'mouse1', 'leftbutton', 'lclick'}
_RMB = {'rmb', 'mouseright', 'rightmouse', 'rightclick', 'mouse2', 'rightbutton'}
_NUM = re.compile(r'^-?\d+(?:\.\d+)?$')


def norm_key(tok):
    t = tok.strip().strip('"\'`.,:[]{}()')
    literal = re.fullmatch(r'ascii([2-7][0-9a-f])', t, re.I)
    if literal:
        value = int(literal[1], 16)
        if value <= 0x7e:
            return normalize_key(chr(value))
        return None
    if t != '*':
        t = t.strip('*')
    if not t:
        return None
    low = t.lower()
    if low in _ALIAS:
        k = _ALIAS[low]
    elif len(t) == 1 and t.isascii() and t.isprintable():
        k = low if t.isalpha() else t
    elif low in NAMED_LOWER:
        k = NAMED_LOWER[low]
    elif re.fullmatch(r'f\d{1,2}', low):
        k = low.upper()
    elif re.fullmatch(r'key[a-z]', low):
        k = low[3]
    elif re.fullmatch(r'digit\d', low):
        k = low[5]
    else:
        return None
    if len(k)==1:
        return k if ' ' <= k <= '~' else None
    return NAMED_LOWER.get(k.lower()) if NAMED_KEYS else (k if k in _ALIAS.values() else None)
_VERBS = {'click', 'lclick', 'rclick', 'rightclick', 'dblclick', 'doubleclick', 'clicks', 'move', 'hover', 'aim',
          'drag', 'swipe', 'scroll', 'wheel', 'tap', 'press', 'key', 'hold', 'keys', 'wait', 'sleep', 'idle', 'clear', 'type', 'skip', 'noop'}
_LITERAL_TAP = re.compile(
    r"""(?im)(^|[;|][ \t]*)((?:tap|press|key)[ \t]+)(?:"([ -~])"|'([ -~])'|`([ -~])`|([!-~]))"""
    r"(?=(?:[ \t]+\d+)?[ \t]*(?:[;|]|$))"
)


def _command_line(line):
    line = re.sub(r'^[*-][ \t]+', '', line.strip())
    if line.startswith('**') and line.endswith('**'):
        line = line[2:-2].strip()
    if line.startswith('`') and line.endswith('`'):
        line = line[1:-1].strip()
    return line


def _pick_line(text):
    m = re.search(r'\bACT[ \t]*\*{0,2}[ \t]*(?::\*{0,2})[ \t]*([^\r\n]*)', text)
    if m and m.group(1).strip():
        return _command_line(m.group(1))
    for raw in text.splitlines():
        line = _command_line(raw)
        words = line.replace(';', ' ').split()
        if words and words[0].lower().rstrip(':') in _VERBS:
            return line
    return _command_line(text.splitlines()[0]) if text.strip() else ''


def _action_text(obj, depth=0):
    if depth > 5:
        raise ValueError('nested action list')
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, (list,tuple)):
        if obj and isinstance(obj[0],str) and obj[0].lower() in _VERBS and all(isinstance(v,(str,int,float)) for v in obj[1:]) and len(obj)>1 and not any(isinstance(v,str) and v.split(' ')[0].lower() in _VERBS for v in obj[1:]):
            return ' '.join(map(str,obj))
        return '; '.join(_action_text(x, depth+1) for x in obj)
    if not isinstance(obj,dict):
        raise ValueError('expected an action string, dict or list')
    d = {str(k).lower():v for k,v in obj.items()}
    op = str(d.get('op') or d.get('action') or d.get('tool') or d.get('type') or '').lower()
    if not op and len(d)==1:
        k,v = next(iter(d.items()))
        if k in ('actions','steps','sequence','cmd','command'):
            return _action_text(v,depth+1)
        if k in _VERBS:
            if isinstance(v,dict):
                return _action_text(dict(v,op=k),depth+1)
            return k+' '+(' '.join(map(str,v)) if isinstance(v,(tuple,list)) else str(v))
    if 'params' in d and isinstance(d['params'],dict):
        d.update(d['params'])
    if op=='sequence':
        return _action_text(d['steps'],depth+1)
    op = {'press_key':'tap','hold_keys':'hold','mouse_move':'move','mouse_click':'click'}.get(op,op)
    if 'mouse' in d:
        if isinstance(d['mouse'],(list,tuple,dict)):
            d.setdefault('xy',d['mouse'])
        if d['mouse']:
            d.setdefault('button','left' if not isinstance(d['mouse'],str) else d['mouse'])
    if not op and ('keys' in d or 'buttons' in d or 'button' in d):
        op='hold'
    if op not in _VERBS:
        raise ValueError('unknown action '+repr(op))
    if op in ('tap','press','key') and ('x' in d or 'xy' in d) and not ('key' in d or 'keys' in d):
        op='click'
    xy=d.get('xy',d.get('from',d.get('pos')))
    if xy is None and any(k in d for k in ('x','x1','y','y1')):
        xy=(d.get('x',d.get('x1')), d.get('y',d.get('y1')))
    def point(v):
        if isinstance(v,dict):
            v=(v['x'],v['y'])
        if not isinstance(v,(list,tuple)) or len(v)!=2 or not all(_NUM.fullmatch(str(k)) for k in v):
            raise ValueError('expected x,y in 0..999')
        return list(map(str,v))
    args=[]
    ms=d.get('duration_ms',d.get('ms',d.get('duration')))
    if op in ('hold','keys','tap','press','key'):
        def many(v):
            return list(v) if isinstance(v,(tuple,list)) else [v] if v is not None else []
        chord=list(map(str,many(d.get('keys',d.get('key')))))
        buttons=many(d.get('buttons',d.get('button')))
        for b in buttons:
            name=str(b).lower()
            if name not in _LMB | _RMB | {'left','right'}:
                raise ValueError('unknown mouse button '+name)
            chord.append('RMB' if name in _RMB or name=='right' else 'Mouse')
        if not chord:
            if xy is not None and not buttons:
                op='move'
            elif ms is not None:
                op='wait'
            else:
                raise ValueError('missing keys or buttons')
        else:
            args.append('+'.join(chord))
    if op=='click':
        button=str(d.get('button',d.get('b','left'))).lower()
        if button in _RMB or button=='right':
            op='rclick'
        elif button!='left' and button not in _LMB:
            raise ValueError('unknown click button '+button)
    if xy is not None:
        args.extend(point(xy))
    if op in ('drag','swipe'):
        args.extend(point(d.get('xy2',d.get('to',(d.get('x2'),d.get('y2'))))))
    if op in ('scroll','wheel'):
        args.append(str(d['dy']))
    if op in ('tap','key','press','clicks','click') and ('count' in d or 'n' in d):
        if op=='click': op='clicks'
        args.append(str(d.get('count',d.get('n'))))
    if op=='type':
        args.append(str(d['text']))
    if ms is not None:
        if op not in ('wait','idle','sleep','move','aim','hover','hold','keys','drag','swipe'):
            raise ValueError('duration requires a timed command')
        args.append(str(ms))
    return ' '.join([op]+args)


def parse_program(text, issues=None, *, tap_keys=False):
    def problem(reason):
        if issues is not None:
            issues.append(reason[:175])
    try:
        if isinstance(text,str):
            raw=text.strip()
            if raw.startswith(('{','[')):
                try:
                    text=json.loads(raw)
                except ValueError:
                    text=_ast.literal_eval(raw)
        line=_action_text(text)
    except (KeyError,ValueError,TypeError,SyntaxError,RecursionError) as exc:
        problem('Invalid action: '+str(exc))
        return []
    lines=[_command_line(r) for r in line.splitlines() if r.strip()]
    if len(lines)>1 and all(re.split(r'[ (:]',r,1)[0].lower() in _VERBS for r in lines):
        line='; '.join(lines)
    else:
        line=_pick_line(line)
    if line.startswith(('{','[')) and isinstance(text,str) and line!=text.strip():
        return parse_program(line,issues,tap_keys=tap_keys)
    ops = []
    line = _LITERAL_TAP.sub(
        lambda m: m[1] + m[2] + f'ascii{ord(next(c for c in m.groups()[2:] if c is not None)):02x}',
        line,
    )
    for part in re.split(r'[;|]', line):
        part=part.strip()
        part=re.sub(r'^taps\b','tap',part,flags=re.I)
        if len(part)==1 and part.isascii() and part.isprintable() and (';' in line or '|' in line):
            part=f'tap ascii{ord(part):02x}'
        if part.lower()=='stop' and (';' in line or '|' in line):
            problem('Ambiguous stop omitted; use wait 0 to release or DONE to hand back.')
            continue
        if not part:
            continue
        if not re.match(r'type\b',part,re.I):
            part=re.sub(r'^(\w+)\((.*)\)$',r'\1 \2',part)
            part=re.sub(r'(?i)^(hold|keys|tap|press)\s+\[([^]]+)\]',lambda m:m[1]+' '+'+'.join(
                k.strip(" '\"") for k in m[2].split(',')),part)
            part=re.sub(r'\s*\+\s*','+',part) if re.search(r'\w\s*\+\s*\w',part) else part
            part=re.sub(r'(?i)(?<!\w)(\d+(?:\.\d+)?)\s*(ms|msec|seconds?|secs?|s)\b$',
                        lambda m:str(round(float(m[1])*(1 if m[2].lower().startswith('m') else 1000))),part)
            part=re.sub(r'(?i)\b(?:duration_ms|duration|ms|key|keys|button|x[12]?|y[12]?)\s*=\s*','',part)
        try:
            parsed = _parse_op(part,tap_keys)
        except (ValueError, OverflowError, IndexError):
            parsed = []
        if not parsed:
            problem('Not sent at '+repr(part[:90])+'; check command, keys, x/y or duration. Remaining steps not sent.')
            break
        ops.extend(parsed)
    return ops


def _parse_op(part,tap_keys=False):
    ops = []
    keyboard = re.match(r'^\s*(?:tap|press|key|hold|keys)\b', part, re.I)
    separators = r'[,()]|(?<=\w)=|=(?=\w)' if keyboard else r'[,()=]'
    toks = re.sub(separators, ' ', part).split()
    if not toks:
        return []
    verb = toks[0].lower().rstrip(':')
    args = toks[1:]
    if tap_keys and not args and verb not in _VERBS and re.fullmatch(r'\w+',part) and (key:=norm_key(part)):
        return [dict(op='tap',key=key,n=1)]
    if verb!='type' and any(arg.lower()=='cell' for arg in args):
        raise ValueError('cell needs a board')
    if verb=='click' and args and args[-1].lower() in ('right','left','rmb','lmb'):
        verb='rclick' if args.pop().lower() in ('right','rmb') else 'click'
    if verb=='click' and args and args[0].lower() in ('right','left','rmb','lmb'):
        verb='rclick' if args.pop(0).lower() in ('right','rmb') else 'click'
    if (verb in ('hold','keys') and len(args)>=3 and _NUM.fullmatch(args[1])
            and any(k.lower() in _LMB | _RMB for k in args[0].split('+'))):
        y, plus, extra = args[2].partition('+')
        if plus and _NUM.fullmatch(y) and all(norm_key(k) for k in extra.split('+')):
            args[0] += '+'+extra
            args[2] = y
    if keyboard:
        if not args:
            return []
        i=1
        while i<len(args) and not _NUM.match(args[i]):
            if not all(norm_key(k) or k.lower() in _LMB|_RMB for k in args[i].split('+')):
                break
            i+=1
        args=['+'.join(args[:i])]+args[i:]
        if any(not _NUM.match(k) for k in args[1:]):
            return []
        if verb in ('tap','key','press') and any(k.lower() in _LMB|_RMB for k in args[0].split('+')):
            if len(args)==3 and args[0].lower() in _LMB|_RMB:
                return [{'op':'click','xy':tuple(_clamp(int(float(k)),0,999) for k in args[1:]),'b':'right' if args[0].lower() in _RMB else 'left'}]
            verb='hold'
            if len(args) in (1,3): args.append('120')
    if verb in ('hold', 'keys') and args[0] in '0123456789' and len(args[0]) == 1:
        args[0] = f'ascii{ord(args[0]):02x}'
    nums = [float(a) for a in args if _NUM.match(a)]
    words = [a for a in args if not _NUM.match(a)]
    if keyboard and ((verb in ('tap','press','key') and len(nums)>1 and words)
                     or (verb in ('hold','keys') and len(nums)>3)):
        return []
    xy = lambda i=0: (_clamp(int(nums[i]), 0, 999), _clamp(int(nums[i + 1]), 0, 999))
    try:
        if verb in ('click', 'lclick') and len(nums) >= 2:
            ops.append({'op': 'click', 'xy': xy(), 'b': 'left'})
        elif verb in ('rclick', 'rightclick') and len(nums) >= 2:
            ops.append({'op': 'click', 'xy': xy(), 'b': 'right'})
        elif verb in ('dblclick', 'doubleclick') and len(nums) >= 2:
            ops.append({'op': 'clicks', 'xy': xy(), 'n': 2})
        elif verb == 'clicks' and len(nums) >= 2:
            n = int(nums[2]) if len(nums) >= 3 else 10
            ops.append({'op': 'clicks', 'xy': xy(), 'n': _clamp(n, 1, 40)})
        elif verb in ('move', 'hover', 'aim') and len(nums) >= 2:
            ms = int(nums[2]) if len(nums) >= 3 else 0
            ops.append({'op': 'move', 'xy': xy(), 'ms': _clamp(ms, 0, 3000)})
        elif verb in ('drag', 'swipe') and len(nums) >= 4:
            op={'op':'drag','xy':xy(0),'xy2':xy(2)}
            if len(nums)>4: op['ms']=_clamp(int(nums[4]),0,3000)
            ops.append(op)
        elif verb in ('scroll', 'wheel') and len(nums) >= 3:
            dy = int(_clamp(int(nums[2]), -2000, 2000))
            if dy != 0:
                ops.append({'op': 'scroll', 'xy': xy(0), 'dy': dy})
        elif verb in ('tap', 'press', 'key'):
            if args and len(args[0]) == 1 and args[0] in '0123456789':
                keys = [args[0]]
                counts = nums[1:]
            else:
                keys = [norm_key(k) for w in words for k in w.split('+')]
                if not all(keys):
                    return []
                counts = nums
            if len(keys) == 1:
                n = _clamp(int(counts[0]), 1, 20) if counts else 1
                ops.append({'op': 'tap', 'key': keys[0], 'n': n})
            elif keys:
                ops.append({'op': 'hold', 'keys': keys, 'buttons': [], 'xy': None, 'ms': 120})
        elif verb in ('hold', 'keys') or (verb not in _VERBS and norm_key(toks[0]) and len(toks[0]) > 1):
            if verb not in ('hold', 'keys'):
                if words:
                    return []
                words = [toks[0]]
            keys, buttons = [], []
            for w in words:
                if w.startswith('+') and w[1:].lower() in _LMB | _RMB and len(nums) >= 2:
                    w = w[1:]
                for k in w.split('+'):
                    lk = k.lower().strip()
                    if lk in _LMB:
                        buttons.append('left')
                    elif lk in _RMB:
                        buttons.append('right')
                    else:
                        nk = norm_key(k)
                        if not nk and re.fullmatch(r'[ad][ws]|[ws][ad]',lk):
                            keys.extend(ch for ch in lk if ch not in keys)
                            continue
                        if not nk:
                            raise ValueError('invalid key in chord')
                        if nk not in keys:
                            keys.append(nk)
            pos, ms = None, None
            if len(nums) >= 3:
                pos, ms = xy(), int(nums[2])
            elif len(nums) == 2:
                pos = xy()
            elif len(nums) == 1:
                ms = int(nums[0])
            if keys or buttons:
                ops.append({'op': 'hold', 'keys': keys, 'buttons': sorted(set(buttons)), 'xy': pos,
                            'ms': None if ms is None else _clamp(ms, 0, 3000)})
        elif verb in ('wait', 'sleep', 'idle'):
            ops.append({'op': 'wait', 'ms': max(0, int(nums[0]) if nums else 300)})
        elif verb == 'clear':
            ops.append({'op': 'clear'})
        elif verb == 'type':
            txt = part.split(None, 1)[1].strip().strip('"\'') if len(part.split(None, 1)) > 1 else ''
            if txt:
                ops.append({'op': 'type', 'text': txt[:30]})
        elif verb in ('skip', 'noop'):
            ops.append({'op': 'wait', 'ms': 300})
    except (ValueError, IndexError):
        return []
    return ops


def fmt_program(ops):
    out = []
    for o in ops:
        k = o['op']
        if k == 'click':
            out.append(f"{'click' if o['b'] == 'left' else 'rclick'} {o['xy'][0]} {o['xy'][1]}")
        elif k == 'clicks':
            out.append(f"clicks {o['xy'][0]} {o['xy'][1]} {o['n']}")
        elif k == 'move':
            out.append(f"move {o['xy'][0]} {o['xy'][1]}" + (f" {o['ms']}" if o['ms'] else ''))
        elif k == 'drag':
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}" + (f" {o['ms']}" if 'ms' in o else ''))
        elif k == 'scroll':
            out.append(f"scroll {o['xy'][0]} {o['xy'][1]} {o['dy']}")
        elif k == 'clear':
            out.append("clear")
        elif k == 'tap':
            out.append(f"tap {o['key']}" + (f" {o['n']}" if o['n'] > 1 else ''))
        elif k == 'hold':
            ks = '+'.join(o['keys'] + [{'left':'Mouse','right':'RMB'}[b] for b in o['buttons']])
            s = f"hold {ks}"
            if o['xy']:
                s += f" {o['xy'][0]} {o['xy'][1]}"
            if o['ms'] is not None:
                s += f" {o['ms']}"
            out.append(s)
        elif k == 'wait':
            out.append(f"wait {o['ms']}")
        elif k == 'type':
            out.append(f"type {o['text']}")
    return '; '.join(out)


def _as_dict(t):
    if isinstance(t, dict):
        return t
    if hasattr(t, 'model_dump'):
        return t.model_dump()
    if dataclasses.is_dataclass(t):
        return dataclasses.asdict(t)
    return dict(getattr(t, '__dict__', {}))


class ToolTable:
    def __init__(self, tools):
        self.schemas = {}
        for t in tools or []:
            d = _as_dict(t)
            name = d.get('name') or getattr(t, 'name', None)
            schema = d.get('parameters') or d.get('input_schema') or d.get('schema') or d.get('params') or {}
            if name:
                self.schemas[str(name)] = schema if isinstance(schema, dict) else {}
        self.has = lambda n: (not self.schemas) or n in self.schemas
        seq = self.schemas.get('sequence', {})
        steps = (seq.get('properties') or {}).get('steps') or {}
        items = steps.get('items') or {}
        self.step_fields = set((items.get('properties') or {}).keys())
        self.max_steps = int(steps.get('maxItems') or 200)
        dur = (items.get('properties') or {}).get('duration_ms') or {}
        self.max_dur = int(dur.get('maximum') or 10000)

    def props(self, name):
        return set(((self.schemas.get(name) or {}).get('properties') or {}).keys())


def _target_vacated(before, now, xy):
    def patch(im, x, y):
        a, b = round(x*im.width/999), round(y*im.height/999)
        return np.asarray(im.crop((a-16,b-16,a+16,b+16)).convert("L"), np.int16)
    a, b = (patch(im, *xy) for im in (before, now))
    return a.std() > 12 and b.std() <= 12 and np.abs(a-b).mean() > 16


def _turn_batch(ops, table, seq):
    if not seq or not table.has('sequence') or ops[0]['op'] == 'scroll':
        return ops[:1], ops[1:] or None
    nsteps = 1
    batch = []
    contact = False
    for i, op in enumerate(ops):
        if op['op'] in ('click', 'clicks', 'drag'):
            if contact:
                break
            contact = True
        if op['op'] == 'scroll':
            break
        if op['op'] == 'hold' and op['ms'] is None and i+1 < len(ops):
            op = dict(op, ms=300)
        probe = Compiler(1000, 1000, table, None)
        steps = probe.sequence([op]).params['steps'][:-1]
        if not steps or nsteps+len(steps)>table.max_steps:
            break
        batch.append(op)
        nsteps += len(steps)
    return batch, ops[len(batch):] or None


class Compiler:
    def __init__(self, W, H, table, pointer, box=None):
        self.W, self.H, self.t = W, H, table
        self.box = box or (0, 0, W, H)
        px, py = pointer if pointer else (W // 2, H // 2)
        self.px, self.py = int(_clamp(px, 0, max(0, W - 1))), int(_clamp(py, 0, max(0, H - 1)))
        self.sent = 0
        self.committed_ms = 0

    def pix(self, xy):
        x0, y0, x1, y1 = self.box
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        rx = int(round(x0 + xy[0] * (bw - 1) / 999))
        ry = int(round(y0 + xy[1] * (bh - 1) / 999))
        return (int(_clamp(rx, 0, max(0, self.W - 1))), int(_clamp(ry, 0, max(0, self.H - 1))))

    def single(self, o):
        t = self.t
        if o['op'] == 'click' and t.has('click'):
            x, y = self.pix(o['xy'])
            p = {'x': x, 'y': y}
            if o['b'] != 'left':
                if 'button' not in t.props('click'):
                    return None
                p['button'] = o['b']
            self.px, self.py = x, y
            return Action('click', p)
        if o['op'] == 'tap' and o['n'] == 1 and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'move' and not o['ms'] and t.has('move'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('move', {'x': x, 'y': y})
        if o['op'] == 'drag' and t.has('drag'):
            props = t.props('drag')
            (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
            if {'x', 'y', 'x2', 'y2'} <= props:
                self.px, self.py = x2, y2
                return Action('drag', {'x': x1, 'y': y1, 'x2': x2, 'y2': y2})
            if {'x1', 'y1', 'x2', 'y2'} <= props:
                self.px, self.py = x2, y2
                return Action('drag', {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
        if o['op'] == 'scroll' and t.has('scroll'):
            props = t.props('scroll')
            req = set((t.schemas.get('scroll') or {}).get('required') or ())
            x, y = self.pix(o['xy'])
            p = {}
            if not props or 'x' in props:
                p['x'], p['y'] = x, y
            if not props or 'delta_y' in props:
                p['delta_y'] = int(o['dy'])
            elif 'dy' in props:
                p['dy'] = int(o['dy'])
            if 'delta_x' in req:
                p['delta_x'] = 0
            elif 'dx' in req:
                p['dx'] = 0
            if p:
                self.px, self.py = x, y
                return Action('scroll', p)
        return None

    def sequence(self, ops):
        steps, total, open_ms = [], 0, 0
        cap = self.t.max_steps - 1

        def add(keys, buttons, ms, pos=None):
            nonlocal total
            if len(steps) >= cap:
                return
            if pos is not None:
                self.px, self.py = pos
            ms = int(_clamp(ms, 0, self.t.max_dur))
            steps.append({'keys': list(keys), 'buttons': list(buttons), 'x': self.px, 'y': self.py,
                          'duration_ms': ms})
            total += ms

        for i, o in enumerate(ops):
            if len(steps) >= cap:
                break
            k = o['op']
            cost = {'click':3, 'clicks':1+2*o.get('n',1), 'drag':10, 'tap':2*o.get('n',1),
                    'clear':20, 'type':2*len(o.get('text',''))}.get(k,1)
            if k == 'wait':
                cost = max(1, (o['ms'] + self.t.max_dur - 1) // self.t.max_dur)
            if len(steps)+cost>cap:
                break
            self.sent = i + 1
            last = i == len(ops) - 1
            if k == 'click':
                xy = self.pix(o['xy'])
                apart = not last and ops[i+1]['op'] == 'click' and self.pix(ops[i+1]['xy']) != xy
                add([], [], 10 if apart else 20, xy)
                add([], [o['b']], 50)
                add([], [], 50 if apart else 40)
            elif k == 'clicks':
                add([], [], 20, self.pix(o['xy']))
                for _ in range(o['n']):
                    add([], ['left'], 30); add([], [], 30)
            elif k == 'move':
                add([], [], max(40, o['ms']), self.pix(o['xy']))
            elif k == 'drag':
                (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
                ms=o.get('ms',300)
                add([], [], 30, (x1, y1)); add([], ['left'], ms//5, (x1, y1))
                for j in range(1, 7):
                    add([], ['left'], (j+2)*ms//10-(j+1)*ms//10, (x1 + (x2 - x1) * j // 6, y1 + (y2 - y1) * j // 6))
                add([], ['left'], ms-ms*8//10, (x2, y2)); add([], [], 30)
            elif k == 'tap':
                for _ in range(o['n']):
                    add([o['key']], [], 70); add([], [], 40)
            elif k == 'hold':
                ms = o['ms'] if o['ms'] is not None else (TRAIL_HOLD_MS if last else 300)
                if last and o['ms'] is None:
                    open_ms = ms
                add(o['keys'], o['buttons'], ms, self.pix(o['xy']) if o['xy'] else None)
            elif k == 'wait':
                for j in range(cost):
                    add([], [], o['ms'] - j*self.t.max_dur)
            elif k == 'scroll':
                add([], [], 30, self.pix(o['xy']))
                skey = 'PageDown' if o['dy'] >= 0 else 'PageUp'
                if not NAMED_KEYS or skey in NAMED_KEYS:
                    add([skey], [], 60); add([], [], 30)
            elif k == 'clear':
                ctrl = 'Control' if (not NAMED_KEYS or 'Control' in NAMED_KEYS) else None
                bs = 'Backspace' if (not NAMED_KEYS or 'Backspace' in NAMED_KEYS) else None
                if ctrl and bs:
                    add([ctrl, 'a'], [], 45); add([], [], 20); add([bs], [], 45); add([], [], 20)
                if bs:
                    for _ in range(8):
                        add([bs], [], 25); add([], [], 15)
            elif k == 'type':
                for ch in o['text']:
                    key = 'Space' if ch == ' ' else (ch.lower() if ch.isalpha() else ch)
                    add([key], [], 50); add([], [], 30)
        if not steps:
            return Action('skip')
        steps.append({'keys': [], 'buttons': [], 'x': self.px, 'y': self.py, 'duration_ms': 0})
        self.committed_ms = max(0, total - open_ms)
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        return Action('sequence', {'steps': steps})

    def fallback(self, o):
        a = self.single(o)
        if a is not None:
            return a
        t = self.t
        if o['op'] in ('click', 'clicks') and t.has('click'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('click', {'x': x, 'y': y})
        if o['op'] == 'tap' and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'hold' and o['keys']:
            props = t.props('hold_keys')
            if 'hold_keys' in t.schemas and 'keys' in props:
                p = {'keys': o['keys']}
                for name in ('duration_ms', 'ms', 'duration'):
                    if name in props:
                        p[name] = o['ms'] if o['ms'] is not None else TRAIL_HOLD_MS
                return Action('hold_keys', p)
            if t.has('press_key'):
                return Action('press_key', {'key': o['keys'][0]})
        if o['op'] == 'hold' and o['xy'] and t.has('click'):
            x, y = self.pix(o['xy'])
            return Action('click', {'x': x, 'y': y})
        return Action('skip')

    def compile(self, ops, use_sequence):
        self.sent = 0
        if not ops:
            return Action('skip')
        end = next((i for i,o in enumerate(ops) if o['op'] == 'scroll'), len(ops))
        if not end or not use_sequence or not self.t.has('sequence'):
            action = self.fallback(ops[0])
            self.sent = int(action.tool != 'skip')
            return action
        if end == 1 and ops[0]['op'] != 'drag':
            a = self.single(ops[0])
            if a is not None:
                self.sent = 1
                return a
        if end < len(ops) and ops[end-1]['op'] == 'hold' and ops[end-1]['ms'] is None:
            ops = ops[:end-1] + [dict(ops[end-1], ms=300)]
        return self.sequence(ops[:end])


def _refusal(last):
    if last is None:
        return ''
    d = last if isinstance(last, dict) else _as_dict(last)
    if not d:
        s = str(last)
        return s[:160] if re.search(r'refus|invalid|error', s, re.I) else ''
    ok = d.get('ok', True)
    err = d.get('error') or d.get('reason') or ''
    if ok is False or err:
        return str(err or 'refused')[:160]
    return ''
COMMIT_MAX_S = 1.5


def apply_receipt(ran, entry, receipt):
    if ran:
        if receipt.get('dropped'):
            ran['ack'] = 'dropped'
            if 'board' in ran:
                ran['accepted'] = False
        if entry is not None and receipt.get('replaced'):
            ran['replaced'] = True
    if entry is None:
        return
    if receipt.get('notice') or receipt.get('tool') != entry['tool']:
        entry['ack'] = 'unconfirmed'
    elif receipt.get('ok') is True:
        entry['ack'] = 'accepted'
        entry['start'] = receipt.get('frame')
    else:
        entry['ack'] = 'refused' if receipt.get('ok') is False else 'unconfirmed'
    entry['run_frame'] = receipt.get('run_frame')
    if 'board' in entry:
        entry['accepted'] = entry['ack'] == 'accepted' and not receipt.get('dropped')
