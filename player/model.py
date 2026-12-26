import ast as _ast
import base64
import io
import json
import numpy as _np
import os
import re
import signal
import sys
import threading
import time
import urllib.request
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .history import change_report
from .live import _FIELD, _MATH_NAMES, _SAFE_BUILTINS, ctl_compile, ctl_source, ctl_trial, ctl_unlabelled_block
from . import vision
from .tracking import CtlTracker, ctl_view
from .vision import Blob, _rgb_plane, _source_image
from .turns import BoardReader, _GridPlan

COACH_THINK = 2000
COACH_STATS = {'calls': 0, 'fallbacks': 0, 'think_chars': 0, 'seconds': 0.0}
CONVO_WINDOW = 98304
CONVO_KEEP_TOKENS = 36864
COACH_STATS.update(prompt_tokens=0, cached_tokens=0, trims=0, errors=0, think_in_content=0)
CONVO_THINK_IN_CONTENT = False


def _compute_request(out):
    return re.match(r'(?i)^\s*(?:SCREEN:\s*)?TOOL:\s*python\b', out)
_PY_TOOL = dict(type='function',function=dict(name='python',
    description='Run Python on this observation. Pass only Python source as code. Do not combine with ACT.',
    parameters=dict(type='object',properties=dict(code=dict(type='string')),required=['code'])))


def _tool_messages(messages):
    result = []
    for i,msg in enumerate(messages):
        msg = msg.copy()
        serial = msg.pop('_serial',i)
        batch = msg.pop('_batch',None)
        crops = msg.pop('_crops',None)
        text = msg.get('content')
        if msg['role']=='user' and isinstance(text,str) and text.startswith('Python observation') and result and result[-1]['role']=='tool':
            result[-1]['content'] = text
            if crops: result.append(dict(role='user',content=crops))
            continue
        if msg['role']=='assistant' and i+1<len(messages) and isinstance(text,str):
            thought,marker,out = text.partition('</think>')
            out = out if marker else text
            match = _compute_request(out)
            if match and out[match.end():].strip():
                import hashlib
                code = out[match.end():].strip()
                calls, replies = [], []
                clean = dict(msg,content=thought+marker if marker else '')
                for j,(src,value) in enumerate(batch or [(code,'See the next observation for actual execution.')]):
                    uid = 'call_'+hashlib.sha256(f'{serial}/{j}\n{src}'.encode()).hexdigest()[:16]
                    calls.append(dict(id=uid,type='function',function=dict(name='python',arguments=json.dumps(dict(code=src)))))
                    replies.append(dict(role='tool',tool_call_id=uid,content=value))
                result.append(dict(clean,tool_calls=calls))
                result.extend(replies)
                continue
        result.append(msg)
    return result


def _native_reply(msg, text):
    calls = msg.get('tool_calls')
    if not calls:
        return _tool_reply(text.removesuffix('<|im_end|>').strip())
    codes = []
    for call in calls:
        try:
            fn = call['function']
            args = fn['arguments']
            if isinstance(args,str):
                args = json.loads(args)
            if fn['name']=='python' and set(args)=={'code'} and isinstance(args['code'],str):
                codes.append(args['code'])
                continue
        except (TypeError,ValueError,KeyError,IndexError):
            pass
        codes.append('')
    if len(codes)==1:
        return 'TOOL: python\n'+codes[0]
    out = _Batch('TOOL: python\n'+'\n'.join(codes))
    out.batch = [(src,'Not run.') for src in codes]
    return out


class _PolicyEnd(str):
    pass

class _Batch(str):
    pass
_OUT_OF_TIME = 'SCREEN: Time budget exhausted; nothing sent.'
_INCOMPLETE = 'SCREEN: Incomplete post-tool reply; no action sent.'
_NO_PLAN = 'SCREEN: Python did not submit a plan.'


def _turn_mode(mode):
    return bool(re.match(r'^\s*\**\s*turns?\b', mode, re.I))


def _live_mode(mode):
    return bool(re.match(r'^\s*\**\s*live\b', mode, re.I))


def _stop_code(text):
    return text.strip().lower().strip('*`.。!！').strip() in ('none','no','stop','n/a','-')


_ROLLBACK = re.compile(r'rollback(?:\s+(?:to\s+)?v?(\d+))?')


def advice_fields(out, guide=None):
    parts = []
    for line in out.splitlines():
        if m := _FIELD.match(line):
            parts.append((m[1].upper(), line[m.end():].strip().removeprefix('**').strip()))
        elif line.strip():
            if parts and parts[-1][0] == 'PLAN' and not line.lstrip().startswith(('```', 'def control(')):
                parts[-1] = ('PLAN', (parts[-1][1] + ' ' + line.strip()).strip())
            else:
                parts.append((None, line))
    fields = {}
    for i, (key, value) in enumerate(parts):
        if not key:
            continue
        if key == 'CODE':
            head = value.strip().strip('`*_').lower().rstrip('.!')
            if not (_stop_code(value) or head=='keep' or _ROLLBACK.fullmatch(head)):
                break
            if any(k in (None, 'CODE') for k, _ in parts[i+1:]):
                break
        fields[key] = value
    if guide and not fields.get('MODE') and not _stop_code(fields.get('ACT') or 'none'):
        fields['MODE'] = 'live' if guide == 'live' else 'turns'
    return fields


class _Install(str):
    pass


def _run_calls(convo,out):
    if not isinstance(out,_Batch):
        return _compute(convo,out)
    if any(not code.strip() for code,_ in out.batch):
        return 'Invalid or empty Python arguments in batch. No calls executed. Supply a code string for each call.'
    for j,(src,_) in enumerate(out.batch):
        if j>=4 or (convo.deadline and time.monotonic()>=convo.deadline):
            return 'Batch or time limit reached. Remaining calls not run.'
        result = _compute(convo,'TOOL: python\n'+src)
        out.batch[j] = (src,str(result))
        if isinstance(result,(_GridPlan,_Install,_PolicyEnd)):
            return result
    return result


def _tool_reply(text):
    if not re.search(r'(?im)^\s*TOOL:\s*python\b|<tool_call>',text):
        return text
    if not _compute_request(text) and re.search(r'(?im)^ACT:\s*\w+',text):
        return text
    if '<tool_call>' in text:
        call = re.fullmatch(r'(?:TOOL:\s*python\s*)?<tool_call>\s*<function=python>\s*'
                            r'<parameter=code>\s*(.*?)\s*</parameter>\s*</function>\s*</tool_call>',text.strip(),re.S)
        if call and '<tool_call>' not in call[1] and '</parameter>' not in call[1]:
            return 'TOOL: python\n'+call[1]
        return 'TOOL: python'
    return text if _compute_request(text) else 'TOOL: python'


def _sense_matches(snap, view, now, box, current):
    if snap is None or snap.view is None:
        return False
    if current is None and getattr(snap, 'snapshot_key', None) == (now, box):
        return True
    return _np.array_equal(snap.view, view)


def _compute(convo, out, settled=None, memory=None, current=None, *, bindings=None):
    import subprocess
    code = out[_compute_request(out).end():].strip()
    if not code:
        return 'No executable code received. Call python once with a nonempty code argument. No other fields.'
    if code.startswith(chr(96)*3):
        match = re.fullmatch(r'\x60{3}(?:python|py)?\s*\n(.*?)\n\x60{3}',code,re.S|re.I)
        if not match:
            return 'Incomplete Python fence. Nothing executed.'
        code = match[1]
    if len(code)>49152:
        return 'Snippet too large.'
    now,prev,box,grid = convo.snapshot
    def raw(buf):
        im = Image.open(io.BytesIO(buf)).convert('RGB')
        return im.crop(box) if box else im
    frame = raw(now) if current is None else current
    if settled is None and re.search(r'(?m)^install\s*\(',code):
        try:
            body = _ast.parse(code).body
        except SyntaxError as exc:
            return f'Install rejected: line {exc.lineno}: {exc.msg}'
        calls = [n for n in body if isinstance(n,_ast.Expr) and isinstance(n.value,_ast.Call)
                 and isinstance(n.value.func,_ast.Name) and n.value.func.id=='install']
        match calls:
            case [_ast.Expr(value=_ast.Call(args=[_ast.Name(id=entry)], keywords=[]))]:
                pass
            case _:
                return 'Install rejected: call install(function) once.'
        body.remove(calls[0])
        if (len(body)==2 and isinstance(body[0],_ast.Assign) and len(body[0].targets)==1
                and isinstance(body[0].targets[0],_ast.Name) and isinstance(body[0].value,_ast.Constant)
                and isinstance(body[0].value.value,str) and isinstance(body[1],_ast.Expr)
                and _ast.unparse(body[1])=='exec('+body[0].targets[0].id+')'):
            try:
                inner = _ast.parse(body[0].value.value).body
            except SyntaxError as exc:
                return 'Install rejected: '+exc.msg
            if len(inner)==1 and isinstance(inner[0],_ast.FunctionDef):
                code, body = body[0].value.value, inner
        prior = _ast.parse(convo.controller).body if getattr(convo,'controller',None) else []
        if entry != 'control':
            code = f'def control(s): return {entry}(s)'
            body.extend(_ast.parse(code).body)
        controls = [n for n in body if isinstance(n,_ast.FunctionDef) and n.name=='control']
        edits = {k for k,v in convo.helpers.items() if k != 'control' and v != convo.installed_helpers.get(k)}
        prior = [n for n in prior if getattr(n,'name',None) not in edits]
        if not controls and prior:
            controls = [n for n in prior if isinstance(n,_ast.FunctionDef) and n.name=='control']
            code = convo.controller
        if len(controls)!=1 or controls[0].decorator_list:
            return 'Install rejected: define control(s) or revise an existing control.'
        control, = controls
        src = _ast.get_source_segment(code,control)
        probe = ''
        staged = None
        if prior or len(body)>1 or convo.helpers or 'look' in src:
            import symtable
            prefix = ''
            if body and body != [control]:
                setup = [n for n in prior if isinstance(n,(_ast.Import,_ast.ImportFrom,_ast.Assign,_ast.AnnAssign))]
                prefix = _ast.unparse(_ast.Module(setup+body, []))
            if re.search(r'(?m)^install\s*\(',prefix):
                return 'Install rejected: use one final install(control).'
            def external(t):
                return {x.get_name() for x in t.get_symbols() if x.is_referenced() and x.is_global()}.union(
                    *(external(child) for child in t.get_children()))
            def assigned(t):
                return {x.get_name() for x in t.get_symbols() if x.is_declared_global() and x.is_assigned()}.union(
                    *(assigned(child) for child in t.get_children()))
            defs = {}
            for node in prior+body:
                if isinstance(node, (_ast.FunctionDef, _ast.ClassDef)):
                    defs[node.name] = node
                elif isinstance(node, (_ast.Import, _ast.ImportFrom)):
                    defs.update({a.asname or a.name:node for a in node.names})
                elif isinstance(node,(_ast.Assign,_ast.AnnAssign,_ast.AugAssign)):
                    defs.update({n.id:None if prefix else node for n in _ast.walk(node)
                                 if isinstance(n,_ast.Name) and isinstance(n.ctx,_ast.Store)})
            constants = {k for k,v in defs.items() if v is None}
            available = convo.helpers.keys() - constants
            need = set()
            saved = set()
            while True:
                try:
                    table = symtable.symtable(src,'controller','exec')
                except SyntaxError as exc:
                    return 'Install rejected: '+exc.msg
                bound = {x.get_name() for x in table.get_symbols() if x.is_assigned() or x.is_imported()}
                refs = external(table) - bound
                used = refs & defs.keys() - constants
                reused = (refs - used - saved) & available
                if not used and not reused:
                    break
                saved.update(reused)
                need.update(defs.pop(k) for k in used)
                parts = [v for k,v in convo.helpers.items() if k in saved]
                parts.extend(_ast.unparse(n) for n in prior+body if n in need)
                parts.append(_ast.get_source_segment(code,control))
                src = '\n'.join(parts)
            missing = refs - assigned(table) - set(_SAFE_BUILTINS) - set(_MATH_NAMES) - {'math','random','Point','Blob','control','np','Image','cv2','look','set_score_box','s'}
            if prefix:
                from copy import copy
                staged = copy(convo)
                result = _compute(staged,'TOOL: python\n'+prefix,bindings=refs & constants)
                if not isinstance(result,tuple):
                    return 'Install rejected: '+str(result)
                probe, values = result
                src = ''.join(f'{k} = {v}\n' for k,v in sorted(values.items())) + src
                missing.difference_update(values)
            if missing and (prefix or saved):
                return ('Install rejected: missing live binding: '+', '.join(sorted(missing)[:6])
                        + ('\n'+probe[:320] if probe else ''))
        fn, error = ctl_compile(src)
        if fn is not None:
            tr = CtlTracker()
            view = ctl_view(frame)
            tr.sources = [(view,frame,None)]
            tr.view = view
            snap = getattr(convo,'sense',None)
            if _sense_matches(snap, view, now, box, current):
                tr, view = snap, snap.view
            error, note = convo.trial_controller(fn,src,getattr(tr,'samples',()) or [(getattr(convo,'snapshot_time',0.),view)],tr)
        if error:
            return 'Install rejected: '+error+'\n'+CTL_SCOPE
        if staged:
            convo.helpers, convo.scratch = staged.helpers, staged.scratch
            convo.score_box = staged.score_box
            convo.score_box_fbox, convo.score_box_size = staged.score_box_fbox, staged.score_box_size
        candidate = _Install(src)
        candidate.probe = '\n'.join(filter(None, (note, 'Analysis before install: '+probe[:320] if probe else '')))
        return candidate
    board = settled
    if not convo.board_actions:
        board = None
    elif board is None:
        convo.reader.ingest(raw,box,grid)
        board = convo.reader.read(frame,grid) if grid else None
    deadline = getattr(convo,'deadline',None) if settled is None else None
    wall = 17.5 if settled is None else 1.5 if board else 8.
    if deadline is not None:
        wall = min(wall,deadline-time.monotonic()-.5)
        if wall < .15:
            return 'Coach deadline reached before computation. Nothing sent.'
    cpu = min(16,max(1,int(wall-.5)))
    look_lock = getattr(convo, 'look_lock', None)
    if look_lock is not None:
        with look_lock:
            look_snap = dict(list((getattr(convo,'look_cache',None) or {}).items())[-128:])
    else:
        look_snap = dict(list((getattr(convo,'look_cache',None) or {}).items())[-128:])
    data = dict(cpu=cpu, memory=memory, size=frame.size, code=code, helpers=convo.helpers, grid=grid or [[],[]],
                objects=convo.reader.describe(board) if board else {},
                board=board,history=list(convo.reader.history) if board else [],
                moves=list(convo.reader.moves) if board else [],
                boundaries=list(convo.reader.boundaries) if board else [],
                shape=[len(a)-1 for a in grid] if grid else [0,0],
                diff=change_report(raw(prev),frame) if prev else 'No prior frame.',
                look_url=getattr(convo,'look_url',None), look_model=getattr(convo,'look_model',None),
                look_cache=look_snap)
    if bindings is not None:
        data['bindings'] = list(bindings)
    if settled is None:
        data['scratch'] = convo.scratch
        data['program_memory'] = getattr(convo, 'program_memory', None)
    extra = b''
    if settled is None and not board:
        data['defer'] = True
    source = code+'\n'+'\n'.join(convo.helpers.values())
    if (not board and 'repeat' in code) or re.search(r'\b(?:s|find|np|numpy|cv2|PIL|Image|show)\b', source):
        snap = getattr(convo,'sense',None) if settled is None else None
        view = ctl_view(frame)
        if snap and not _sense_matches(snap, view, now, box, current):
            snap = prev = None
        if snap:
            view = snap.view
        mask = snap.mask if snap else None
        prior = snap.prev if snap and snap.prev is not None and snap.prev.shape == view.shape else None
        prior_frame = None
        dt = snap.dt if prior is not None else 0.
        if not snap and prev and getattr(convo,'snapshot_dt',0)>0:
            im = raw(prev)
            if im.size == frame.size:
                prior, prior_frame, dt = ctl_view(im), im, convo.snapshot_dt
        player = snap.me() if snap else None
        data['sense'] = dict(packages=os.path.dirname(os.path.dirname(_np.__file__)),wall=wall,deadline=time.monotonic()+wall,
                             shape=view.shape, mask=mask is not None, prev=prior is not None,
                             dt=dt,
                             time=getattr(convo,'snapshot_time',0.), clock=getattr(convo,'policy_clock',None),
                             shift=snap.shift if snap else (0,0,0),
                             player=[getattr(player,k) for k in Blob.__slots__] if player else None,
                             tracks=getattr(snap,'tracks',()))
        extra = view.tobytes() + (prior.tobytes() if prior is not None else b'') + (
            mask.astype(bool).tobytes() if mask is not None else b'')
        extra += (_rgb_plane(snap.view,snap) if snap else _np.asarray(frame.resize((view.shape[1],view.shape[0]),Image.BOX),_np.int16)).tobytes()
        if prior is not None:
            extra += (_rgb_plane(prior,snap) if snap else _np.asarray(prior_frame.resize((view.shape[1],view.shape[0]),Image.BOX),_np.int16)).tobytes()
            if 'prev_raw' in source:
                old = _source_image(prior,snap) if snap else prior_frame
                if old is not None and old.size == frame.size:
                    extra += old.tobytes()
    try:
        run = subprocess.run([sys.executable,'-I','-S','-B',str(Path(vision.__file__).with_name('worker.py'))],
              input=json.dumps(data).encode()+b'\n'+frame.tobytes()+extra,capture_output=True,
              env=dict({k:os.environ[k] for k in ('SystemRoot','WINDIR') if k in os.environ},OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),
              timeout=wall,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if run.returncode:
            cause = 'worker exit '+str(run.returncode)
            if sys.platform.startswith('linux') and run.returncode == -signal.SIGXCPU:
                where,_,tail = run.stderr.decode(errors='replace').strip().partition('\n')
                cause = f'CPU time limit ({cpu}s) {where[:100]}. Reduce expansion or submit a verified prefix'
                if tail: cause += '\nLast output: '+tail[-400:]
            return 'Compute stopped: '+cause+'. No action sent; prior helpers unchanged.'
        if deadline is not None and time.monotonic()>=deadline:
            return 'Coach deadline reached after computation. Nothing sent.'
        answer, library, plan, policy, *state, crops, meta = json.loads(run.stdout)
        if isinstance(meta, dict):
            if bindings is not None and library is None:
                return answer
            if meta.get('look_updates'):
                cache = getattr(convo, 'look_cache', None)
                if isinstance(cache, dict):
                    if look_lock is not None:
                        with look_lock:
                            cache.update(meta['look_updates'])
                            while len(cache) > 512:
                                cache.pop(next(iter(cache)))
                    else:
                        cache.update(meta['look_updates'])
                        while len(cache) > 512:
                            cache.pop(next(iter(cache)))
            if meta.get('score_box'):
                convo.score_box = tuple(meta['score_box'])
                convo.score_box_fbox = box
                convo.score_box_size = Image.open(io.BytesIO(now)).size if now else None
        if settled is None:
            for label, bounds in crops:
                if len(convo.crops) >= 3:
                    answer += '\nAdditional crops omitted (3 images per observation).'
                    break
                if len(bounds) == 3:
                    width,height,encoded = bounds
                    crop = Image.frombytes('RGB',(width,height),base64.b64decode(encoded))
                else:
                    crop = frame.crop(bounds)
                scale = min(768/max(crop.size), max(1, 128/min(crop.size)))
                if scale != 1:
                    crop = crop.resize(tuple(max(1,round(x*scale)) for x in crop.size), Image.NEAREST if scale>1 else Image.LANCZOS)
                if min(crop.size)<56:
                    padded = Image.new('RGB',tuple(max(56,x) for x in crop.size))
                    padded.paste(crop)
                    crop = padded
                convo.crops.append((label,crop))
    except subprocess.TimeoutExpired:
        return f'Compute stopped: wall time limit ({wall:.2f}s). No action sent; prior helpers unchanged.'
    except (OSError,ValueError) as exc:
        return f'Compute stopped ({type(exc).__name__}); reduce search size. Prior helpers unchanged.'
    if settled is None and state:
        convo.scratch = state.pop()
    if library is not None:
        convo.helpers = library
    if policy and not plan and not data.get('defer'):
        end = _PolicyEnd('Policy stopped, no action. '+answer[:500])
        end.scratch = state[0] if state else convo.scratch
        return end
    if plan or policy:
        try:
            ranked = policy and len(plan)==1 and plan[0][1] is None and isinstance(plan[0][0],list) and all(isinstance(k,str) for k in plan[0][0])
            if ranked:
                keys = plan[0][0]
                if not 1<=len(keys)<=8:
                    raise ValueError('rank 1..8 key names')
                options = [_GridPlan([(key,None)],grid,board,'').steps[0] for key in keys]
                plan = [(keys[0],None)]
            if policy and not board and plan == [['',None]]:
                plan = []
            proposal = _GridPlan(plan,grid,board or None,answer[:300],sequence=not policy or not board,
                                 cell_indices=convo.board_actions and settled!=[])
            proposal.options = options[1:] if ranked else None
            proposal.policy = policy
            proposal.memory = state[0] if state else None
            return proposal
        except ValueError as exc:
            return f'Not submitted: {exc}'
    answer += '\nRetained: ' + _signatures(convo.helpers)
    if bindings is not None:
        return answer, {k:repr(_ast.literal_eval(v)) for k,v in meta.get('bindings',{}).items() if k in bindings}
    return answer


def _signatures(helpers):
    def signature(name,src):
        fn = next((n for n in _ast.parse(src).body if isinstance(n,_ast.FunctionDef)),None)
        if not fn: return name
        args = [a.arg for a in fn.args.posonlyargs+fn.args.args]
        if fn.args.vararg: args.append('*'+fn.args.vararg.arg)
        elif fn.args.kwonlyargs: args.append('*')
        args.extend(a.arg for a in fn.args.kwonlyargs)
        if fn.args.kwarg: args.append('**'+fn.args.kwarg.arg)
        return name+'('+', '.join(args)+')'
    return ', '.join(signature(k,v) for k,v in helpers.items())


class CoachConvo:

    def __init__(self, trial_controller=ctl_trial):
        self.trial_controller = trial_controller
        self.messages, self.turns, self.trims, self.tokens = [], 0, 0, 0
        self.pair_tokens = []
        self.guide = None
        self.program_tokens = 12288
        self.trial = False
        self.programming = False
        self.repeat_allowed = False
        self.crops = []
        self.helpers, self.snapshot = {}, None
        self.installed_helpers = {}
        self.scratch, self.stalled_tools = '{}', 0
        self.reader = BoardReader()
        self.tool_error = ''
        self.probe_board = None
        self.coding = False
        self.remaining = None
        self.deep = False
        self.deadline = None
        self.lifetime = COACH_LIFETIME
        self.rate = None
        self.look_cache = {}
        self.look_lock = threading.Lock()
        self.look_url = None
        self.look_model = None
        self.score_box = None
        self.score_box_fbox = None
        self.score_box_size = None

    @property
    def board_actions(self):
        return self.guide == 'board' and self.repeat_allowed

    def token_budget(self, seconds):
        rate = self.rate or 120
        budget = int(seconds * rate * .8)
        return budget if seconds > 1 and budget >= 512 else 0

    def assistant(self, out, thought):
        if out.strip()=='TOOL: python':
            return {'role':'assistant','content':'Invalid Python request. No code executed.'}
        a = {'role': 'assistant', 'content': out}
        if _compute_request(out):
            a['_serial'] = self.turns
        if isinstance(out,_Batch):
            a['_batch'] = out.batch
        if thought and CONVO_THINK_IN_CONTENT:
            a['content'] = '<think>\n' + thought + '\n</think>\n\n' + out
        elif thought:
            a['reasoning_content'] = thought
        return a

    def history_cut(self, cut):
        while cut < len(self.messages):
            content = self.messages[cut]['content']
            if not isinstance(content, str) or not content.startswith('Python observation'):
                break
            cut += 2
        return cut

    def add(self, user, out, thought, size, observation=None):
        reply = self.assistant(out, thought)
        if observation is not None and '_batch' not in reply and (call := _compute_request(out)):
            reply['_batch'] = [(out[call.end():].strip(), observation)]
        self.messages += [user, reply]
        self.turns += 1
        growth = size - self.tokens - (sum(self.pair_tokens) if not self.tokens else 0)
        self.pair_tokens.append(growth if growth > 0 else 8192)
        self.tokens = size or sum(self.pair_tokens)


class FlashNextBackend:
    name = 'flashnext'
    timing = dict(ACT_SECONDS=0.25, PLAN_SECONDS=2.5, PLAN_EVERY_S=15.0, PLAN_MIN_GAP_S=6.0,
                  ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1000)

    def __init__(self, url, model):
        self.url, self.model = url.rstrip('/'), model

    @staticmethod
    def _data_url(im):
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=90)
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()

    def generate(self, system, images, text, prefill, max_new, mode, budget=None, convo=None):
        if mode == 'plan' and convo is not None:
            return self._converse(convo, system, images, text, prefill, max_new)
        content = [{'type': 'image_url', 'image_url': {'url': self._data_url(im)}} for im in images]
        content.append({'type': 'text', 'text': text})
        body = {
            'model': self.model,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
            'temperature': 0.0, 'top_p': 1.0, 'top_k': 1, 'max_tokens': int(max_new),
            'chat_template_kwargs': {'enable_thinking': False},
            'skip_special_tokens': True,
        }
        if mode == 'line':
            body['stop'] = ['\n']
        if mode == 'plan' and COACH_THINK > 0:
            return self._think_plan(body, prefill, max_new)
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=15 if mode == 'line' else 60) as r:
            msg = json.loads(r.read())['choices'][0]['message']
        out = (msg.get('content') or msg.get('reasoning_content') or '').strip()
        out = re.sub(r'(?s)<think>.*?</think>', '', out).strip()
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        return out

    def _post(self, body, timeout):
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())['choices'][0]

    def _think_plan(self, body, prefill, max_new):
        t0 = time.time()
        tb = dict(body, temperature=0.6, top_p=0.95, top_k=20, max_tokens=COACH_THINK + int(max_new),
                  chat_template_kwargs={'enable_thinking': True})
        ch = self._post(tb, 150)
        msg = ch.get('message') or {}
        out = re.sub(r'(?s)<think>.*?</think>', '', (msg.get('content') or '')).strip()
        thought = (msg.get('reasoning_content') or '').strip()
        COACH_STATS['calls'] += 1
        COACH_STATS['think_chars'] += len(thought)
        if not out or ch.get('finish_reason') == 'length' or 'SCREEN' not in out.upper():
            COACH_STATS['fallbacks'] += 1
            fb = json.loads(json.dumps(body))
            last = fb['messages'][1]['content'][-1]
            last['text'] = (last['text'] + '\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-3000:]
                            + '\n\nNow reply in exactly the required format.')
            out = ((self._post(fb).get('message') or {}).get('content') or '').strip()
        COACH_STATS['seconds'] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        return out

    def _post_full(self, body, timeout):
        finish = body.get('tool_choice') == 'none' and body.get('tools') and not body.get('continue_final_message')
        if finish:
            body = dict(body, continue_final_message=True,
                        chat_template_kwargs=dict(body['chat_template_kwargs'], enable_thinking=True),
                        messages=body['messages']+[dict(role='assistant',content='<think>\n</think>\n\nSCREEN:')])
        if body.get('tool_choice') == 'none' and body.get('tools'):
            body = {k: v for k, v in body.items() if k != 'tool_choice'}
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        reply = d['choices'][0]
        if finish and reply['message'].get('content'):
            reply['message']['content'] = 'SCREEN:' + reply['message']['content']
        return reply, d.get('usage') or {}

    def look(self, frame, box, question, cache=None, lock=None):
        if frame is None or not box or len(box) != 4 or not self.url or not self.model:
            return '?'
        w, h = frame.size
        def span(a, b, n):
            lo, hi = sorted(round(max(0, min(999, x)) * (n - 1) / 999) for x in (a, b))
            return lo, hi + 1
        left, right = span(box[0], box[2], w)
        top, bottom = span(box[1], box[3], h)
        if right - left < 2 or bottom - top < 2:
            return 'blank'
        crop = frame.crop((left, top, right, bottom)).convert('RGB')
        if max(crop.size) > 512:
            crop.thumbnail((512, 512), Image.LANCZOS)
        raw_bytes = crop.tobytes()
        if max(max(raw_bytes[c::3]) - min(raw_bytes[c::3]) for c in range(3)) < 12:
            return 'blank'
        import hashlib
        key = hashlib.md5(raw_bytes + b'|' + question.encode('utf-8', 'ignore')).hexdigest()[:20]
        if isinstance(cache, dict):
            if lock is not None:
                with lock:
                    hit = cache.get(key)
            else:
                hit = cache.get(key)
            if hit is not None:
                return hit
        buf = io.BytesIO()
        crop.save(buf, format='PNG')
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        body = {
            'model': self.model, 'temperature': 0.0, 'top_p': 1.0, 'top_k': 1, 'max_tokens': 48,
            'chat_template_kwargs': {'enable_thinking': False}, 'skip_special_tokens': True,
            'messages': [
                {'role': 'system', 'content': 'Read the exact visible text, numbers, or card rank/suit in this cropped game screenshot. Be concise and literal. If unreadable, say ?.'},
                {'role': 'user', 'content': [
                    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},
                    {'type': 'text', 'text': question},
                ]},
            ],
        }
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(f'{self.url.rstrip("/")}/v1/chat/completions', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
            with opener.open(req, timeout=4) as r:
                msg = json.loads(r.read())['choices'][0]['message']
            ans = re.sub(r'(?s)<think>.*?</think>', '', (msg.get('content') or '')).strip() or '?'
        except Exception:
            return '?'
        if isinstance(cache, dict) and ans != '?':
            if lock is not None:
                with lock:
                    cache[key] = ans
                    while len(cache) > 512:
                        cache.pop(next(iter(cache)))
            else:
                cache[key] = ans
                while len(cache) > 512:
                    cache.pop(next(iter(cache)))
        return ans

    def _converse(self, convo, system, images, text, prefill, max_new):
        t0 = time.time()
        convo.look_url, convo.look_model = self.url, self.model
        parts = []
        for im in images:
            if im.info.get('event_label'):
                parts.append({'type': 'text', 'text': im.info['event_label']})
            parts.append({'type': 'image_url', 'image_url': {'url': self._data_url(im)}})
        user = {'role': 'user', 'content': parts + [{'type': 'text', 'text': text}]}
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': system}] + convo.messages + [user],
                'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'separate_reasoning': False,
                'skip_special_tokens': True,
                'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': True}}
        cap = convo.program_tokens
        generated = 0
        deadline = convo.deadline or time.monotonic() + convo.lifetime
        def allowance(cap):
            return min(cap, convo.token_budget(deadline - time.monotonic()))
        old_pairs = len(convo.messages)//2
        overflow = False
        def post(request):
            nonlocal overflow
            left = deadline-time.monotonic()
            if left <= 1:
                raise TimeoutError('No time for another Coach call')
            def send(q, limit):
                nonlocal generated
                if convo.snapshot:
                    q = dict(q,tools=[_PY_TOOL],messages=_tool_messages(q['messages']),skip_special_tokens=False)
                choice,usage = self._post_full(q, limit)
                generated += int(usage.get('completion_tokens') or 0)
                return choice,usage
            try:
                return send(request, left)
            except urllib.error.HTTPError as exc:
                if exc.code != 400:
                    raise
                detail = exc.read(4096).lower()
                if not re.search(rb'context (?:length|window)|maximum number of tokens|input length.*exceed',detail):
                    raise
                if overflow or not old_pairs or deadline-time.monotonic() <= 1:
                    overflow = True
                    raise
                cut = convo.history_cut(2*((old_pairs+1)//2))
                msgs = request['messages']
                compact = msgs[:1] + msgs[1+cut:]
                first = compact[1]
                parts = first['content']
                head = getattr(convo,'recovery_head','')
                first = dict(first,content=([dict(type='text',text=head)]+parts if isinstance(parts,list) else head+parts))
                compact[1] = first
                overflow = True
                reply = send(dict(request,messages=compact), deadline-time.monotonic())
                request['messages'] = compact
                if body is not request:
                    body['messages'] = compact[:len(body['messages'])-cut]
                del convo.messages[:cut]
                del convo.pair_tokens[:cut//2]
                if convo.messages:
                    convo.messages[0] = first
                else:
                    user['content'] = first['content']
                convo.tokens = 0
                convo.trims += 1
                COACH_STATS['trims'] += 1
                return reply
        body['max_tokens'] = allowance(cap)
        if body['max_tokens'] < 128:
            return _OUT_OF_TIME
        global CONVO_THINK_IN_CONTENT
        try:
            ch, usage = post(body)
        except urllib.error.HTTPError as e:
            COACH_STATS['errors'] += 1
            if not overflow and e.code in (400, 422) and not CONVO_THINK_IN_CONTENT and any('reasoning_content' in m for m in convo.messages):
                CONVO_THINK_IN_CONTENT = True
                COACH_STATS['think_in_content'] = 1
                for m in convo.messages:
                    r = m.pop('reasoning_content', None)
                    if r:
                        m['content'] = '<think>\n' + r + '\n</think>\n\n' + m['content']
                body['messages'] = [{'role': 'system', 'content': system}] + convo.messages + [user]
                ch, usage = post(body)
            else:
                raise
        except Exception:
            COACH_STATS['errors'] += 1
            raise
        elapsed = time.time()-t0
        if generated>=512 and elapsed>=1:
            rate = generated/elapsed
            convo.rate = rate if convo.rate is None else (convo.rate+rate)/2
        def decode(request, ch, usage):
            msg = ch.get('message') or {}
            raw = msg.get('content') or ''
            split = msg.get('reasoning_content') or ''
            if ch.get('finish_reason')=='length' and '</think>' not in raw:
                if split:
                    raw = '<think>'+split+('</think>'+raw if raw.strip() else '')
                elif raw.lstrip().startswith(('TOOL:', 'SCREEN:')):
                    raw = '<think></think>'+raw
            thought, marker, out = raw.partition('</think>')
            if marker:
                thought = thought.removeprefix('<think>').strip()
                out = out.strip()
            else:
                thought, out = (msg.get('reasoning_content') or '').strip(), raw.strip()
            size = int(usage.get('prompt_tokens') or 0) + int(usage.get('completion_tokens') or 0)
            resume_cap = allowance(min(max(2048,cap-generated), CONVO_WINDOW - size - 64))
            if ch.get('finish_reason') == 'length' and msg.get('tool_calls'):
                if resume_cap>=128:
                    draft = _native_reply(msg,'')
                    if not draft.removeprefix('TOOL: python').strip():
                        draft = str(msg['tool_calls'][0].get('function',{}).get('arguments',''))
                    draft = draft[:1800] + ('\n...\n'+draft[-600:] if len(draft)>2400 else draft[1800:])
                    repair = dict(request, max_tokens=resume_cap, continue_final_message=True,
                                  messages=request['messages']+[
                                      dict(role='assistant',content='My Python call was truncated. Nothing executed.'),
                                      dict(role='user',content='Return ONE shorter complete self-contained python call now. Do not continue mid-code.\nTruncated Python draft:\n'+draft),
                                      dict(role='assistant',content='<think>\n</think>\n\n')])
                    try:
                        ch2,u2 = post(repair)
                    except (OSError,TimeoutError):
                        COACH_STATS['errors'] += 1
                    else:
                        COACH_STATS['budget_resumes'] = COACH_STATS.get('budget_resumes',0)+1
                        text = (ch2.get('message') or {}).get('content') or ''
                        return thought,text.rpartition('</think>')[-1].strip(),ch2,u2,int(u2.get('prompt_tokens') or 0)+int(u2.get('completion_tokens') or 0)
            elif ch.get('finish_reason') == 'length' and raw and resume_cap>=128:
                if not marker:
                    thought = raw.removeprefix('<think>').strip()
                suffix = '' if marker else '\n</think>\n\n'
                resume = dict(request, continue_final_message=True, max_tokens=resume_cap,
                              messages=request['messages'] + [{'role': 'assistant', 'content': raw + suffix}])
                try:
                    ch2, usage2 = post(resume)
                except (OSError, TimeoutError):
                    COACH_STATS['errors'] += 1
                    if not marker:
                        out = ''
                else:
                    COACH_STATS['budget_resumes'] = COACH_STATS.get('budget_resumes', 0) + 1
                    thought = (thought if marker else raw.removeprefix('<think>')).strip()
                    prefix = raw.partition('</think>')[2] if marker else ''
                    tail = (ch2.get('message') or {}).get('content') or ''
                    out = (prefix + tail.removeprefix('</think>')).strip()
                    ch, usage = ch2, usage2
                    size = int(usage.get('prompt_tokens') or 0) + int(usage.get('completion_tokens') or 0)
            return thought, out, ch, usage, size

        COACH_STATS['calls'] += 1
        thought, out, ch, usage, size = decode(body, ch, usage)
        COACH_STATS['think_chars'] += len(thought)
        COACH_STATS['prompt_tokens'] += int(usage.get('prompt_tokens') or 0)
        COACH_STATS['cached_tokens'] += int((usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
        if convo.snapshot:
            out = _native_reply(ch.get('message') or {},out)
        if convo.snapshot and _compute_request(out):
            convo.crops = []
            before = (convo.scratch, convo.helpers.copy())
            stalls, convo.stalled_tools = convo.stalled_tools, 0
            planning = convo.repeat_allowed or convo.guide=='manual'
            if planning:
                convo.programming = True
            answer = ('Python truncated. No computation ran; shorten it next turn.'
                      if ch.get('finish_reason') == 'length' else _run_calls(convo, out))
            if isinstance(answer,(_GridPlan,_Install,_PolicyEnd)):
                convo.add(user,out,thought,size)
                COACH_STATS['seconds'] += time.time()-t0
                COACH_STATS['computes'] = COACH_STATS.get('computes',0)+1
                return answer
            delivered = None
            closing = False
            for attempt in range(4 if planning else 3):
                room = CONVO_WINDOW - size - len(answer.encode()) - 512
                follow_cap = allowance(min(max(2048,cap-generated),room))
                retry = not closing and planning and follow_cap >= 384
                final_fields = 'MODE and ACT' if convo.guide in ('manual','board') else 'MODE, CODE and PLAN or ACT'
                instruction = ('Think briefly about the first discrepancy. Correct the rule, recheck and submit '
                               'a python tool call ending with play(...) or repeat(fn) when offered, or give a final SCREEN: answer. '
                               'Submit as soon as verified. Use play([a]) for an uncertain probe. Reuse valid functions. Nothing sent.' if retry else
                               f'Give a final SCREEN: answer through {final_fields}. No further tools. '
                               'Check predictions against the next observed result; use only verified steps.')
                if not closing and not planning and convo.guide=='live' and follow_cap>=128:
                    retry = True
                    instruction = ('Use the result to submit play([...]), repeat(choose), or def control(s) then install(control) '
                                   'in one final python call, or give SCREEN, MODE, CODE and PLAN or ACT. No more probes.')
                    if convo.trial:
                        instruction = ('You can submit play([...]) or repeat(choose). If play waits for input, give MODE: turns and one ACT. '
                                       'If live and controls/targets are already clear, submit def control(s) then install(control) in one python call, '
                                       'or give ongoing PLAN or one-shot ACT with a visible prediction, MODE: live and CODE: none.')
                        if CTL_SCOPE not in answer:
                            instruction += ' ' + CTL_SCOPE
                    elif CTL_SCOPE not in answer:
                        instruction += ' '+CTL_SCOPE
                elif retry and not convo.repeat_allowed:
                    instruction = ('Use play or repeat for screen actions, or give SCREEN, MODE and ACT '
                                   'using screen coordinates or keys. Nothing sent.')
                stalled = retry and convo.repeat_allowed and stalls>=2 and before==(convo.scratch,convo.helpers)
                observation = 'Python observation (no actions sent): ' + answer
                follow = {'role': 'user', 'content': observation + '\n'+instruction}
                if convo.crops:
                    follow['_crops'] = [part for label,im in convo.crops for part in (
                        dict(type='text',text='inspect '+label),dict(type='image_url',image_url=dict(url=self._data_url(im))))]
                    convo.crops = []
                request = dict(body, messages=body['messages'] + [
                    convo.assistant(out, thought), dict(follow,content=follow['content']+
                        ' Two rounds without progress. Try a safe playable move and check the result.') if stalled else follow],
                    max_tokens=follow_cap,
                    chat_template_kwargs={'enable_thinking':True, 'preserve_thinking':True})
                try:
                    if not retry:
                        request.update(tool_choice='none', temperature=0.0, top_k=1, top_p=1.0)
                        request['chat_template_kwargs']['enable_thinking'] = False
                    ch2, u = post(request) if follow_cap>=128 else ({},{})
                except (OSError, TimeoutError):
                    COACH_STATS['errors'] += 1
                    ch2, u = {}, {}
                reasoning, final, ch2, u, final_size = decode(request, ch2, u)
                COACH_STATS['think_chars'] += len(reasoning)
                final = _native_reply(ch2.get('message') or {},final)
                follow = dict(request['messages'][-1])
                convo.add(user, out, thought, size)
                COACH_STATS['prompt_tokens'] += u.get('prompt_tokens',0)
                COACH_STATS['cached_tokens'] += (u.get('prompt_tokens_details') or {}).get('cached_tokens',0)
                if ch2.get('finish_reason')=='length' or not final:
                    convo.tool_error = 'Incomplete tool follow-up. No action ran. Last Python result: '+answer[:900]
                    final = _INCOMPLETE
                    break
                if not _compute_request(final):
                    convo.add(follow, final, reasoning, final_size)
                    break
                if not isinstance(final,_Batch) and re.search(r'\bplay\(\s*path\b',final) and not re.search(r'(?m)^path\s*=',final):
                    path = re.search(r'(?m)^path[ \t]*=[ \t]*(\[[^\n]+\])[ \t]*$',out)
                    if path:
                        try:
                            literal = _ast.literal_eval(path[1])
                        except (SyntaxError,ValueError,RecursionError):
                            literal = None
                        if isinstance(literal,list) and 0<len(literal)<=64:
                            final = 'TOOL: python\npath='+repr(literal)+'\n'+final[_compute_request(final).end():].strip()
                delivered = _run_calls(convo,final)
                if isinstance(delivered,(_GridPlan,_Install,_PolicyEnd)):
                    convo.add(follow, final, reasoning, final_size)
                    break
                if not retry:
                    convo.add(follow, final, reasoning, final_size, delivered)
                    delivered = _NO_PLAN
                    break
                if not allowance(768) or final_size + len(delivered.encode()) + 640 >= CONVO_WINDOW:
                    convo.add(follow, final, reasoning, final_size, delivered)
                    delivered = _OUT_OF_TIME
                    break
                repair = (convo.guide == 'live' and attempt == 0 and delivered.startswith('Install rejected')
                          and allowance(2048) >= 1024)
                closing = (not planning and not repair) or attempt == 2 or final == out
                body = dict(body,messages=request['messages'])
                user,out,thought,size,answer = follow,final,reasoning,final_size,delivered
                delivered = None
            COACH_STATS['seconds'] += time.time()-t0
            COACH_STATS['computes'] = COACH_STATS.get('computes',0)+1
            if planning and convo.tool_error and not isinstance(delivered,_GridPlan) and before==(convo.scratch,convo.helpers):
                convo.stalled_tools = stalls+1
            return delivered or self._text_action(convo, final)
        fields = advice_fields(out,convo.guide)
        complete = ('SCREEN' in out.upper() or
                    (not _turn_mode(fields.get('MODE','')) and (fields.get('PLAN') or fields.get('CODE'))) or
                    (not _stop_code(fields.get('ACT') or 'none') and (_live_mode(fields.get('MODE','')) or _turn_mode(fields.get('MODE','')))))
        if ch.get('finish_reason') == 'length' or not complete:
            final_cap = allowance(max(2048,cap-generated))
            if final_cap < 128:
                convo.add(user,_OUT_OF_TIME,thought,size)
                return _OUT_OF_TIME
            COACH_STATS['fallbacks'] += 1
            fb = json.loads(json.dumps(body))
            fb.update(tool_choice='none', temperature=0.0, top_p=1.0, top_k=1, max_tokens=final_cap,
                      chat_template_kwargs={'enable_thinking': False, 'preserve_thinking': True})
            final_fields = 'MODE and ACT' if convo.guide in ('manual','board') else 'MODE, CODE and PLAN or ACT'
            last = fb['messages'][-1]['content'][-1]
            last['text'] = (last['text'] + '\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-3000:]
                            + '\n\nFinal answer only. Start with SCREEN: and finish through '+final_fields+'. No tools.')
            ch2, usage2 = post(fb)
            out = ((ch2.get('message') or {}).get('content') or '').rpartition('</think>')[2].strip()
            out = _native_reply(ch2.get('message') or {},out)
            size = max(size, int(usage2.get('prompt_tokens') or 0) + int(usage2.get('completion_tokens') or 0))
            if ch2.get('finish_reason') == 'length':
                out = _INCOMPLETE
            elif convo.snapshot and _compute_request(out):
                result = _run_calls(convo,out)
                convo.add(user,out,thought,size,str(result))
                return result if isinstance(result,(_GridPlan,_Install,_PolicyEnd)) else _NO_PLAN
        COACH_STATS['seconds'] += time.time() - t0
        if prefill and not _FIELD.match(out) and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        convo.add(user, out, thought, size)
        return self._text_action(convo, out)

    @staticmethod
    def _text_action(convo, out):
        prefix,_,tail = out.rstrip().rpartition('\n')
        bare = re.match(r'(play|repeat)\s*\(', tail)
        fields = advice_fields(prefix if bare else out)
        if convo.snapshot and 'def control' in out and 'CODE' not in fields:
            code = re.search(r'(?im)^[ \t*#]*CODE[ \t*]*:',out)
            src = ctl_source(out[code.end():] if code else ctl_unlabelled_block(out) or '')
            if src:
                result = _compute(convo,'TOOL: python\n'+src+'\ninstall(control)')
                if isinstance(result,(_Install,_GridPlan)):
                    result.fields = fields
                    return result
                convo.tool_error = str(result)
                return _NO_PLAN
        act = fields.get('ACT','')
        if bare and not act and not fields.get('PLAN') and _stop_code(fields.get('CODE') or 'none'):
            act = tail
        if convo.snapshot and re.match(r'(play|repeat)\s*\(', act):
            try:
                call = _ast.parse(act, mode='eval').body
                if not (isinstance(call,_ast.Call) and isinstance(call.func,_ast.Name)
                        and len(call.args)==1 and not call.keywords):
                    raise ValueError
                if call.func.id=='repeat':
                    fn = call.args[0]
                    if not isinstance(fn,_ast.Name) or fn.id not in convo.helpers:
                        raise ValueError('repeat needs a retained function. Available: '+_signatures(convo.helpers))
                    result = _compute(convo,'TOOL: python\n'+_ast.unparse(call))
                    if isinstance(result,(_GridPlan,_PolicyEnd)):
                        return result
                    raise ValueError(str(result))
                moves = _ast.literal_eval(call.args[0])
                if not isinstance(moves,(tuple,list)) or not moves:
                    raise ValueError('Expected a nonempty move list.')
                grid = convo.snapshot[3]
                steps = [(list(m) if isinstance(m,tuple) else m, None) for m in moves[:8]]
                note = 'Unsent tail: '+repr(moves[8:])[:200] if len(moves)>8 else ''
                return _GridPlan(steps, grid, convo.probe_board if convo.board_actions else None, note,
                                 sequence=True, cell_indices=convo.board_actions)
            except (ValueError,SyntaxError,RecursionError) as exc:
                result = str(exc) or 'Use the python tool with a defined function for code.'
            convo.tool_error = 'ACT not sent. '+result[:300]
            return _NO_PLAN
        return out

    def warmup(self):
        for w, h in ((1024, 640), (1024, 576)):
            img = Image.new('RGB', (w, h), (40, 44, 52))
            self.generate('Reply with one word.', [img], 'Say ok.', '', 4, 'line')
PY_ANALYSIS = '''Shared Python & controller vision API (preloaded: np, math, random, cv2, Image, s):
- Actions, boxes=(x0,y0,x1,y1), s.rgb(x,y) and blob geometry (x,y,w,h,x0,y0,x1,y1) use 0..999. Act directly on b.x,b.y. Compare sizes with b.area (fraction of the full view, even for a region). b.fill is density inside the bounding box. b.n counts matched image pixels, not w*h. Also available: rgb,vx,vy,static.
- Planes & regions: s.img is reduced RGB int16 [row,col,3]; s.prev is the prior s.img (None across scene cuts); s.raw is original full-res uint8 RGB. For small targets use roi=s.region(box,image=s.raw), then s.blobs(mask,image=roi) on a mask made from roi. The result is already in screen coordinates. Use s.find(rgb,tol=30,box=box) for peak-preserving colour blobs, s.moving(tol=30,box=box) for frame motion, s.box_mask(box) for regions. Keep array indices inside image analysis.
- s.prev_raw is the full-resolution RGB for s.prev when available, else None. s.static is a boolean mask aligned with s.img (unchanged for 5s). Use mask & ~s.static only for moving targets; stationary targets can matter.
- Time & budget: s.elapsed is game seconds at this frame; s.dt is seconds since s.prev (0 if none); in control(s), s.t is seconds since install, s.held lists held keys/buttons, and s.busy is True while a timed program is still running. In probes, s.budget() gives remaining fraction (1->0) and diff_regions() summarizes prior->NOW changes.
- Visual verification (probes only): show(mask, label, box=box) overlays any bool or cv2 uint8 mask on NOW (or image=s.prev); show(box, label) or inspect(x0,y0,x1,y1) zooms a 0..999 box at full resolution.
- look((x0,y0,x1,y1), question) reads one text label or card from a full-res crop (~0.25s, cached if unchanged, "blank" for flat regions). Crop one complete target tightly. For decisions using look, use repeat(choose). In control(s), look reads the current observation asynchronously. The next call waits for it to finish. Use set_score_box(x0,y0,x1,y1) in Python to log a numeric score or wave.
Example probe:
a = s.img; contrast = a.max(2) - a.min(2)
mask = (contrast > contrast.mean() + contrast.std()) & ~s.box_mask((0, 0, 999, 90))
parts = s.blobs(mask)
print([(b, b.vx, b.vy) for b in parts[:5]], s.dt)
show(mask, 'targets')
If b is your chosen blob, s.rgb(*b) samples its center. Return ("click", *b) or ("drag", *b, *dest) from control, or use play([("click", *b)]) for a fixed target. No scaling or crop offsets.'''
TURN_MEMORY = ('Call play(...) and repeat(...) directly in Python, not as methods of s. '
               'mem is a game-long literal dict (32 KiB). Refresh stale keys after level changes. '
               'Reuse plain def helpers (or @lru_cache) with source(name); pass changing data explicitly.')
CTL_SCOPE = ('install(control) bundles Retained functions. To revise the current controller, redefine changed helpers and call install(control). Pass s for fresh observations. '
             'control(s) runs every 0.2s. s.mem persists between calls until reinstalled. Use s.t (seconds since install), s.elapsed (game seconds), s.held, s.busy, s.rgb(x,y), np, math, random, cv2 and Image.')
TRIAL_GUIDE = '''Live trial review: compare the before/after pairs above. What moved, what changed progress, and what is still uncertain? Use Python if you need exact measurements. Use play for fixed inputs or repeat for fresh observations. If live and targets/controls are clear, you may submit def control(s) then install(control) directly via Python; otherwise reply MODE: live and CODE: none with either an ongoing PLAN (visible cue, exact input, expected effect) or a one-shot ACT (e.g. tap w or click X Y; wait MS; click U V) to test one hypothesis first. Only switch to MODE: turns if the world truly waits for each input.'''
CTL_COACH = '''LIVE mode (reply MODE: live):
- Choose one: (1) ongoing PLAN to guide the fast player; (2) one-shot ACT (with CODE: none) to run a single deliberate command or short timed sequence once and observe the result (keeps your previous PLAN intact); (3) run play or repeat; or (4) install a real-time controller via python ending with def control(s) then install(control) on its own line (validated on recorded frames immediately).
- Controller contract: return one command line per 0.2s tick (e.g. hold w+Mouse 610 340, or short semicolon sequence). Return "" to keep waiting/let timed holds finish (check s.busy/s.held before replacing an active timed hold); wait 100 releases keys. For a finite test, return "DONE reason" to hand back with your findings; to request Coach review while keeping control, call s.request_handoff(reason) and keep returning commands.
- Detection & tracking: s.find((r,g,b), tol=30, box=box), s.moving(tol=30, box=box), s.blobs(mask, box=box), s.nearest(blobs, x, y) (may return None), s.dist(a, b), s.me() (only when player track confirmed), s.lead(blob, 0.2), and direct blob velocity (b.vx, b.vy) / s.tracks.
- Program memory & lifecycle: set s.mem['log'] (or scalar keys in s.mem) to report measurements to Coach. Set SCORE_BOX: x0 y0 x1 y1 (or set_score_box(x0,y0,x1,y1) in Python) once to log real numeric score changes per controller version. CODE: keep continues/resumes the current controller; CODE: none stops it; CODE: rollback vN reloads a saved version with fresh memory.
Log what passed your filters, including misses. A missing target alone does not establish a scene change. Check the visible result independently.
Example finite controller:
def control(s):
    if s.t > 12:
        return "DONE 12s trial complete"
    if s.busy:
        return ""
    targets = s.find((0, 200, 220), tol=45, box=(40, 100, 960, 940))
    s.mem['log'] = (s.elapsed, len(targets))
    if not targets:
        return ""
    t = s.nearest(targets, 500, 500)
    tx, ty = s.lead(t, 0.2)
    return f"hold Mouse {tx} {ty} 250"
install(control)'''
_COMMAND_AXES = 'Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom'
_COMMAND_ROWS = '''; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot
  move X Y [MS]           move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release
  scroll X Y DY           turn mouse wheel at X Y (DY>0 down, DY<0 up, e.g. 300 or -300)
  tap KEY [N]             press KEY once (or N times)
  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold ArrowRight+Space 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  wait MS                 do nothing
  clear                   clear pre-filled text in a focused input field (use before type)
  type TEXT               type letters
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace.'''
COMMANDS = _COMMAND_AXES + '; the faint magenta lines and labels mark every 100 units' + _COMMAND_ROWS + '''
Chain commands with ";" to make a short program that runs in order, e.g.
  hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight
  clicks 480 520 15; click 850 200
  hold w+Mouse 610 340 600; hold d+Mouse 650 330
Your program runs to its end (up to 1.5 s) before you are asked again; a final hold without MS keeps going until your next reply, about half a second later. So in fast action games write short programs (0.3-0.8 s) that end with an open hold; write a whole combo (move then jump, click then buy) when you need one; never pad with long waits.
In grid, puzzle and turn-based games each tap is one move and holding a key usually moves only once: use tap KEY N there.'''
SYSTEM_ACT = f'''You are an expert video-game player controlling a real-time browser game from screenshots. The game keeps running while you think, so act decisively and keep inputs going. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- If a title, menu, pause, level-complete or game-over screen shows, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names (often Enter or Space).
- Click exactly on the centre of the buttons and targets you see.
- If recent inputs caused no visible change, do something different.
- The magenta grid lines are a coordinate aid, not part of the game.
When the cue in PLAN is visible, chain the timed steps with ; (up to 1.5 s). If the cue is absent or the next step depends on a new observation, take one action and look again.
Reply with ONE line of commands and nothing else.'''
SYSTEM_PLAN = f"""Maximize the best score within the remaining time. Evaluation keeps your peak across deaths and restarts, even if the HUD resets. Never idle to protect it. Restart promptly on confirmed game over if time remains. Learn from the brief, controls, screenshots and actual inputs. Find NOW by caption. Separate HUD, menus and animation from playable pieces. Verify a reset before retrying. A draft or a later action cannot explain an earlier change. Revise failed assumptions and keep verified rules across levels. Probe new elements briefly.

{_COMMAND_AXES}{_COMMAND_ROWS}

Choose MODE from controls, objective and observed consequences. Use turns ONLY when the world waits for each discrete input. Use live whenever the world advances independently or timing matters, even on a grid — you can still send a single one-shot ACT (like tap w or click X Y) under MODE: live without switching to turns. Menu animation is not evidence. Keep your mode unless actual gameplay contradicts it.

Use the native python tool with code only OR give a final answer starting with SCREEN:. Compute instead of guessing. Print compact evidence. Keep computations short.
SCREEN: current situation
SCORE: visible score or ?
LEARNED: verified rules, what actually happened and what to correct
PLAN: next tactic and predicted observable effect for a trial
MODE: turns or live
Follow the latest mode guide for action fields. If switching to turns include one ACT. If switching to live give PLAN or a one-shot ACT."""
OPENING_MODE_PROMPT = """Choose MODE from the brief, controls and first playable scene. A grid or menu animation alone does not decide. If live, give MODE: live — use PLAN for ongoing play, or one-shot ACT (e.g. tap w, click X Y; wait MS; click U V) to test one hypothesis without entering turns. If turns, give MODE: turns and one ACT (click X Y, drag X Y X2 Y2, tap KEY) or use board Python tools."""
TURN_GUIDE = """If turns: reply MODE: turns. Give ACT: one deliberate command (tap KEY, click X Y, drag X Y X2 Y2, cell c r, wait MS) or use python. Verify one outcome before chaining moves. If there is no readable grid, use screen coordinates or keys."""
TURN_TOOLS = '''Settled board. Choose how to act from what changes between moves. Use python to compute, test or execute. For a single known move, ACT: cell c r clicks a zero-based cell. drag cell c1 r1 c2 r2 drags between cells. click X Y uses screen coordinates. Separate cells with semicolons.
grid=(cols,rows), cell(c,r) gives center xy. board[row][col] is a visual ID, not a value. Check NOW and objects[id] (cells, rgb, shape, relative rotation). IDs can be ambiguous. In play()/repeat() bare pairs and quadruples on a board always mean cells. For screen points use ("click",b.x,b.y), ("drag",x1,y1,x2,y2) or command strings. history[i]=(command,before,after), moves[i]=action or None, changes(i) gives (col,row,old,new).
{guide}
play(path,step) checks each prediction before continuing. For private states use play(path,step,start=state,render=to_board) where to_board returns visual IDs. play(actions) alone sends up to 8 moves while the board changes. It cannot tell whether your intended effect occurred.
When the next choice depends on the result, define choose(b) and submit repeat(choose). Each call gets the latest 2D visual ID board. You can reuse your perception code with fresh s.rgb(x,y), cell, objects and changes(). Return one action, ranked key names, or None to stop. Keep observations in mem. Return None or "DONE reason" to share final mem with Coach. Compare the intended effect with what changed, including counters. Replan as you go. Repeat keeps playing during reviews.
Plain defs (or @lru_cache) and small literal constants can be reused. Planning has up to 16 CPU seconds per call, less near deadline. Later repeat moves have 1 CPU second each.'''
TURN_SEARCH = '''For a deterministic puzzle, infer ONE short step(b,a) from the observed changes and visible pieces. It gets a fresh board. Return the resulting board or None if unknown. Define actions(b) for legal choices and goal(b) from the objective. Prefer built-in BFS on board directly. Submit a verified solution in the SAME call, not just print it:
bad = check_history(step)
if bad: print(bad[0], changes(bad[0][0]))
else:
    p = search(board, actions, step, goal)
    if p and p[0]: play(*p)
search returns (moves, predicted boards) up to 64 steps. Reuse working functions across levels. If stuck, check the first mismatch or an untested interaction. With limited moves, try alternatives in Python before spending a move. If a plan no longer fits, compare alternatives with a fresh attempt where available.
For uncertain rules, play([a]) can test a prediction. Learn from the actual result. For budgeted choices consider DP. For varying outcomes consider expected value over possible replies (expectimax). Test stronger ideas as evidence accumulates.'''


SCREEN_PROGRAM = ('ACT directly or submit a Python program to take control. play(["click X Y","drag X Y X2 Y2"]) runs fixed inputs. '
                  'For changing targets use repeat(choose). On a screen choose(s) returns one command or short sequence, or "" to observe again. '
                  'Keep observations in s.mem. Return None or "DONE reason" to share final mem with Coach.')

def _mode_guide(track, include_analysis=True):
    head = (PY_ANALYSIS,) if include_analysis else ()
    if track == 'trial':
        return '\n'.join(head + (TRIAL_GUIDE, SCREEN_PROGRAM))
    if track == 'live':
        return '\n'.join(head + (CTL_COACH, CTL_SCOPE, SCREEN_PROGRAM))
    planning = (TURN_TOOLS.format(guide=TURN_SEARCH) if track == 'board' else
                'Python planning: up to 16 CPU seconds per call, less near deadline. ' + SCREEN_PROGRAM)
    return '\n'.join(head + (TURN_MEMORY, 'Imports: collections (deque, Counter, defaultdict), heapq, itertools, math, copy, bisect, functools, statistics, random, fractions, decimal, cmath, numbers, re, string, time (monotonic/perf_counter only).', TURN_GUIDE, planning))
COACH_LIFETIME = 300.0


class BackgroundCoach:

    def __init__(self, client):
        self.client = client
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current = None

    def available(self):
        return self.current is None or self.current.done()

    def start(self, request):
        self.current = self.pool.submit(self.client.generate, *request)
        return self.current
