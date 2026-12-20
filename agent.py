# Standalone Qwen agent.
# Optional sample-game solvers: GGA_SAMPLE_ROUTES=1 (from reference/gga-agent-0-429.ipynb).
import os, sys, time, random, warnings, tempfile as _oz_tempfile
from pathlib import Path
import numpy as np

os.environ.setdefault('PYTHONHASHSEED', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
random.seed(0)
np.random.seed(0)
warnings.filterwarnings('ignore')

SAMPLE_ROUTES = os.environ.get('GGA_SAMPLE_ROUTES') == '1'
_NB_SOLVERS_SHA = 'db9f3f0561d5f506b87dc6c257cc3241f180c9913b980fa34e1f8606a985671d'
_NB_SOLVERS = Path(__file__).resolve().parent / 'reference' / 'gga-agent-0-429.ipynb'
_WRITEFILE_SOLVERS = '%%writefile /kaggle/working/solvers/'

if SAMPLE_ROUTES:
    _oz_modules_dir = _oz_tempfile.TemporaryDirectory(prefix='gga-routes-')
    _OZ_MODULE_ROOT = Path(_oz_modules_dir.name)
    sys.path.insert(0, str(_OZ_MODULE_ROOT))

SERVED_MODEL_NAME = os.environ.get('GGA_SERVED_MODEL_NAME', 'flashnext')
SERVED_MODEL_PORT = int(os.environ.get('GGA_SERVED_MODEL_PORT', '8001'))
_LOOPBACK = '127.0.0.1'
FLASH_URL = os.environ.get('GGA_FLASH_URL', 'http://' + _LOOPBACK + ':' + str(SERVED_MODEL_PORT))
FLASH_PROC = FLASH_ARGS = FLASH_ENV = None
NOTEBOOK_START_TIME = time.time()


def _flash_healthy(timeout=2.0):
    import urllib.request
    try:
        with urllib.request.urlopen(FLASH_URL + '/health', timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def launch_flash():
    raise RuntimeError('Standalone ozertuu generic export cannot launch or restart SGLang')


def show_log_tail(*args, **kwargs):
    pass

# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# 3. Model backend: Qwen3.8-Flash-Next over SGLang's OpenAI-compatible API, plus a manager that waits for the server
#    and relaunches it if it dies.
import base64, contextlib, io, json, os, re, signal, threading, time, urllib.request
from PIL import Image


COACH_THINK = 2000   # tokens of coach reasoning per call (0: thinking off)
COACH_STATS = {'calls': 0, 'fallbacks': 0, 'think_chars': 0, 'seconds': 0.0}


CONVO_WINDOW = 98304     # server context, including this request and its continuation
CONVO_KEEP_TOKENS = 36864  # low-water mark for recent complete exchanges after eviction
COACH_STATS.update(prompt_tokens=0, cached_tokens=0, trims=0, errors=0, think_in_content=0)
CONVO_THINK_IN_CONTENT = False   # set if the server refuses reasoning_content in earlier assistant turns


# A fresh interpreter per request. No game objects, files, network or action channel.
_COMPUTE_WORKER = r'''
import ast, sys, json, math, heapq, itertools, collections, dis, traceback, builtins, time
from types import SimpleNamespace
if 'payload' not in globals(): payload = json.loads(sys.stdin.buffer.readline())
if sys.platform.startswith('linux'):
    import resource, signal
    def cpu_limit(sig, frame):
        signal.signal(sig, signal.SIG_DFL)
        while frame and frame.f_code.co_filename not in ('compute','retained'):
            frame = frame.f_back
        if frame:
            print(f'{frame.f_code.co_filename} L{frame.f_lineno} {frame.f_code.co_name}',file=sys.stderr,flush=True)
        if globals().get('output'): print(output[-400:],file=sys.stderr,flush=True)
        signal.raise_signal(sig)
    signal.signal(signal.SIGXCPU, cpu_limit)
    resource.setrlimit(resource.RLIMIT_AS, (1024<<20,)*2)
    cpu = payload.get('cpu',1)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu,cpu+1))
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
w,h = payload['size']
if 'pixels' not in globals(): pixels = sys.stdin.buffer.read()
crops = []
def inspect(x0,y0,x1,y1):
    if len(crops)>=2 or not (0<=x0<x1<=999 and 0<=y0<y1<=999):
        raise ValueError('inspect: up to two rectangles in 0..999')
    crops.append([int(v) for v in (x0,y0,x1,y1)])
def rgb(x,y):
    if not (0 <= x <= 999 and 0 <= y <= 999):
        raise ValueError('coordinates must be 0..999')
    i = 3*(round(y*(h-1)/999)*w+round(x*(w-1)/999))
    return tuple(pixels[i:i+3])
def cell(c,r):
    xs,ys = payload['grid']
    if not (0 <= c < len(xs)-1 and 0 <= r < len(ys)-1):
        raise ValueError('out of grid')
    return tuple(round(999*(axis[i]+axis[i+1])/2) for axis,i in ((xs,c),(ys,r)))
output = ''
def emit(*args,sep=' ',end='\n'):
    global output
    output += sep.join(map(str,args))+end
    if len(output)>12288:
        output = output[:8100]+'\n... output shortened ...\n'+output[-4100:]
import copy, bisect, cmath, functools, statistics, random, fractions, decimal, numbers, re, string
# Project public numerical APIs, not module globals (some reference sys, os or file loaders).
api = {}
for mod in (math,cmath,itertools,collections,heapq,bisect,statistics,random,fractions,decimal,numbers,re):
    names = getattr(mod,'__all__',vars(mod))
    api[mod.__name__] = SimpleNamespace(**{k:getattr(mod,k) for k in names
        if not k.startswith('_') and k not in ('SystemRandom','namedtuple','seed','getstate','setstate')})
api['functools'] = SimpleNamespace(**{k:getattr(functools,k) for k in
    'cache lru_cache partial reduce cmp_to_key cached_property total_ordering'.split()})
api['string'] = SimpleNamespace(**{k:v for k,v in vars(string).items() if not k.startswith('_') and isinstance(v,str)})
api['copy'] = SimpleNamespace(copy=copy.copy,deepcopy=copy.deepcopy)
import difflib
api['difflib'] = SimpleNamespace(SequenceMatcher=difflib.SequenceMatcher,get_close_matches=difflib.get_close_matches)
api['time'] = SimpleNamespace(monotonic=time.monotonic,perf_counter=time.perf_counter)
# Report a stalled expansion only if the entire program made just one pop.
class ObservedQueue(collections.deque):
    pops = 0
    def popleft(self):
        item = super().popleft()
        ObservedQueue.pops += 1
        return item
api['collections'].deque = ObservedQueue
def load(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in api:
        raise ImportError('available: '+', '.join(api))
    return api[name]
safe = {k:getattr(builtins,k) for k in (
        'abs all any ascii bin bool bytearray bytes callable chr classmethod complex dict divmod enumerate '
        'filter float format frozenset hash hex int isinstance issubclass iter len list map max memoryview '
        'min next object oct ord pow property range repr reversed round set slice sorted staticmethod str '
        'sum super tuple zip __build_class__').split()}
safe.update({k:v for k,v in vars(builtins).items() if isinstance(v,type) and issubclass(v,Exception)})
def public_hasattr(obj, name):
    return type(name) is str and not name.startswith('_') and hasattr(obj, name)
safe.update(print=emit, deque=ObservedQueue, __import__=load, type=lambda obj: type(obj),
            hasattr=public_hasattr, __name__='compute')
MAX_PATH = 64
plan = []
policy = []
def repeat(fn):
    if not payload.get('turns'): raise ValueError('repeat is available in turns mode')
    if policy or plan or not callable(fn):
        raise ValueError('choose one repeat(function) OR play(...)')
    policy.append(fn)
def play(actions, predictions=None, *, start=None, render=None):
    if not payload.get('turns'): raise ValueError('play is available in turns mode')
    if not isinstance(actions,(list,tuple)) or not actions or plan:
        raise ValueError('need one nonempty play plan')
    unverified = predictions is None
    if unverified: predictions = ()
    # A custom solver must map its own state back to observable IDs.
    if start is not None or render is not None:
        if not callable(predictions) or not callable(render) or freeze(render(start)) != freeze(payload['board']):
            raise ValueError('play(path,step,start=state,render=to_board) must reproduce NOW')
        step, predictions, state = predictions, [], start
        for a in actions:
            state = step(state,a)
            if state is None:
                raise ValueError('unknown transition at move '+str(len(predictions)+1))
            predictions.append(freeze(render(state)))
    if callable(predictions) and isinstance(actions,(list,tuple)):
        step, predictions, state = predictions, [], freeze(payload['board'])
        for a in actions:
            state = advance(step,state,tuple(a) if isinstance(a,list) else a)
            if state is None:
                emit('Your step returned None on visual IDs; check the input representation. Unsent:',actions[len(predictions):])
                actions = actions[:len(predictions)]
                if not actions: return
                break
            predictions.append(state)
    if not isinstance(actions,(list,tuple)) or not isinstance(predictions,(list,tuple)):
        raise ValueError('play expects a list of actions and a list of predictions')
    if len(predictions)>len(actions):
        raise ValueError('more predictions than actions')
    if unverified:
        if len(actions)>8:
            emit('Unpredicted sequence capped at 8. Unsent tail:',actions[8:])
            actions = actions[:8]
    elif len(predictions)<len(actions)-1:
        emit('No further verified moves. Unsent tail:',actions[len(predictions)+1:])
        actions = actions[:len(predictions)+1]
    for i,a in enumerate(actions):
        after = predictions[i] if i<len(predictions) else None
        if not unverified and after is None and i+1<len(actions):
            raise ValueError('missing intermediate prediction')
        plan.append([a,after])
objects = {int(k):v for k,v in payload['objects'].items()}
for obj in objects.values():
    obj['cells'] = [tuple(pos) for pos in obj['cells']]
def changes(index=-1):
    if not payload['history']: return []
    _,before,after = payload['history'][index]
    return [(x,y,t,after[y][x]) for y,r in enumerate(before) for x,t in enumerate(r) if t!=after[y][x]]
moves = [tuple(a) if isinstance(a,list) else a for a in payload['moves']]
def freeze(state):
    if not isinstance(state,(tuple,list)) or not state or not all(
        isinstance(r,(tuple,list)) and len(r)==len(state[0]) for r in state) or (
        set(map(type,itertools.chain.from_iterable(state))) - {int}):
        raise ValueError('expected rectangular board of integer visual IDs')
    return tuple(map(tuple,state))

def advance(transition,state,action):
    predicted = transition(list(map(list,state)),action)
    if predicted is None:
        return None
    predicted = freeze(predicted)
    if len(predicted)!=len(state) or len(predicted[0])!=len(state[0]):
        raise ValueError('transition changed board dimensions')
    return predicted

def check_history(transition):
    errors = []
    tested = 0
    boundaries = {i for i,v in enumerate(payload.get('boundaries',[])) if v}
    if boundaries:
        emit('Skipped possible boundaries at history indices',sorted(boundaries))
    for i,((cmd,before,after),a) in enumerate(zip(payload['history'],moves)):
        if i in boundaries or a is None:
            continue
        tested += 1
        try:
            guess = advance(transition,before,a)
            delta = [(x,y,guess[y][x] if guess else None,v) for y,r in enumerate(after)
                     for x,v in enumerate(r) if not guess or guess[y][x]!=v][:5]
            if delta:
                errors.append((i,a,delta if guess else 'returned None on observed action'))
        except Exception as exc:
            errors.append((i,a,type(exc).__name__+': '+str(exc)[:120]))
    emit('history checked',tested,'of',len(moves),'mismatches',len(errors),
         'first (index,move,col/row/predicted/seen):',errors[:1] if tested else 'no evidence')
    return errors

def search(start,actions,transition,goal):
    # Parent links avoid copying whole paths. Only play() or repeat() can submit a proposal.
    start = freeze(start)
    parent = {start:None}
    queue = collections.deque([(start,0)])
    fixed = None if callable(actions) else tuple(actions)
    trials = 0
    def stats():
        emit('BFS: visited',len(parent),'tried',trials,'first action',str(first)[:80],
             'root candidates',root,'new successors',children)
    first, root, children = None, 0, 0
    solved = goal(list(map(list,start)))
    while queue:
        state,depth = queue.popleft()
        if solved:
            path,boards = [],[]
            while parent[state] is not None:
                boards.append(list(map(list,state)))
                state,a = parent[state]
                path.append(a)
            stats()
            emit('search found',len(path),'moves')
            return path[::-1],boards[::-1]
        if depth>=MAX_PATH:
            continue
        for a in (actions(list(map(list,state))) if fixed is None else fixed):
            if depth==0:
                if not root: first = a
                root += 1
            trials += 1
            if trials>48000 or len(parent)>=12000:
                stats()
                emit('Search budget reached; reduce branching. No impossibility proved.')
                return None
            if not (isinstance(a,str) or isinstance(a,(tuple,list)) and len(a) in (2,4) and
                    all(type(v) is int and 0<=v<n for v,n in zip(a,(len(state[0]),len(state))*2))
                    and (len(a)==2 or a[:2]!=a[2:])):
                raise ValueError('use a cell, a drag with distinct endpoints, or a key name')
            a = tuple(a) if isinstance(a,list) else a
            nxt = advance(transition,state,a)
            if nxt is not None and nxt not in parent:
                if not depth: children += 1
                parent[nxt] = state,a
                if goal(list(map(list,nxt))):
                    solved = True
                    queue.appendleft((nxt,depth+1))
                    break
                queue.append((nxt,depth+1))
    stats()
    emit('No path found within 64 steps under this model. Recheck rules or try a subgoal.')
    return None

ns = dict(__builtins__=safe,mem=ast.literal_eval(payload.get("scratch","{}")),objects=objects,changes=changes,rgb=rgb,cell=cell,grid=tuple(payload['shape']),
          moves=moves,check_history=check_history,search=search,diff_regions=lambda:payload['diff'],
          board=payload['board'],history=payload['history'],play=play,repeat=repeat,
          source=lambda name:payload['helpers'].get(name,'No such helper'))
if 'events' in payload:
    def observe(i):
        if type(i) is not int or not 0<=i<len(payload['events']):
            raise ValueError('Pick an event in history().')
        if not crops: crops.append(i)
        return payload['events'][i]
    ns.update(history=lambda:list(enumerate(payload['events'])),observe=observe)
if 'samples' in payload:
    samples = []
    for width,height in reversed(payload['samples']):
        size = width*height*3
        samples.insert(0,((width,height),memoryview(pixels)[-size:]))
        pixels = memoryview(pixels)[:-size]
    def trial_rgb(i,x,y):
        if not (0<=i<len(samples) and 0<=x<=999 and 0<=y<=999):
            raise ValueError('Check trial index and 0..999 coordinates')
        (width,height),raw = samples[i]
        j = 3*(round(y*(height-1)/999)*width+round(x*(width-1)/999))
        return tuple(raw[j:j+3])
    ns['trial_rgb'] = trial_rgb
if payload.get('array') or 'sense' in payload:
    sys.path.append(payload.get('array') or payload['sense']['packages'])
    try: import numpy as _np
    except Exception as exc:
        print(json.dumps(['NumPy import failed: '+str(exc)[:300],None,[],None]))
        sys.exit(0)
if payload.get('turns'):
    ns['inspect'] = inspect
    if payload.get('array'):
        ns['img'] = _np.frombuffer(pixels,_np.uint8,count=w*h*3).reshape(h,w,3)
if 'sense' in payload:
    meta = payload['sense']
    _math = math
    try:
        import cv2 as _cv
    except ImportError:
        _cv = None
    exec(meta['api'])
    shape = meta['shape']
    view = _np.frombuffer(pixels,_np.int16,math.prod(shape),w*h*3).reshape(shape)
    offset = w*h*3+view.nbytes
    prev = None
    if meta['prev']:
        prev = _np.frombuffer(pixels,_np.int16,view.size,offset).reshape(shape)
        offset += view.nbytes
    mask = _np.frombuffer(pixels,bool,offset=offset).reshape(shape[:2]) if meta['mask'] else None
    track = SimpleNamespace(view=view, dt=meta['dt'], shift=meta['shift'], static_mask=lambda:mask)
    state = CtlState(view,prev,{},meta['time'],0,'',track)
    pixel = state.pixel
    ns['s'] = SimpleNamespace(mem=ns["mem"], pixel=pixel, rgb=pixel, find=state.find, moving=state.moving, me=state.me, fg=state.fg, scan=state.scan, vscan=state.vscan,
                             nearest=state.nearest, dist=state.dist, lead=state.lead,
                             shift=state.shift, W=state.W, H=state.H, t=state.t)
reserved = set(ns)
def validate(tree):
    for node in ast.walk(tree):
        if isinstance(node,ast.Attribute) and (node.attr.startswith(('_','gi_','cr_','ag_','tb_','f_'))
                or node.attr in ('format_map','format','mro','tofile','fromfile','dump','dumps','ctypes','setflags','base','data','getfield','setfield')):
            raise ValueError('private or indirect attribute '+node.attr)
        if isinstance(node,ast.Name) and node.id.startswith('__'):
            raise ValueError('private name')
        if isinstance(node,(ast.Import,ast.ImportFrom)) and any(a.name.startswith('_') or a.name=='*' for a in node.names):
            raise ValueError('explicit public imports only')

def standalone(fn,literals):
    # Restrict what is replayed on future turns, not what may run in this call.
    if fn.decorator_list or any(isinstance(n,ast.Global) for n in ast.walk(fn)):
        return False
    fn.returns = None
    for arg in ast.walk(fn.args):
        if isinstance(arg,ast.arg):
            arg.annotation = None
    for defaults in (fn.args.defaults,fn.args.kw_defaults):
        for i,arg in enumerate(defaults):
            if arg is None: continue
            if isinstance(arg,ast.Name) and arg.id in literals:
                defaults[i] = literals[arg.id]
            if (isinstance(arg,ast.Attribute) and isinstance(arg.value,ast.Name)
                    and arg.value.id=='time' and arg.attr in ('monotonic','perf_counter')
                    and ns.get('time') is api['time']):
                continue
            try: ast.literal_eval(defaults[i])
            except (ValueError,TypeError): return False
    return True
def globals_used(code):
    # Only executable global loads count, including nested functions and comprehensions.
    names = set()
    for op in dis.get_instructions(code):
        if op.opname == 'LOAD_GLOBAL':
            names.add(op.argval)
        elif op.opname == 'LOAD_CONST' and isinstance(op.argval,type(code)):
            names.update(globals_used(op.argval))
    return names
try:
    old = {}
    for key,source in payload['helpers'].items():
        try:
            tree = ast.parse(source)
            validate(tree)
            exec(compile(tree,'retained','exec'), ns)
            old[key] = source
        except Exception as exc:
            emit('Skipped helper',key,type(exc).__name__,str(exc)[:100])
    restored = {key:ns[key] for key in old}
    text = payload['code']
    tree = ast.parse(text)
    validate(tree)
    failure = None
    try:
        # Display a final value once, without replaying any side effects.
        tail = tree.body.pop() if tree.body and isinstance(tree.body[-1],ast.Expr) else None
        exec(compile(tree,'compute','exec'),ns)
        if tail:
            value = eval(compile(ast.Expression(tail.value),'compute','eval'),ns)
            if value is not None: emit(value)
    except Exception as exc:
        failure = exc
        plan.clear()
        policy.clear()
    if ObservedQueue.pops==1 and not plan and not policy:
        emit('Only one deque pop overall. If no solution, check successors and action format.')
    if 'result' in ns:
        emit(ns['result'])
    imports = [n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    saved = {}
    literals = {}
    for stmt in tree.body:
        if isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name):
            key = stmt.targets[0].id
            try:
                value = ast.literal_eval(stmt.value)
                if key not in reserved and key not in safe and len(repr(value))<=2048 and key in ns and repr(value)==repr(ns[key]):
                    literals[key] = stmt.value
            except (ValueError,TypeError):
                # Keep small derived constants for repeat. Never capture observations
                # or execute the original expression again on subsequent boards.
                if not (policy and key.isupper() and key in ns and key not in reserved and key not in safe
                        and (type(ns[key]) in (int,float) or
                             (type(ns[key]) in (list,tuple,dict) and len(ns[key])<=256))):
                    continue
                expr = compile(ast.Expression(stmt.value),'table','eval')
                names = globals_used(expr) | {op.argval for op in dis.get_instructions(expr) if op.opname=='LOAD_NAME'}
                if names - literals.keys() - {'range','len','tuple','list','dict'}:
                    continue
                try:
                    value = repr(ns[key])
                    if len(value)<=2048 and ast.literal_eval(value)==ns[key]:
                        literals[key] = ast.parse(value,mode='eval').body
                except (SyntaxError,ValueError,TypeError,RecursionError):
                    pass
    for fn in tree.body:
        if not isinstance(fn,ast.FunctionDef) or not callable(ns.get(fn.name)):
            continue
        if failure and (fn.name in old or getattr(ns[fn.name],'__code__',None) is None
                        or ns[fn.name].__code__.co_firstlineno != fn.lineno):
            continue
        if fn.name in safe or fn.name in reserved or len(fn.name)>48:
            emit('Not retained: reserved or long name',fn.name)
            continue
        if not standalone(fn,literals):
            emit('Ran this turn only:',fn.name)
            continue
        used = globals_used(compile(ast.unparse(fn),'fn','exec'))
        # Bind only referenced constant literals, never a board or a computed plan.
        for key in sorted(used & literals.keys()):
            if not any(arg.arg==key for arg in ast.walk(fn.args) if isinstance(arg,ast.arg)):
                fn.args.kwonlyargs.append(ast.arg(arg=key))
                fn.args.kw_defaults.append(literals[key])
        used.update(n.id for arg in fn.args.defaults+fn.args.kw_defaults if arg for n in ast.walk(arg) if isinstance(n,ast.Name))
        deps = [n for n in imports if any((a.asname or a.name) in used for a in n.names)]
        source = ast.unparse(ast.Module(body=deps+[fn],type_ignores=[]))
        saved[fn.name] = source
    library = {**old,**saved}
    while True:
        invalid, links = {}, {}
        for name,src in library.items():
            code = compile(src,'fn','exec')
            local = {op.argval for op in dis.get_instructions(code) if op.opname=='STORE_NAME'}
            required = globals_used(code)-local-safe.keys()-reserved
            links[name] = required & library.keys()
            missing = required-library.keys()
            if missing:
                invalid[name] = sorted(missing)
        if not invalid: break
        for name,missing in invalid.items():
            if name in old and library[name]!=old[name]:
                library[name] = old[name]
                emit('Keeping prior definition of',name)
            else:
                del library[name]
            emit('Not retained:',name,'pass as arguments:',missing)
    if len(library)>16 or sum(map(len,library.values()))>49152:
        # Pack complete dependency groups. Keep execution order and bound cyclic graphs.
        keep = set()
        roots = [k for k in library if policy and ns.get(k) is policy[0]]
        for root in roots + list(reversed(saved)) + list(reversed(library)):
            if root in keep or root not in library:
                continue
            group, stack = set(), [root]
            while stack and len(keep)+len(group)<=16:
                key = stack.pop()
                if key not in keep and key not in group:
                    group.add(key)
                    stack.extend(links[key])
            if len(keep)+len(group)<=16 and sum(len(library[k]) for k in keep|group)<=49152:
                keep.update(group)
        emit('Helper budget (16 defs/49152 chars), not retained:', ', '.join(k for k in library if k not in keep)[:180])
        library = {k:v for k,v in library.items() if k in keep}
    name = None
    if failure is not None: raise failure
    extra = []
    if 'scratch' in payload:
        scratch = repr(ns['mem'])
        try:
            if (type(ns['mem']) is not dict or len(scratch.encode())>32768
                    or ast.literal_eval(scratch)!=ns['mem']):
                raise ValueError()
        except (ValueError,TypeError,SyntaxError,RecursionError):
            raise ValueError('mem must be a literal dict <=32 KiB. Previous mem kept. Reduce data and retry.')
        extra = [scratch]
    if policy:
        name = next((n for n in library if ns.get(n) is policy[0]),None)
        if plan or not name or (name in saved and library.get(name)!=saved[name]):
            raise ValueError('repeat needs a retained function and no separate play. '+output[-220:])
        # A rejected redefinition must never silently dispatch the previous callable.
        pending, checked = [name], set()
        while pending:
            key = pending.pop()
            if key in checked: continue
            checked.add(key)
            if (library[key]!=saved[key] if key in saved else ns.get(key) is not restored.get(key)):
                raise ValueError(f'repeat: replacement {key} not retained. Prior version not run. '+output[-220:])
            pending.extend(links[key])
        # Use the same retained definitions on the first and all subsequent boards.
        env = {k:ns[k] for k in reserved}
        for src in library.values():
            exec(compile(src,'retained','exec'),env)
        # Keep only bounded literal data. The parent never evaluates worker state.
        def snapshot(fn):
            args = {i:v for i,v in enumerate(fn.__defaults__ or ()) if v is not time.monotonic and v is not time.perf_counter}
            kwargs = {k:v for k,v in (fn.__kwdefaults__ or {}).items() if v is not time.monotonic and v is not time.perf_counter}
            return args,kwargs,vars(fn)
        if payload.get('memory'):
            data,states = ast.literal_eval(payload['memory'])
            env['mem'].update(data)
            for key,(args,kwargs,attrs) in states.items():
                fn = env[key]
                if args: fn.__defaults__ = tuple(args.get(i,v) for i,v in enumerate(fn.__defaults__))
                if kwargs: fn.__kwdefaults__.update(kwargs)
                vars(fn).update(attrs)
        action = env[name]([row[:] for row in payload['board']] if payload['board'] else env['img'])
        if action is not None or plan:
            states = {k:snapshot(env[k]) for k in library if any(snapshot(env[k]))}
            memory = repr((env['mem'],states))
            if len(memory)>32768:
                raise ValueError('repeat memory exceeds 32K characters')
            try:
                if ast.literal_eval(memory)!=(env['mem'],states): raise ValueError()
            except (SyntaxError,ValueError,TypeError,RecursionError):
                raise ValueError('repeat memory needs small acyclic literal data')
        if action is not None:
            play([action])
        if len(plan)>1:
            raise ValueError('repeat permits one move per settled board')
        if not plan:
            emit('Policy returned None; hand back to Coach.')
    size = 0
    for i,item in enumerate(plan):
        size += len(json.dumps(item))+2
        if size>65536:
            if not i: raise ValueError('first prediction exceeds plan byte budget')
            output = 'Not saved or sent: '+str(len(plan)-i)+' trailing moves (byte budget). '+output[:200]
            del plan[i:]
            break
    print(json.dumps([output or 'No output; use print or result.', library, plan, name,crops]+([memory] if name and plan and 'memory' in payload else [])+extra))
except Exception as exc:
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename in ('compute','retained')]
    where = ' -> '.join(f'{f.filename} L{f.lineno} {f.name}' for f in frames[-3:])
    line = frames[-1].lineno if frames else getattr(exc,'lineno',None)
    lines = text.splitlines() if not frames or frames[-1].filename=='compute' else []
    stmt = lines[line-1].strip()[:160] if line and 0<line<=len(lines) else ''
    detail = f'{type(exc).__name__} at line {line or "?"}: {str(exc)[:300]}\n{where} {stmt}'
    if type(exc) is NameError and exc.name and payload['board'] and not exc.name.startswith('_'):
        detail += f"\nLocal data needs mem across calls. Store mem[{exc.name!r}] = {exc.name}, then read mem[{exc.name!r}]."
    if output: detail += '\nBefore exception:\n'+output[-1800:]
    print(json.dumps([detail,library if globals().get('failure') is exc and 'library' in globals() else None,[],None]))
'''


def _compute_request(out):
    return re.match(r'(?i)^\s*(?:SCREEN:\s*)?TOOL:\s*python\b', out)


_PY_TOOL = dict(type='function',function=dict(name='python',
    description='Run Python on this observation. Pass only Python source as code. Do not combine with ACT.',
    parameters=dict(type='object',properties=dict(code=dict(type='string')),required=['code'])))


def _tool_messages(messages):
    # Keep trim accounting in complete user/answer pairs. Render tool exchanges only on the wire.
    result = []
    for i,msg in enumerate(messages):
        msg = msg.copy()
        serial = msg.pop('_serial',i)
        batch = msg.pop('_batch',None)
        text = msg.get('content')
        if msg['role']=='user' and isinstance(text,str) and text.startswith('Python observation') and result and result[-1]['role']=='tool':
            result[-1]['content'] = text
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


class _Batch(str):
    pass


_OUT_OF_TIME = 'SCREEN: Time budget exhausted; nothing sent.'
_INCOMPLETE = 'SCREEN: Incomplete post-tool reply; no action sent.'
_NO_PLAN = 'SCREEN: Python did not submit a plan.'
_NO_CONTROLLER = 'SCREEN: No controller installed.'
_FINAL_REQUIRED = 'SCREEN: Final answer required. Python was not run; nothing sent.'

def _turn_mode(mode):
    return bool(re.match(r'^\s*\**\s*turns?\b', mode, re.I))


def _stop_code(text):
    return text.strip().lower().strip('*`.。!！').strip() in ('none','no','stop','n/a','-')


class _Install(str):
    """Validated source, not tool stdout. Recheck against current frames at handoff."""


def _run_calls(convo,out):
    if not isinstance(out,_Batch):
        return _compute(convo,out)
    if any(not code.strip() for code,_ in out.batch):
        return 'Invalid or empty Python arguments in batch. No calls executed. Supply a code string for each call.'
    # One snapshot, independent workers. Never submit two plans for one board.
    for j,(src,_) in enumerate(out.batch):
        if j>=4 or (convo.deadline and time.monotonic()>=convo.deadline):
            return 'Batch or time limit reached. Remaining calls not run.'
        result = _compute(convo,'TOOL: python\n'+src)
        out.batch[j] = (src,str(result))
        if isinstance(result,(_GridPlan,_Install)):
            return result
    return result


def _tool_reply(text):
    """Recover one complete Python request from final text only, never from reasoning."""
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


class _RepeatWorker:
    # A clean Linux interpreter shares a read-only frame with short-lived children.
    # Fork before running model code: neither globals nor CPU limits carry over.
    server = r'''
import sys,os,mmap,json,socket,io,contextlib
sock = socket.socket(fileno=int(sys.argv[1]))
buf = mmap.mmap(int(sys.argv[2]),0,access=mmap.ACCESS_READ)
source = compile(sys.stdin.buffer.read(),'worker','exec')
sys.path.append(sys.argv[3])
for line in sock.makefile('rb'):
    payload = json.loads(line)
    if payload.get('array'):
        # Optional preload. The child returns the actual import error if unavailable.
        with contextlib.suppress(ImportError,MemoryError): import numpy
    pid = os.fork()
    if not pid:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(source,dict(payload=payload,pixels=memoryview(buf)[:payload['length']]))
        sock.sendall(output.getvalue().encode())
        os._exit(0)
    status = os.waitpid(pid,0)[1]
    if status: sock.sendall(b'null\n')
'''

    def __init__(self):
        import socket, mmap, subprocess
        self.lock = threading.Lock()
        self.channel, child = socket.socketpair()
        fd = os.memfd_create('frame')
        try:
            os.ftruncate(fd,16<<20)
            self.buf = mmap.mmap(fd,0)
            self.proc = subprocess.Popen([sys.executable,'-I','-S','-c',self.server,str(child.fileno()),str(fd),
                         os.path.dirname(os.path.dirname(_np.__file__))], pass_fds=(child.fileno(),fd),
                         stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True,
                         env={'OPENBLAS_NUM_THREADS':'1'})
        finally:
            os.close(fd)
            child.close()
        self.proc.stdin.write(_COMPUTE_WORKER.encode())
        self.proc.stdin.close()

    def run(self,data,pixels,wall):
        import subprocess
        with self.lock:
            self.buf[:len(pixels)] = pixels
            self.channel.settimeout(wall)
            self.channel.sendall(json.dumps(dict(data,length=len(pixels))).encode()+b'\n')
            with self.channel.makefile('rb') as f:
                reply = f.readline()
            if not reply or reply==b'null\n': raise ValueError('repeat worker stopped')
            return subprocess.CompletedProcess([],0,reply,b'')

    def close(self):
        if self.proc.poll() is None:
            try: os.killpg(self.proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            self.proc.wait()
        self.channel.close()
        self.buf.close()


def _idle_only(plan,cur,proposal,grid):
    if not plan.first_read: return False
    op = proposal.steps[0][0]
    if op['op']!='click': return False
    for y,row in enumerate(cur):
        for x,v in enumerate(row):
            if v==plan.observed[y][x]: continue
            if v!=plan.first_read[y][x]: return False
            if all(axis[i]<=p/999<=axis[i+1] for axis,i,p in zip(grid,(x,y),op['xy'])): return False
    return True


class _GridPlan(str):
    """Carry typed actions on the originating future, never parse actions from stdout."""
    policy = pending = memory = None

    def __new__(cls, plan, grid, board, note):
        steps = []
        for action, expected in plan:
            if isinstance(action,str) and re.fullmatch(r'(?:click(?: [0-9]{1,3}){2}|drag(?: [0-9]{1,3}){4}|tap \w+)',action,re.I):
                cmd = action
            elif not grid:
                raise ValueError("Use 'click X Y', 'drag X Y X2 Y2' or 'tap KEY' (0..999)")
            elif isinstance(action,list) and len(action)==2 and all(type(x) is int for x in action):
                cmd = _map_cells('cell %d %d'%tuple(action),grid)
            elif isinstance(action,list) and len(action)==4 and all(type(x) is int for x in action):
                ends = [_map_cells('cell %d %d'%tuple(pair),grid).split(' ',1)[1]
                        for pair in (action[:2],action[2:])]
                if ends[0]==ends[1]:
                    raise ValueError('drag needs different endpoints')
                cmd = 'drag '+' '.join(ends)
            elif isinstance(action,str) and re.fullmatch(r'\w+',action) and norm_key(action):
                cmd = 'tap '+norm_key(action)
            else:
                raise ValueError('expected (col,row), (col,row,col2,row2) or key name. '
                                 'For UI outside the board reply MODE: turns and ACT: click X Y (screen 0..999).')
            ops = parse_program('ACT: '+cmd)
            if len(ops)!=1 or ops[0]['op'] not in ('click','tap','drag'):
                raise ValueError('unsupported move')
            if expected is not None and not (board and isinstance(expected,list) and len(expected)==len(board)
                    and all(isinstance(row,list) and len(row)==len(board[0]) and
                            all(type(v) is int for v in row) for row in expected)):
                raise ValueError('each prediction must match board dimensions and contain integer IDs')
            steps.append((ops[0],expected))
        obj = super().__new__(cls,'Python proposed '+(f'{len(steps)} steps. '+note[:180]+' ' if len(steps)>64 else '')+fmt_program([op for op,_ in steps[:64]])+
                              ('. '+note if note and note!='No output; use print or result.' else ''))
        obj.steps, obj.start = steps,board
        obj.screen = not grid or any(isinstance(a,str) and ' ' in a for a,_ in plan)
        if obj.screen and any(pred is not None for _,pred in steps):
            raise ValueError('Use cell coordinates for predicted boards')
        return obj

    def batch(self):
        return [op for op,_ in self.steps[self.index:self.index+64]]

    def progress(self):
        return (f'Plan: {self.sent} sent, {self.index} checked, '
                f'{len(self.steps)-self.sent} unsent of {len(self.steps)}.')


def _compute(convo, out, settled=None, memory=None, current=None):
    import subprocess
    code = out[_compute_request(out).end():].strip()
    if not code:
        return 'No executable code received. Call python once with a nonempty code argument. No other fields.'
    if code.startswith(chr(96)*3):
        match = re.fullmatch(r'\x60{3}(?:python|py)?\s*\n(.*?)\n\x60{3}',code,re.S|re.I)
        if not match:
            return 'Incomplete Python fence. Nothing executed.'
        code = match[1]
    if len(code)>(49152 if convo.deep else 12000):
        return 'Snippet too large.'
    now,prev,box,grid = convo.snapshot
    def raw(buf):
        im = Image.open(io.BytesIO(buf)).convert('RGB')
        return im.crop(box) if box else im
    frame = raw(now) if current is None else current
    if settled is None and re.search(r'(?m)^install\s*\(',code):
        if convo.intro:
            return 'Draft not installed. Give the Actor one PLAN to verify first. You can install after its results.'
        if getattr(convo,'guide',None)!='live':
            return 'install is only available in live mode.'
        try:
            body = _ast.parse(code).body
        except SyntaxError as exc:
            return f'Install rejected: line {exc.lineno}: {exc.msg}'
        # An optional literal print after install has no effect on the submitted function.
        if len(body)>2 and _ast.unparse(body[-2])=='install(control)':
            tail = body[-1]
            if isinstance(tail,_ast.Expr) and isinstance(tail.value,_ast.Call):
                call = tail.value
                if isinstance(call.func,_ast.Name) and call.func.id=='print' and not call.keywords and all(isinstance(a,_ast.Constant) for a in call.args):
                    body.pop()
        # Recognize a literal function wrapper as data. Never run exec or evaluate expressions.
        if (len(body)==3 and isinstance(body[0],_ast.Assign) and len(body[0].targets)==1
                and isinstance(body[0].targets[0],_ast.Name) and isinstance(body[0].value,_ast.Constant)
                and isinstance(body[0].value.value,str) and isinstance(body[1],_ast.Expr)
                and _ast.unparse(body[1])=='exec('+body[0].targets[0].id+')'):
            try:
                inner = _ast.parse(body[0].value.value).body
            except SyntaxError as exc:
                return 'Install rejected: '+exc.msg
            if len(inner)==1 and isinstance(inner[0],_ast.FunctionDef):
                code, body = body[0].value.value, [inner[0],body[2]]
        if (len(body)<2 or not isinstance(body[-2],_ast.FunctionDef) or body[-2].decorator_list
                or body[-2].name!='control' or _ast.unparse(body[-1])!='install(control)'):
            return 'Install rejected: end with a standalone def control(s) then install(control).'
        src = _ast.get_source_segment(code,body[-2])
        probe = ''
        if len(body)>2:
            import symtable
            prefix = '\n'.join(code.splitlines()[:body[-2].lineno-1])
            if re.search(r'(?m)^install\s*\(',prefix):
                return 'Install rejected: use one final install(control).'
            try:
                table = symtable.symtable(src,'controller','exec')
            except SyntaxError as exc:
                return 'Install rejected: '+exc.msg
            def external(t):
                return {x.get_name() for x in t.get_symbols() if x.is_referenced() and x.is_global()}.union(
                    *(external(child) for child in t.get_children()))
            missing = external(table) - set(_SAFE_BUILTINS) - set(_MATH_NAMES) - {'math','random','Point','Blob','control'}
            if missing:
                return 'Install rejected: define inside control(s): '+', '.join(sorted(missing)[:6])
            probe = _compute(convo,'TOOL: python\n'+prefix)
        fn, error = ctl_compile(src)
        if fn is not None:
            snap = getattr(convo,'sense',None)
            samples = getattr(convo,'trial_views',())
            if not samples:
                view = ctl_view(frame)
                samples = [(0.,view)]
                snap = CtlTracker()

                snap.update(view,0.)
            error = ctl_trial(fn,src,samples,snap)
        if error:
            return 'Install rejected: '+error+'\n'+CTL_SCOPE
        candidate = _Install(src)
        if probe:
            candidate.probe = 'Analysis before install: ' + probe[:320]
        return candidate
    board = settled
    if not convo.board_actions:
        board = grid = None
    elif board is None and grid:
        convo.reader.ingest(raw,box,grid)
        board = convo.reader.read(frame,grid) if grid else None
    # A plan may use spare Coach time. Per-move repeat jobs have a separate clock.
    planning = settled is None and (getattr(convo,'repeat_allowed',False) or getattr(convo,'guide',None)=='manual')
    deadline = getattr(convo,'deadline',None) if settled is None else None
    wall = 17.5 if planning else 1.5
    if deadline is not None:
        wall = min(wall,deadline-time.monotonic()-.5)
        if wall < .15:
            return 'Coach deadline reached before computation. Nothing sent.'
    cpu = min(16,max(1,int(wall-.5))) if planning else 1
    data = dict(cpu=cpu, turns=convo.board_actions, memory=memory, size=frame.size, code=code, helpers=convo.helpers, grid=grid or [[],[]],
                objects=convo.reader.describe(board) if board else {},
                board=board,history=list(convo.reader.history) if board else [],
                moves=list(convo.reader.moves) if board else [],
                boundaries=list(convo.reader.boundaries) if board else [],
                shape=[len(a)-1 for a in grid] if grid else [0,0],
                diff=change_report(raw(prev),frame) if prev else 'No prior frame.')
    functions = code+'\n'+'\n'.join(convo.helpers.values())
    if convo.board_actions and (not grid or re.search(r'\bimg\b',functions)):
        data['array'] = os.path.dirname(os.path.dirname(_np.__file__))
    if settled is None:
        data['scratch'] = convo.scratch
    extra = b''
    if not planning and settled is None and getattr(convo,'guide',None)=='live':
        data['live'] = True
        data['events'] = [line for line,_,_ in convo.events]
        if convo.samples and 'trial_rgb' in code:
            data['samples'] = [im.size for im in convo.samples]
            wall = min(3.,deadline-time.monotonic()-.5) if deadline else 3.
        if re.search(r'\bs\b', code+'\n'+'\n'.join(convo.helpers.values())):
            # NumPy loads only in snapshot workers. Count import time against the
            # Coach deadline, not the model's short computation window.
            wall = min(3.,deadline-time.monotonic()-.5) if deadline else 3.
            if not hasattr(_compute,'sense_api'):
                # The evaluation loader may execute the agent without registering
                # its module. Extract these definitions once from the agent file.
                src = Path(__file__).read_text(encoding='utf-8-sig')
                lines = src.splitlines(keepends=True)
                names = {'Blob', '_blob_stats', 'ctl_blobs', 'CtlState',
                         'ctl_motion_mask', 'lead', '_clamp'}
                _compute.sense_api = f'CTL_CELL={CTL_CELL}\nCTL_TOL={CTL_TOL}\nCTL_SHIFT_MIN={CTL_SHIFT_MIN}\n' + '\n'.join(
                    ''.join(lines[n.lineno-1:n.end_lineno]) for n in _ast.parse(src).body
                    if isinstance(n, (_ast.FunctionDef, _ast.ClassDef)) and n.name in names)
            snap = getattr(convo,'sense',None)
            view = ctl_view(frame)
            if snap and not _np.array_equal(snap.view,view):
                snap = None  # never attach a track or motion history to a different picture
            mask = snap.mask if snap else None
            prior = snap.prev if snap and snap.prev is not None and snap.prev.shape == view.shape else None
            data['sense'] = dict(api=_compute.sense_api,packages=os.path.dirname(os.path.dirname(_np.__file__)),
                                 shape=view.shape, mask=mask is not None, prev=prior is not None,
                                 time=getattr(convo,'snapshot_time',None), shift=snap.shift if snap else (0,0,0),
                                 dt=snap.dt if snap else 0.)
            extra = view.tobytes() + (prior.tobytes() if prior is not None else b'') + (
                mask.astype(bool).tobytes() if mask is not None else b'')
    try:
        hot = settled is not None and sys.platform.startswith('linux') and hasattr(os,'memfd_create')
        pixels = frame.tobytes() if not hot or data.get('array') or re.search(r'\brgb\b',functions) else b''
        if hot and len(pixels)<=16<<20:
            if convo.worker is None: convo.worker = _RepeatWorker()
            try:
                run = convo.worker.run(data,pixels,wall)
            except (OSError,ValueError):
                convo.worker.close()
                convo.worker = None
                raise
        else:
            run = subprocess.run([sys.executable,'-I','-S','-c',_COMPUTE_WORKER],
                  input=json.dumps(data).encode()+b'\n'+pixels+extra+(b''.join(im.tobytes() for im in convo.samples) if 'samples' in data else b''),capture_output=True,
                  env=dict({k:os.environ[k] for k in ('SystemRoot','WINDIR') if k in os.environ},OPENBLAS_NUM_THREADS='1'),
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
        answer, library, plan, policy, *state = json.loads(run.stdout)
        if library is not None and state:
            for region in state.pop(0)[:2]:
                if len(convo.crops)>=2: break
                if type(region) is int and 0<=region<len(convo.events):
                    line,before,after = convo.events[region]
                    for side,picture in [('before',before),('after',after)]:
                        im = raw(picture)
                        im.thumbnail((640,640))
                        convo.crops.extend([dict(type='text',text=f'History {region} {side}: {line}'),
                                            dict(type='image_url',image_url=dict(url=FlashNextBackend._data_url(im)))])
                    break
                x,y,u,v = region
                patch = frame.crop((round(x*(frame.width-1)/999), round(y*(frame.height-1)/999),
                                    round(u*(frame.width-1)/999)+1, round(v*(frame.height-1)/999)+1))
                from PIL import ImageOps
                scale = min(512/max(patch.size),max(1,56/min(patch.size)))
                dims = tuple(max(1,round(n*scale)) for n in patch.size)
                patch = patch.resize(dims,Image.NEAREST if scale>=1 else Image.LANCZOS)
                patch = ImageOps.pad(patch,tuple(max(56,n) for n in dims))
                convo.crops.append({'type':'image_url','image_url':{'url':FlashNextBackend._data_url(patch)}})
                answer += f'\nCrop {len(convo.crops)}: ({x},{y})..({u},{v})'
    except subprocess.TimeoutExpired:
        return f'Compute stopped: wall time limit ({wall:.2f}s). No action sent; prior helpers unchanged.'
    except (OSError,ValueError) as exc:
        return f'Compute stopped ({type(exc).__name__}); reduce search size. Prior helpers unchanged.'
    if (plan or policy) and not convo.board_actions:
        return 'No action sent. play/repeat require a settled turns grid. For a discrete move reply MODE: turns with one ACT.'
    if settled is None and state:
        convo.scratch = state.pop()
    if library is not None:
        convo.helpers = library
    if policy and not plan:
        return 'Policy stopped, no action. '+answer[:500]
    if plan:
        try:
            # A ranked key list is a single choice, never a queued macro.
            ranked = policy and len(plan)==1 and plan[0][1] is None and isinstance(plan[0][0],list) and any(isinstance(k,str) for k in plan[0][0])
            if ranked:
                keys = plan[0][0]
                if not 1<=len(keys)<=8 or not all(isinstance(k,str) for k in keys):
                    raise ValueError('rank 1..8 key names')
                options = [_GridPlan([(key,None)],grid,board,'').steps[0] for key in keys]
                plan = [(keys[0],None)]
            proposal = _GridPlan(plan,grid,board,answer[:300])
            proposal.options = options[1:] if ranked else None
            proposal.policy = policy
            proposal.memory = state[0] if state else None
            return proposal
        except ValueError as exc:
            return f'Not submitted: {exc}'
    if re.search(r"(?m)^NameError at line \d+: name 's' is not defined", answer):
        answer += '\nPython analysis has no s. Use rgb(x,y) and mem.'
    return answer + '\nRetained: ' + _signatures(convo.helpers)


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



def _observations(rows, since):
    lines = [line for t,line,*_ in rows if since is None or t>since]
    if not lines: return ''
    return ('SDK accepted; observed after start frame (not proof of cause; replacement may cut a sequence):\n'
            + '\n'.join(lines))


class CoachConvo:
    """One game's coach conversation: user turns and the coach's replies with their reasoning, appended and
    never rewritten between trims, so SGLang reuses the cached prefix."""

    def __init__(self):
        self.messages, self.turns, self.trims, self.tokens = [], 0, 0, 0
        self.pair_tokens = []
        self.guide = None
        self.programming = False
        self.repeat_allowed = False
        self.helpers, self.snapshot = {}, None
        self.scratch, self.stalled_tools = '{}', 0
        self._worker = [None]  # one shared handle across shallow policy snapshots
        self.latest = None
        self.crops, self.events = [], []
        self.reader = BoardReader()
        self.tool_error = ''
        self.probe_board = None
        self.coding = False
        self.remaining = None
        self.deep = False
        self.deadline = None
        self.intro, self.samples, self.controller_guide = False, [], False
        self.lifetime = COACH_STALE_S
        self.rate = None

    @property
    def worker(self): return self._worker[0]

    @worker.setter
    def worker(self, value): self._worker[0] = value

    @property
    def board_actions(self):
        return self.guide == 'manual' or (self.guide == 'board' and self.repeat_allowed)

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

    def add(self, user, out, thought, size):
        self.messages += [user, self.assistant(out, thought)]
        self.turns += 1
        # After a trim the first usage includes the reinserted brief, journal and system.
        growth = size - self.tokens - (sum(self.pair_tokens) if not self.tokens else 0)
        self.pair_tokens.append(growth if growth > 0 else 8192)
        self.tokens = size or sum(self.pair_tokens)


class FlashNextBackend:
    """Qwen3.8-Flash-Next (125B MoE, 6B active) behind SGLang's OpenAI-compatible API; thinking off, greedy."""
    name = 'flashnext'
    # 6B active params + MTP drafting -> far faster replies than a dense 31B: more decisions, more planning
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
        with urllib.request.urlopen(req, timeout=15 if mode == 'line' else 60) as r:   # a hung actor call must not freeze a game for a minute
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
            out = ((self._post(fb, 60).get('message') or {}).get('content') or '').strip()
        COACH_STATS['seconds'] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        return out

    def _post_full(self, body, timeout):
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return d['choices'][0], d.get('usage') or {}

    def _converse(self, convo, system, images, text, prefill, max_new):
        """A coach call inside the game's conversation (STATEFUL); the turn and reply are appended to it."""
        t0 = time.time()
        parts = []
        for im in images:
            if im.info.get('event_label'):
                parts.append({'type': 'text', 'text': im.info['event_label']})
            parts.append({'type': 'image_url', 'image_url': {'url': self._data_url(im)}})
        user = {'role': 'user', 'content': parts + [{'type': 'text', 'text': text}]}
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': system}] + convo.messages + [user],
                'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'max_tokens': 2800, 'separate_reasoning': False,
                'skip_special_tokens': True,
                'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': True}}
        # Only settled grid turns can spend a long call without the Actor moving.
        deadline = convo.deadline or time.monotonic()+COACH_STALE_S
        def allowance(cap):
            seconds = deadline - time.monotonic()
            if seconds <= 1:
                return 0
            rate = convo.rate or (105 if convo.deep else 65)
            budget = int(seconds * rate * .8)
            return min(cap, budget) if budget>=512 else 0
        old_pairs = len(convo.messages)//2
        overflow = False
        def post(request, timeout):
            nonlocal overflow
            left = deadline-time.monotonic()
            if left <= 1:
                raise TimeoutError('No time for another Coach call')
            def send(q, limit):
                if convo.snapshot:
                    q = dict(q,tools=[_PY_TOOL],messages=_tool_messages(q['messages']),skip_special_tokens=False)
                return self._post_full(q, min(timeout,limit))
            try:
                return send(request, left)
            except urllib.error.HTTPError as exc:
                if exc.code != 400:
                    raise
                detail = exc.read(4096).lower()
                if not re.search(rb'context (?:length|window)|maximum number of tokens|input length.*exceed',detail):
                    raise
                # Evict only prior exchanges. Never re-run Python or orphan an observation.
                if overflow or not old_pairs or deadline-time.monotonic() <= 1:
                    overflow = True
                    raise
                cut = 2*((old_pairs+1)//2)
                while cut < 2*old_pairs and isinstance(convo.messages[cut]['content'], str) and convo.messages[cut]['content'].startswith('Python observation'):
                    cut += 2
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
        if convo.deep:
            budget = allowance(SEARCH_TOKENS+2200)
            body['max_tokens'] = budget - min(2200, budget//4)
        else:
            body['max_tokens'] = allowance(12288 if convo.intro else 3600 if convo.repeat_allowed else 2800)
        if body['max_tokens'] < 128:
            return _OUT_OF_TIME
        global CONVO_THINK_IN_CONTENT
        try:
            ch, usage = post(body, convo.lifetime if convo.intro else SEARCH_LIFETIME if convo.deep else 150)
        except urllib.error.HTTPError as e:
            COACH_STATS['errors'] += 1
            if not overflow and e.code in (400, 422) and not CONVO_THINK_IN_CONTENT and any('reasoning_content' in m for m in convo.messages):
                # the server refused the separate reasoning field: carry the reasoning inside the content
                CONVO_THINK_IN_CONTENT = True
                COACH_STATS['think_in_content'] = 1
                for m in convo.messages:
                    r = m.pop('reasoning_content', None)
                    if r:
                        m['content'] = '<think>\n' + r + '\n</think>\n\n' + m['content']
                body['messages'] = [{'role': 'system', 'content': system}] + convo.messages + [user]
                ch, usage = post(body, convo.lifetime if convo.intro else SEARCH_LIFETIME if convo.deep else 150)
            else:
                raise
        except Exception:
            COACH_STATS['errors'] += 1
            raise
        generated = int(usage.get('completion_tokens') or 0)
        elapsed = time.time()-t0
        if convo.coding and generated>=512 and elapsed>=1:
            rate = generated/elapsed
            convo.rate = rate if convo.rate is None else (convo.rate+rate)/2
        def decode(request, ch, usage, reserve=None):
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
            if reserve is None:
                reserve = 2200 if convo.coding and (not marker or _compute_request(out)) else int(max_new)
            resume_cap = allowance(min(reserve, CONVO_WINDOW - size - 64))
            if ch.get('finish_reason') == 'length' and msg.get('tool_calls'):
                # Native arguments are outside content. Never execute a partial call or batch.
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
                        ch2,u2 = post(repair,60)
                    except (OSError,TimeoutError):
                        COACH_STATS['errors'] += 1
                    else:
                        COACH_STATS['budget_resumes'] = COACH_STATS.get('budget_resumes',0)+1
                        text = (ch2.get('message') or {}).get('content') or ''
                        return thought,text.rpartition('</think>')[-1].strip(),ch2,u2,int(u2.get('prompt_tokens') or 0)+int(u2.get('completion_tokens') or 0)
            elif ch.get('finish_reason') == 'length' and raw and resume_cap>=128:
                if not marker:
                    thought = raw.removeprefix('<think>').strip()
                # Close reasoning only. Preserve partial code/fields byte for byte.
                suffix = '' if marker else '\n</think>\n\n'
                resume = dict(request, continue_final_message=True, max_tokens=resume_cap,
                              messages=request['messages'] + [{'role': 'assistant', 'content': raw + suffix}])
                try:
                    ch2, usage2 = post(resume, 60)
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
            score = re.findall(r'(?im)^[ \t]*\**SCORE:[ \t]*([^\n]*)',out)
            out = _native_reply(ch.get('message') or {},out)
        if convo.snapshot and _compute_request(out):
            before = (convo.scratch, convo.helpers.copy())
            stalls, convo.stalled_tools = convo.stalled_tools, 0
            planning = convo.repeat_allowed or convo.guide=='manual'
            if planning:
                convo.programming = True
            answer = ('Python truncated. No computation ran; shorten it next turn.'
                      if ch.get('finish_reason') == 'length' else _run_calls(convo, out))
            if isinstance(answer,(_GridPlan,_Install)):
                if isinstance(answer,_Install) and score: answer.score = score[-1]
                convo.add(user,out,thought,size)
                COACH_STATS['seconds'] += time.time()-t0
                COACH_STATS['computes'] = COACH_STATS.get('computes',0)+1
                return answer
            # Continue only on a settled board. Reuse the same observation and absolute deadline.
            delivered = None
            repeat_issue = ''
            # Let the opening review use the measured result of a follow-up probe.
            attempts = 3 if planning else 2 if convo.intro else 1
            for attempt in range(attempts):
                target = (7200, 5700, 4600)[attempt] if convo.deep else 4000 if planning else 5096 if convo.intro else 3400
                room = CONVO_WINDOW - size - len(answer.encode()) - 512
                total = allowance(min(target, max(0, room)))
                repair_reserve = min(2200 if convo.deep else 1000, total//2) if total>=1024 else 0
                follow_cap = total - repair_reserve
                retry = planning and follow_cap >= 384
                final_fields = 'MODE and ACT' if convo.guide in ('manual','board') else 'PLAN' if convo.intro else 'PLAN and CODE'
                instruction = ('Think briefly about the first discrepancy. Correct the rule, recheck and submit '
                               'a python tool call ending with play(...) or repeat(fn) when offered, or give a final SCREEN: answer. '
                               'Submit as soon as verified. Use play([a]) for an uncertain probe. Reuse valid functions. Nothing sent.' if retry else
                               f'Give a final SCREEN: answer through {final_fields}. No further tools. '
                               'Check predictions against the next observed result; use only verified steps.')
                if not planning and convo.guide=='live' and follow_cap>=128:
                    retry = True
                    instruction = 'Compare observed play. Give PLAN and CODE: actor, keep working code, or install(control).'
                    if convo.intro:
                        instruction = 'Use the evidence now. Reply SCREEN:, SCORE:, LEARNED:, PLAN: one Actor test and expected visible result.'
                        if attempt: instruction += ' Finish in text now.'
                    elif CTL_SCOPE not in answer:
                        instruction += ' '+CTL_SCOPE
                elif retry and not convo.repeat_allowed:
                    instruction = 'Use screen coordinates with play, repeat, or MODE: turns and ACT. Nothing sent.'
                stalled = retry and convo.repeat_allowed and stalls>=2 and before==(convo.scratch,convo.helpers)
                if retry and re.search(r'\brepeat\s*\(',out):
                    repeat_issue = 'repeat returned no action: '+answer[:450]
                observation = 'Python observation (no actions sent): ' + answer
                follow = {'role': 'user', 'content': observation + '\n'+instruction}
                if not planning and convo.latest:
                    t,raw,box,samples,rows = convo.latest
                    updates = _observations(rows,convo.snapshot_time)
                    if updates and raw==convo.snapshot[0] and box==convo.snapshot[2]:
                        follow['content'] = f'{observation}\n{updates}\nLatest NOW {t:.2f}s unchanged.\n{instruction}'
                        convo.snapshot_time = t
                        convo.trial_views,convo.sense = samples,samples[-1][2] if samples else None
                    elif updates and box==convo.snapshot[2]:
                        im = Image.open(io.BytesIO(raw)).convert('RGB')
                        if box: im = im.crop(box)
                        im.thumbnail((IMG_SIDE,IMG_SIDE))
                        follow['content'] = [
                            {'type':'text','text':f'{observation}\nProbe frame: {convo.snapshot_time:.2f}s.\n{updates}\nLatest NOW {t:.2f}s:'},
                            {'type':'image_url','image_url':{'url':self._data_url(im)}},
                            {'type':'text','text':instruction}]
                        convo.snapshot = raw,convo.snapshot[0],box,None
                        convo.trial_views,convo.snapshot_time = samples,t
                        convo.sense = samples[-1][2] if samples else None
                request = dict(body, messages=body['messages'] + [
                    convo.assistant(out, thought), dict(follow,content=follow['content']+
                        ' Two rounds without progress. Try a safe playable move and check the result.') if stalled else follow],
                    max_tokens=follow_cap,
                    chat_template_kwargs={'enable_thinking':True, 'preserve_thinking':True})
                if convo.crops:
                    last = request['messages'][-1]
                    if convo.events:
                        content = last['content']
                        parts = content if isinstance(content,list) else [dict(type='text',text=content)]
                        follow = request['messages'][-1] = dict(last,content=[*convo.crops,*parts])
                    else:  # A turns inspect crop belongs to this request only.
                        request['messages'][-1] = dict(last,content=[{'type':'text','text':last['content']},*convo.crops])
                    convo.crops.clear()
                try:
                    if not retry:
                        request.update(temperature=0.0, top_k=1, top_p=1.0)
                    ch2, u = post(request, 90 if convo.deep else 60) if follow_cap>=128 else ({},{})
                except (OSError, TimeoutError):
                    COACH_STATS['errors'] += 1
                    ch2, u = {}, {}
                reasoning, final, ch2, u, final_size = decode(request, ch2, u, reserve=repair_reserve)
                COACH_STATS['think_chars'] += len(reasoning)
                score += re.findall(r'(?im)^[ \t]*\**SCORE:[ \t]*([^\n]*)',final)
                final = _native_reply(ch2.get('message') or {},final)
                convo.add(user, out, thought, size)
                COACH_STATS['prompt_tokens'] += u.get('prompt_tokens',0)
                COACH_STATS['cached_tokens'] += (u.get('prompt_tokens_details') or {}).get('cached_tokens',0)
                if ch2.get('finish_reason')=='length' or not final or (_compute_request(final) and not retry):
                    convo.tool_error = 'Incomplete tool follow-up. No action ran. Last Python result: '+answer[:900]
                    final = _INCOMPLETE
                    break
                if not _compute_request(final):
                    convo.add(follow, final, reasoning, final_size)
                    break
                # Share a literal path only for an immediate correction on this same snapshot.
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
                if isinstance(delivered,(_GridPlan,_Install)):
                    if isinstance(delivered,_Install) and score: delivered.score = score[-1]
                    convo.add(follow, final, reasoning, final_size)
                    break
                if attempt+1==attempts or allowance(768)<768 or final==out or final_size+6000>=CONVO_WINDOW:
                    convo.add(follow, final, reasoning, final_size)
                    if re.search(r'\brepeat\s*\(',final):
                        repeat_issue = 'repeat returned no action: '+delivered[:450]
                    elif repeat_issue:
                        repeat_issue += '\nLatest Python result: '+delivered[:900]
                    failure = 'Python returned no plan: ' if planning or convo.intro else 'Controller not installed: '
                    convo.tool_error = (repeat_issue or failure+delivered[:700])+' Nothing sent.'
                    delivered = _NO_PLAN if planning else _NO_CONTROLLER
                    break
                body = dict(body,messages=request['messages'])
                user,out,thought,size,answer = follow,final,reasoning,final_size,delivered
                delivered = None
            COACH_STATS['seconds'] += time.time()-t0
            COACH_STATS['computes'] = COACH_STATS.get('computes',0)+1
            if planning and convo.tool_error and not isinstance(delivered,_GridPlan) and before==(convo.scratch,convo.helpers):
                convo.stalled_tools = stalls+1
            return delivered or final
        if (not out or ch.get('finish_reason')=='length' or 'SCREEN' not in out.upper()) and allowance(int(max_new))<128:
            convo.add(user,_OUT_OF_TIME,thought,size)
            return _OUT_OF_TIME
        if not out or ch.get('finish_reason') == 'length' or 'SCREEN' not in out.upper():
            COACH_STATS['fallbacks'] += 1
            fb = json.loads(json.dumps(body))
            fb.update(tool_choice='none', temperature=0.0, top_p=1.0, top_k=1, max_tokens=max(128,allowance(int(max_new))),
                      chat_template_kwargs={'enable_thinking': False, 'preserve_thinking': True})
            final_fields = 'MODE and ACT' if convo.guide in ('manual','board') else 'PLAN' if convo.intro else 'PLAN and CODE'
            last = fb['messages'][-1]['content'][-1]
            last['text'] = (last['text'] + '\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-3000:]
                            + '\n\nFinal answer only. Start with SCREEN: and finish through '+final_fields+'. No tools.')
            ch2, usage2 = post(fb, 60)
            out = ((ch2.get('message') or {}).get('content') or '').rpartition('</think>')[2].strip()
            out = _native_reply(ch2.get('message') or {},out)
            if _compute_request(out):
                out = _FINAL_REQUIRED
            size = max(size, int(usage2.get('prompt_tokens') or 0) + int(usage2.get('completion_tokens') or 0))
        COACH_STATS['seconds'] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        convo.add(user, out, thought, size)
        # Accept literal grid actions in ACT without evaluating Python from a text field.
        if convo.board_actions and any(_turn_mode(v) for v in re.findall(r'(?im)^MODE:(.*)$', out)):
            act = re.findall(r'(?im)^ACT:[ \t]*(.*)$', out)
            if len(act)==1 and re.match(r'(play|repeat)\s*\(', act[0]):
                try:
                    call = _ast.parse(act[0].strip(), mode='eval').body
                    if not (isinstance(call,_ast.Call) and isinstance(call.func,_ast.Name)
                            and call.func.id=='play' and len(call.args)==1 and not call.keywords):
                        raise ValueError
                    moves = _ast.literal_eval(call.args[0])
                    if not isinstance(moves,(tuple,list)) or not 1<=len(moves)<=64 or not convo.probe_board:
                        raise ValueError('Expected 1..64 moves and a visible board.')
                    first = list(moves[0]) if isinstance(moves[0],tuple) else moves[0]
                    note = 'No predictions. Unsent tail: '+repr(moves[1:])[:200] if len(moves)>1 else ''
                    return _GridPlan([(first,None)],convo.snapshot[3],convo.probe_board,note)
                except (ValueError,SyntaxError,RecursionError) as exc:
                    result = str(exc) or 'Use the python tool with a defined function for code.'
                convo.tool_error = 'ACT not sent. '+result[:300]
                return _NO_PLAN
        return out

    def warmup(self):
        # Pre-compile SGLang ViT/prefill kernels for both GGA 16:10 and 16:9 1024px Actor frames
        for w, h in ((1024, 640), (1024, 576)):
            img = Image.new('RGB', (w, h), (40, 44, 52))
            self.generate('Reply with one word.', [img], 'Say ok.', '', 4, 'line')


class BackendManager:
    """Waits for the SGLang server; relaunches it (once per crash, up to 2 times) if it dies mid-run."""

    def __init__(self):
        self.flash = FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME)
        self.backend, self.state, self.errors, self.relaunches = None, 'starting', 0, 0
        self._last_poll = 0.0
        self.timing = FlashNextBackend.timing

    def _relaunch(self, why):
        print(f'SGLang problem: {why}')
        show_log_tail()
        if self.relaunches >= 2 or FLASH_ARGS is None:
            return
        self.relaunches += 1
        with contextlib.suppress(Exception):
            if FLASH_PROC is not None and FLASH_PROC.poll() is None:
                os.killpg(FLASH_PROC.pid, signal.SIGKILL)
                FLASH_PROC.wait(timeout=60)
        time.sleep(5)   # let the driver release GPU memory
        launch_flash()
        self.backend, self.state = None, 'starting'

    def ready(self):
        if self.state == 'ready':
            return True
        now = time.time()
        if now - self._last_poll < 3.0:
            return False
        self._last_poll = now
        if _flash_healthy(1.5):
            try:
                self.flash.warmup()
                self.backend, self.state, self.errors = self.flash, 'ready', 0
                print(f'Flash-Next ready at notebook {now - NOTEBOOK_START_TIME:.0f}s')
                return True
            except Exception as e:
                print('Flash-Next warm-up failed:', repr(e)[:200])
        if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
            self._relaunch(f'server exited with code {FLASH_PROC.returncode}')
        return False

    def wait_until(self, deadline_s, poll=2.0):
        while time.time() - NOTEBOOK_START_TIME < deadline_s:
            if self.ready():
                return True
            if FLASH_PROC is not None and FLASH_PROC.poll() is not None and self.relaunches >= 2:
                raise RuntimeError('SGLang keeps exiting; see /kaggle/working/serve.log')
            time.sleep(poll)
        return self.ready()

    def generate(self, *args, **kwargs):
        try:
            out = self.flash.generate(*args, **kwargs)
            self.errors = 0
            return out
        except Exception:
            self.errors += 1
            if self.errors >= 3 and not _flash_healthy(2.0):
                self.state, self.backend = 'starting', None
                if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
                    self._relaunch(f'server exited with code {FLASH_PROC.returncode}')
            raise


if 'MANAGER' not in globals():
    MANAGER = BackendManager()

# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# ======================================================================================================
# Generalist Gaming Agent — planner/actor harness around Qwen3.8-Flash-Next
#
# Problem notes
#  - Metric: per game, progress mapped to [0,1] between "do nothing" (0) and a human baseline (1), capped;
#    mean over 16 hidden games decides the rank. Rewards: never idling, escaping menus/game-over fast,
#    understanding unseen rules, and sustained input. Being stuck = 0.
#  - Real-time: 20 fps, decision point every 200 ms, the game never waits. A VLM answers in ~1 s, so
#    one-key-per-reply play wastes ~80% of game time. The `sequence` tool runs a timed input program
#    while the model thinks -> every reply is a 1-2 s program.
#  - Only pixels + a brief reach the agent for 28/32 games; score is read from the screen by the model.
#
# Design (chosen over: RL/decision model — no training signal for unseen games; one big JSON call per
#   step — too many tokens/slow; free chain-of-thought each step — 5-10 s latency kills real-time play)
#  0. MODEL: Qwen3.8-Flash-Next (125B MoE, 6B active, MTP drafting) on SGLang — the same serving stack as the
#     ARC-AGI-3 milestone-2 winner — behind MANAGER (local OpenAI-compatible API, greedy, thinking off).
#  1. ACTOR (every step, ~0.3 s): screenshot + brief + planner notes + input/effect log -> ONE line of a
#     compact command language (~15-25 tokens instead of ~50 JSON tokens), compiled to a `sequence`.
#  2. PLANNER (game start, every 20 s, on stagnation or scene change, ~2 s): 3 screenshots across the
#     last ~8 s + log -> SCREEN/SCORE/LEARNED/PLAN notes (persistent world model, as in the ARC-3
#     winners' harness) + an immediate action.
#  3. GUARDS: frame-diff feedback for every input, a soft no-op memory (screen hash + input that changed
#     nothing, adapted from the ARC-3 noop_repeat_guard), loop detection, refusal tracking with a
#     fallback to single-tool actions, and a deterministic scripted "unstick" cycle for frozen screens.
#  4. PERCEPTION (from GUI-grounding work): faint 0-999 axis grid on every screenshot (axis-grid scaffold).
#  4b. REFLECTION (Gemini-Plays-Pokemon critic, GameVerse failure reflection): the planner reviews the
#     input/effect log like a replay and records causes of lost lives / stalls in LEARNED.
#  4c. SPEED: 6B-active MoE + MTP speculative decoding, newline stop for the actor, no chat history
#     (constant prompt length), server warm-up before the first game.
#  5. DETERMINISM: greedy decoding, one request at a time, replies padded to fixed wall-time slots
#     (ACT_SECONDS / PLAN_SECONDS), all triggers depend on game time and pixels only, no threads.
# ======================================================================================================
import contextlib, dataclasses, io, re, time, hashlib
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gga.protocol import Action, normalize_key

try:
    from gga.protocol import NAMED_KEYS as _NAMED_KEYS
    NAMED_KEYS = {str(k) for k in _NAMED_KEYS}
except Exception:
    NAMED_KEYS = set()
NAMED_LOWER = {k.lower(): k for k in NAMED_KEYS}

# ---- closed-loop controllers written by the coach (after AutoPILOT, Zhao et al. 2026) -----------------
# The actor answers every ~0.5 s, far too slow for shooters, dodging, steering or paddle games. The coach may
# write a small Python function `control(s)` that runs on every observation (every 0.2 s grid point) between
# model replies and plays from the pixels: find objects by colour or motion, aim, steer, dodge. It hands back
# to the actor on a frozen screen, a scene change (menu / game over), a refused input, an error, a slow call,
# 'DONE', or when the coach hands control back to the actor.
import ast as _ast
import builtins as _builtins
import collections as _collections
import math as _math
import random as _random
import re as _re
import sys as _sys
import time as _time

import numpy as _np
from PIL import Image as _Image

CTL_SIDE = 320          # long side (px) of the controller's view of the game area; coordinates are on the 0-999 grid
CTL_CELL = 2            # blobs: pixels within one 4 px cell of each other belong to one blob
CTL_TOL = 30            # default colour tolerance (largest |difference| over R, G, B)
CTL_MAX_ERR = 3         # consecutive failing calls before the controller is dropped
CTL_SLOW_S = 0.12       # a call taking longer than this is a failure
CTL_MAX_LINES = 120000  # lines of controller code one call may execute
CTL_RESEND_S = 1.0      # an unchanged command is re-sent after this long (open-ended holds last 1.6 s)
CTL_SRC_MAX = 8000      # longest controller source accepted (characters, without comment lines)
CTL_STILL = 20           # calls (0.2 s each) without a changed pixel in the game area before handing back
CTL_STILL_PX = 4        # fewer changed pixels (|diff| > CTL_TOL) than this between two calls = no change
CTL_TRACE = 50          # recent calls summarised for the coach (what each query found, what was sent)
CTL_STATIC_S = 5.0      # pixels unchanged this long are static (HUD text, labels, walls): blob.static
CTL_SHIFT_MIN = 0.12    # phase-correlation peak below which the scene's shift is unknown (no evidence then)

_SAFE_BUILTINS = {k: getattr(_builtins, k) for k in (
    'abs', 'min', 'max', 'len', 'range', 'sorted', 'enumerate', 'zip', 'int', 'float', 'round', 'sum', 'any', 'all',
    'list', 'dict', 'tuple', 'set', 'bool', 'str', 'isinstance', 'reversed', 'map', 'filter', 'divmod', 'pow',
    'callable', 'next', 'iter', 'ord', 'chr', 'repr', 'format', 'frozenset', 'slice', 'hex', 'bin',
    'Exception', 'ValueError', 'IndexError', 'KeyError', 'ZeroDivisionError', 'TypeError',
    'ArithmeticError', 'OverflowError', 'NameError', 'LookupError', 'AttributeError', 'StopIteration', 'RuntimeError', 'AssertionError')}
_SAFE_BUILTINS['print'] = lambda *a, **k: None
_SAFE_BUILTINS['hasattr'] = lambda obj, name: type(name) is str and not name.startswith('_') and hasattr(obj, name)
_BAD_NAMES = {'eval', 'exec', 'compile', 'open', 'input', 'globals', 'locals', 'vars', 'getattr', 'setattr',
              'delattr', 'breakpoint', 'exit', 'quit', 'help', 'memoryview', 'type', 'object', 'super', 'dir'}
_BAD_NODES = (_ast.Import, _ast.ImportFrom, _ast.AsyncFunctionDef, _ast.Await, _ast.Yield,
              _ast.YieldFrom, _ast.Global, _ast.Nonlocal, _ast.ClassDef, _ast.With, _ast.AsyncWith, _ast.AsyncFor)
_MATH_NAMES = {k: getattr(_math, k) for k in dir(_math) if not k.startswith('_')}
_IMPORT_OK = _re.compile(r'^\s*(import\s+(math|random)(\s+as\s+\w+)?|from\s+(math|random)\s+import\s+[\w\s,*]+)\s*$')
_FIELD = _re.compile(r'^\s*\**\s*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT|CODE)\s*\**\s*:', _re.I)
_CTL_FILE = '<controller>'


def _make_point(x, y, w=1, h=1):
    ix, iy = int(round(float(x))), int(round(float(y)))
    iw, ih = max(1, int(round(float(w)))), max(1, int(round(float(h))))
    return Blob(ix, iy, iw, ih, 1, ix, iy, ix + iw - 1, iy + ih - 1)


class Blob:
    """A connected patch of pixels; x, y = centre, w, h = size, x0..y1 = box, all on the 0-999 grid; n = pixels."""
    __slots__ = ('x', 'y', 'w', 'h', 'n', 'x0', 'y0', 'x1', 'y1', 'r', 'g', 'b', 'static', 'fill')

    def __init__(self, x, y, w, h, n, x0, y0, x1, y1, r=0, g=0, b=0, static=False, fill=None):
        self.x, self.y, self.w, self.h, self.n = x, y, w, h, n
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.r, self.g, self.b = r, g, b                # mean colour
        self.static = static                            # unchanged for CTL_STATIC_S (HUD, text, walls)
        self.fill = fill                                # fraction of pixel bounding box occupied

    @property
    def rgb(self):
        return (self.r, self.g, self.b)

    def __repr__(self):
        return f'({self.x},{self.y} {self.w}x{self.h}{" static" if self.static else ""})'

    # controllers written for (x, y) tuples work too: p[0], p[1] (p[2], p[3] = w, h), x, y = p, p['x']
    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in Blob.__slots__ and k != 'rgb':
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k]

    def __iter__(self):
        return iter((self.x, self.y))


try:
    import cv2 as _cv
except ImportError:
    _cv = None


def ctl_view(frame, fbox=None):
    """One shared controller view. Preserve isolated highlights on dark fields."""
    im = frame.crop(fbox) if fbox else frame
    pixels = _np.asarray(im if im.mode=='RGB' else im.convert('RGB'))
    return _reduce_pixels(pixels)


def _reduce_pixels(pixels):
    h,w = pixels.shape[:2]
    scale = max(h,w)/CTL_SIDE
    if scale<=1:
        return pixels.astype(_np.int16)
    size = round(w/scale),round(h/scale)
    if _cv is None:
        return _np.asarray(Image.fromarray(pixels).resize(size,Image.BOX),_np.int16)
    out = _cv.resize(pixels,size,interpolation=_cv.INTER_AREA)
    # Select only isolated highlights lost in the reduction, not every contrast edge.
    if scale>2 and _cv.mean(out)[1]<96:
        # Two half reductions count bright pixels in 4x4 tiles. Only inspect isolated peaks.
        gray = _cv.cvtColor(pixels,_cv.COLOR_RGB2GRAY)
        mask = _cv.threshold(gray,145,255,_cv.THRESH_BINARY)[1]
        for _ in range(2):
            mask = _cv.resize(mask,None,fx=.5,fy=.5,interpolation=_cv.INTER_AREA)
        single = _cv.inRange(mask,1,64)
        hits = _cv.findNonZero(_cv.bitwise_and(single, _cv.compare(_cv.blur(mask,(3,3)),8,_cv.CMP_LE)))
        if hits is not None:
            x,y = hits[:,0].T*4
            offsets = _np.arange(4)
            patch = gray[(y[:,None,None]+offsets[None,:,None]).clip(max=h-1),
                         (x[:,None,None]+offsets).clip(max=w-1)]
            dy,dx = _np.divmod(patch.reshape(-1,16).argmax(1),4)
            y,x = y+dy,x+dx
            out[y*size[1]//h,x*size[0]//w] = pixels[y,x]
    return out.astype(_np.int16)


def ctl_blobs(mask, limit=40, min_n=1, img=None, static=None, cell=CTL_CELL, labeler=None):
    """Blobs of a boolean (h, w) mask, largest first (8-connected 2 px cells, so fragments within a cell join);
    with img (h, w, 3) each blob also gets its mean colour; with static (h, w) bool, blob.static = at least 90% of
    its pixels are static."""
    h, w = mask.shape
    C = cell
    # Work on hits only. Preserve cell traversal and the tie-break of equal blobs.
    yb, xb = _np.nonzero(mask)
    if not len(yb):
        return []
    cm = _np.zeros((-(-h // C), -(-w // C)), bool)
    rows, cols = yb // C, xb // C
    cm[rows,cols] = True
    if _cv is not None:
        count,lab = _cv.connectedComponents(cm.view(_np.uint8),connectivity=8)
        n = count-1
    else:
        ys,xs = _np.nonzero(cm)
        on = set(zip(ys.tolist(), xs.tolist()))
        lab = _np.zeros(cm.shape, _np.int32)
        n = 0
        for cell in list(on):
            if cell not in on:
                continue
            n += 1
            on.discard(cell)
            stack = [cell]
            while stack:
                cy, cx = stack.pop()
                lab[cy, cx] = n
                for nb in ((cy - 1, cx - 1), (cy - 1, cx), (cy - 1, cx + 1), (cy, cx - 1), (cy, cx + 1),
                           (cy + 1, cx - 1), (cy + 1, cx), (cy + 1, cx + 1)):
                    if nb in on:
                        on.discard(nb)
                        stack.append(nb)
    lb = lab[rows,cols]
    cnt = _np.bincount(lb, minlength=n + 1)
    ids = _np.flatnonzero(cnt[1:]>=min_n)+1
    order = ids[_np.argsort(-cnt[ids],kind='stable')[:limit]].tolist()
    return _blob_stats(h,w,lb,xb,yb,cnt,order,img,static)


def _blob_stats(h,w,lb,xb,yb,cnt,order,img,static):
    n = len(cnt)-1
    if not order:
        return []
    sx = _np.bincount(lb, weights=xb, minlength=n + 1)
    sy = _np.bincount(lb, weights=yb, minlength=n + 1)
    x0 = _np.full(n + 1, w)
    y0 = _np.full(n + 1, h)
    x1 = _np.zeros(n + 1, int)
    y1 = _np.zeros(n + 1, int)
    _np.minimum.at(x0, lb, xb)
    _np.minimum.at(y0, lb, yb)
    _np.maximum.at(x1, lb, xb)
    _np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img[yb,xb]
        col = [_np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        col = None
    stc = (_np.bincount(lb, weights=static[yb,xb].astype(_np.float64), minlength=n + 1)
           if static is not None and static.shape == (h, w) else None)
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    if len(order)>12:
        # Avoid hundreds of scalar operations on NumPy objects for busy, multicolour scenes.
        cnt,sx,sy,x0,y0,x1,y1 = (a.tolist() for a in (cnt,sx,sy,x0,y0,x1,y1))
        if col is not None:
            col = [a.tolist() for a in col]
        if stc is not None:
            stc = stc.tolist()
    for i in order:
        c = cnt[i]
        rgb = (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c)) if col is not None else (0, 0, 0)
        out.append(Blob(int((sx[i] / c + 0.5) * gx), int((sy[i] / c + 0.5) * gy),
                        max(1, int((x1[i] - x0[i] + 1) * gx)), max(1, int((y1[i] - y0[i] + 1) * gy)), int(c),
                        int(x0[i] * gx), int(y0[i] * gy), int((x1[i] + 1) * gx) - 1, int((y1[i] + 1) * gy) - 1,
                        *rgb, static=bool(stc is not None and stc[i] >= 0.9 * c),
                        fill=float(c) / int((x1[i] - x0[i] + 1) * (y1[i] - y0[i] + 1))))
    return out


def ctl_still(cur, prev):
    """True when (almost) no pixel of the game area changed between two controller views."""
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return _np.count_nonzero(ctl_motion_mask(cur,prev,CTL_TOL)) < CTL_STILL_PX


def ctl_scene_shift(prev,cur,static=None,changed=None):
    if _cv is None or prev is None or prev.shape!=cur.shape:
        return 0,0,0.
    h,w = cur.shape[:2]
    mask = ctl_motion_mask(cur,prev,CTL_TOL) if changed is None else changed
    if static is not None: mask = mask & ~static
    n = _cv.countNonZero(mask.view(_np.uint8))
    if n < .03*h*w: return 0,0,1.
    # Estimate on a reduced image, then require agreement in the original view.
    def gray(a):
        b = _cv.resize(a,(w//2,h//2),interpolation=_cv.INTER_AREA)
        return _cv.transform(b.astype(_np.float32),_np.array([[.299,.587,.114]],_np.float32))
    (x,y),strength = _cv.phaseCorrelate(gray(prev),gray(cur))
    if not strength>.12 or abs(x)>=w/6 or abs(y)>=h/6: return 0,0,0.
    dx,dy = round(x*2),round(y*2)
    if not (dx or dy): return 0,0,1.
    moved = ctl_motion_mask(cur,prev,CTL_TOL,(1000*dx/w,1000*dy/h))
    if static is not None: moved &= ~static
    after = _cv.countNonZero(moved.view(_np.uint8))
    return (dx,dy,1.-after/n) if after*2<=n else (0,0,0.)


class CtlTracker:
    """Screen history for camera motion and stationary pixels."""
    def __init__(self):
        self.box = None
        self.reset()

    def reset(self):
        self.view = self.prev = self.changed_t = None
        self.t = self.dt = 0.
        self.shift = (0.,0.,0.)

    def static_mask(self):
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= CTL_STATIC_S

    def update(self, view, t, cmd=None, scene_change=False):
        if view is None:
            return
        if scene_change or self.view is not None and self.view.shape != view.shape:
            self.reset()
        self.dt = t-self.t
        self.prev, self.view, self.t, static = self.view, view, t, self.static_mask()
        if self.prev is None:
            self.changed_t = _np.full(view.shape[:2],t,_np.float32)
        else:
            changed = ctl_motion_mask(view,self.prev,CTL_TOL)
            dx, dy, pk = ctl_scene_shift(self.prev,view,static,changed)
            h, w = view.shape[:2]
            self.shift = (1000*dx/w,1000*dy/h,pk)
            _np.copyto(self.changed_t,t,where=changed)


def ctl_palette(cur, prev=None, k=9, tracker=None):
    """Text for the coach: the main colours of the game area with their largest blobs (static ones marked), what
    moved, and (with a tracker) which object is the player."""
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(_np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = _np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines, shown, bg = [], 0, None
    for c in _np.argsort(-counts, kind='stable'):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f'  background ({r},{g},{b}) {share:.0%}')
            bg = (r, g, b)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue                                  # too close to the background to find by colour
        bl = ctl_blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f' (+{len(bl) - 6} more)' if len(bl) > 6 else ''
        lines.append(f'  ({r},{g},{b}) {100 * share:.1f}%: ' + ' '.join(map(repr, bl[:6])) + more)
    if prev is not None and prev.shape == cur.shape:
        shift = tracker.shift[:2] if tracker and tracker.shift[2]>=CTL_SHIFT_MIN else (0,0)
        mv = ctl_blobs(ctl_motion_mask(cur,prev,CTL_TOL,shift), limit=6, min_n=2,img=cur)
        lines.append('  moving now: ' + (' '.join(map(repr, mv)) if mv else 'nothing'))
    return '\n'.join(lines)


def ctl_motion_mask(current, previous, tolerance, shift=(0,0)):
    h,w = current.shape[:2]
    dx,dy = round(shift[0]*w/1000),round(shift[1]*h/1000)
    mask = _np.zeros((h,w),bool)
    ys,xs = slice(max(0,dy),min(h,h+dy)),slice(max(0,dx),min(w,w+dx))
    if abs(dx)>=w or abs(dy)>=h: return mask
    a = current[ys,xs]
    b = previous[max(0,-dy):min(h,h-dy),max(0,-dx):min(w,w-dx)]
    if _cv is not None:
        mask[ys,xs] = _cv.inRange(_cv.absdiff(a,b),(0,0,0),(int(tolerance),)*3)==0
    else:
        mask[ys,xs] = _np.abs(a-b).max(-1)>tolerance
    return mask


class CtlState:
    """What a controller call gets as `s`."""

    def __init__(self, cur, prev, mem, t, n, last, tracker=None):
        self._cur, self._prev, self._cache = cur, prev, {}

        self.mem, self.t, self.n, self.last = mem, t, n, last
        self.W = self.H = 1000
        self.seen = {}                                # query -> blobs it found in this call (trace)

        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        self._static = self._tracker.static_mask() if self._tracker is not None else None
        sh = self._tracker.shift if self._tracker is not None else (0.0, 0.0, 0.0)
        self.shift = (int(round(sh[0])), int(round(sh[1]))) if sh[2] >= CTL_SHIFT_MIN else (0, 0)   # camera moved

    def _region(self, box):
        h,w = self._cur.shape[:2]
        x,y,u,v = box or (0,0,999,999)
        return (_np.s_[int(_clamp(y,0,999)*h/1000):int(_clamp(v,0,999)*h/1000)+1,
                       int(_clamp(x,0,999)*w/1000):int(_clamp(u,0,999)*w/1000)+1])

    def find(self, rgb, tol=CTL_TOL, min_n=1, box=None):
        color = tuple(map(int,rgb))
        key = ('find',color,int(tol),int(min_n),tuple(box or ()))
        if key not in self._cache:
            area = self._region(box)
            mask = _np.zeros(self._cur.shape[:2],bool)
            p = self._cur[area]
            if p.size:
                mask[area] = (_cv.inRange(p,tuple(c-tol for c in color),tuple(c+tol for c in color)) if _cv is not None
                              else _np.abs(p-color).max(-1)<=tol)
            self._cache[key] = ctl_blobs(mask,min_n=min_n,img=self._cur,static=self._static)
        if len(self.seen)<12:
            self.seen[key] = self._cache[key]
        return list(self._cache[key])

    def fg(self, box=None, tol=28, min_n=2):
        area = self._region(box)
        view = self._cur[area]
        if not view.size: return []
        q = view[::2,::2]>>4
        mode = int(_np.bincount(((q[...,0]<<8)+(q[...,1]<<4)+q[...,2]).ravel()).argmax())
        bg = _np.array([mode>>8,(mode>>4)&15,mode&15])*16+8
        mask = _np.zeros(self._cur.shape[:2],bool)
        mask[area] = (_cv.inRange(view,tuple(map(int,bg-tol)),tuple(map(int,bg+tol)))==0 if _cv is not None
                      else _np.abs(view-bg).max(-1)>tol)
        if self._static is not None: mask &= ~self._static
        blobs = ctl_blobs(mask,min_n=min_n,img=self._cur)
        if len(self.seen)<12: self.seen[("fg",tol,min_n,tuple(box or ()))] = blobs
        return blobs

    def _scan(self, img, y, rgb, tol, x0, x1):
        h,w = img.shape[:2]
        mask = _np.abs(img[int(_clamp(y,0,999)*h/1000)]-rgb).max(-1)<=tol
        ends = _np.flatnonzero(_np.diff(_np.r_[False,mask,False]))
        return [(max(x0,int(a*1000/w)),min(x1,int(b*1000/w)-1))
                for a,b in zip(ends[::2],ends[1::2]) if a*1000/w<=x1 and b*1000/w>x0]

    def scan(self, y, rgb, tol=30, x0=0, x1=999):
        return self._scan(self._cur,y,rgb,tol,x0,x1)

    def vscan(self, x, rgb, tol=30, y0=0, y1=999):
        return self._scan(self._cur.transpose(1,0,2),x,rgb,tol,y0,y1)

    def moving(self, tol=CTL_TOL, min_n=1):
        key = ('m', int(tol), int(min_n))
        if key not in self._cache:
            if self._prev is None or self._prev.shape != self._cur.shape:
                self._cache[key] = []
            else:
                self._cache[key] = ctl_blobs(ctl_motion_mask(self._cur, self._prev, tol, self.shift), min_n=min_n,
                                             img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[('moving', key[1])] = self._cache[key]
        return list(self._cache[key])

    def me(self):
        return None  # legacy optional query, no guessed identity


    @staticmethod
    def _xy(a):
        return (a.x, a.y) if isinstance(a, Blob) else (float(a[0]), float(a[1]))

    def dist(self, a, b):
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return _math.hypot(ax - bx, ay - by)

    def nearest(self, blobs, x, y=None):
        p = self._xy(x) if y is None else (float(x), float(y))
        blobs = [b for b in (blobs or []) if isinstance(b, Blob)]
        pick = min(blobs, key=lambda b: (b.x - p[0]) ** 2 + (b.y - p[1]) ** 2) if blobs else None

        return pick

    def lead(self, blob, seconds=0.2):
        return lead(self, blob, seconds)

    def pixel(self, x, y):

        h,w = self._cur.shape[:2]
        return tuple(map(int,self._cur[int(_clamp(y,0,999)*h/1000),int(_clamp(x,0,999)*w/1000)]))

    rgb = pixel

class _Budget(BaseException):
    pass


def _limited(fn, args, max_lines=CTL_MAX_LINES):
    """Interrupt Python loops during execution, including those inside a dry run."""
    left = max_lines
    # Leave time to unwind and report the error before the outer wall-time check.
    deadline = _time.perf_counter() + CTL_SLOW_S - 0.005

    def tracer(frame, event, arg):
        nonlocal left
        if frame.f_code.co_filename != _CTL_FILE:
            return None                               # helpers (s.find ...) run untraced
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
    """Recover one trailing Python controller block from a structured coach reply."""
    # A complete live install can land in final text instead of a native tool call.
    if reply.rstrip().endswith('install(control)') and not re.search(r'(?im)^\s*(?:CODE\s*:|MODE\s*:\s*turns\b)', reply):
        live = re.search(r'(?ims)^MODE:\s*live\s*\n(def control\(s\):.+?)^install\(control\)\s*\Z', reply)
        if live:
            src = live[1].strip()
            try:
                body = _ast.parse(src).body
            except SyntaxError:
                return src  # let ctl_compile report the line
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
    """The controller code in a coach reply (the part after 'CODE:'), without fences or trailing prose."""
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
    for cut in range(min(12, len(body))):             # drop prose written after the code until it parses
        src = '\n'.join(body[:len(body) - cut]).rstrip()
        try:
            _ast.parse(src)
            return src
        except SyntaxError:
            continue
    return '\n'.join(body)


def _ctl_lines(src):
    # Compile as before but preserve the mapping to the coach's original source.
    return [(i, l) for i, l in enumerate(src.splitlines(), 1)
            if not _IMPORT_OK.match(l) and not l.lstrip().startswith('#')]


_CTL_RETURN = ('control(s) must return an action string, e.g. "hold s+d 200", "" to keep or "DONE" to hand back. '
               's has no press/release/click/key methods. Read perception, write s.mem, return commands.')


def ctl_compile(src):
    """(control function, '') or (None, reason). Static checks, then exec with a small set of builtins."""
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
    # A bound direction variable is ordinary data. The builtin is not exposed.
    binds_dir = any(isinstance(n, _ast.Name) and n.id == 'dir' and isinstance(n.ctx, _ast.Store)
                    for n in _ast.walk(tree))
    unused_time = set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id == 'dir':
            return None, 'dir is not allowed. ' + _CTL_RETURN
        if isinstance(node, _ast.ExceptHandler) and node.type is None:
            # A bare except must not consume the interrupt and disable tracing.
            node.type = _ast.copy_location(_ast.Name(id='Exception', ctx=_ast.Load()), node)
        if isinstance(node, _ast.Import) and len(node.names)==1 and node.names[0].name=='time':
            binding = node.names[0].asname or 'time'
            if any(isinstance(v,_ast.Name) and v.id==binding and isinstance(v.ctx,_ast.Load) for v in _ast.walk(tree)):
                return None, 'Use s.t (seconds since install) instead of importing time.'
            unused_time.add(node)
            continue
        if isinstance(node, _BAD_NODES):
            return None, f'{type(node).__name__} is not allowed'
        if isinstance(node, _ast.Attribute) and node.attr.startswith('_'):
            return None, f'attribute {node.attr} is not allowed'
        if isinstance(node, _ast.Name) and (node.id in _BAD_NAMES or node.id.startswith('__')):
            if node.id == 'dir' and binds_dir:
                continue
            return None, f'{node.id} is not allowed' + ('. ' + _CTL_RETURN if node.id in ('dir','getattr') else '')
    if unused_time:
        class StripTime(_ast.NodeTransformer):
            def visit_Import(self, node):
                return _ast.copy_location(_ast.Pass(),node) if node in unused_time else node
        StripTime().visit(tree)
    g = dict(_MATH_NAMES)
    g.update({'__builtins__': _SAFE_BUILTINS, 'math': _math, 'random': _random, 'Point': _make_point, 'Blob': Blob})
    try:
        _limited(exec, (compile(tree, _CTL_FILE, 'exec'), g), 5000)
    except BaseException as e:
        return None, f'{type(e).__name__}: {str(e)[:80]}'
    fn = g.get('control')
    if not callable(fn):
        return None, 'no def control(s)'
    return fn, ''



def lead(state, blob, seconds=0.2):
    """Only extrapolate an unambiguous same-colour match."""
    point = state._xy(blob)
    tr = state._tracker
    if not tr or not isinstance(blob, Blob) or state._prev is None or not 0 < tr.dt <= .85:
        return point
    x,y = point
    area = state._region((x-130,y-130,x+130,y+130))
    mask = _np.zeros(state._prev.shape[:2],bool)
    mask[area] = (_cv.inRange(state._prev[area],tuple(v-CTL_TOL for v in blob.rgb),tuple(v+CTL_TOL for v in blob.rgb))
                  if _cv is not None else _np.abs(state._prev[area]-blob.rgb).max(-1)<=CTL_TOL)
    prev = [b for b in ctl_blobs(mask) if state.dist(blob,b) <= 120]
    if len(prev)!=1:
        return point
    return tuple(int(_clamp(q+_clamp((q-p)*seconds/tr.dt,-100,100),0,999))
                 for q,p in zip(point,state._xy(prev[0])))


def ctl_trial(fn, src, samples, tracker):
    """Dry-run compiled controller on recent pixel frames before live activation."""
    if not samples:
        return ''
    shadow = Controller(fn, src, samples[0][0])
    prev = None
    error = ''
    missing = 0
    for sample in samples:
        t, view = sample[:2]
        snap = sample[2] if len(sample)>2 else tracker
        text, error = shadow.call(view, snap.prev if snap and snap.view is view else prev, t, snap)
        missing += shadow.returned_none
        if text and not text.upper().startswith('DONE') and not parse_program(text):
            error = 'unreadable command ' + text[:60]
        if error:
            return error
        elif text:
            shadow.last = text
        prev = view
    return 'All trials returned None. ' + _CTL_RETURN if missing == len(samples) else error

class _TrialView:
    """A tracker observation, never the mutable live tracker."""
    def __init__(self, tr, t):
        self.t, self.view, self.prev = t, tr.view, tr.prev
        self.shift, self.mask, self.dt = tr.shift, tr.static_mask(), tr.dt


    def static_mask(self):
        return self.mask


class Run:
    """One uninterrupted owner. Only explicit screen readings at request time count."""
    def __init__(self, name, t, src=''):
        self.name, self.src, self.start = name, src, t
        self.last = self.peak = self.baseline = None
        self.gain = self.active = 0.
        self.period = 20

    def read(self, value):
        match = None if '?' in value else re.search(r'([-+]?\d[\d,]*(?:\.\d+)?)',value)
        if not match:
            self.period = 20
            return
        n = float(match[1].replace(',',''))
        improved = self.peak is not None and n>self.peak
        self.period = min(50,self.period+15) if improved else 20
        if self.last is not None: self.gain += max(0,n-self.last)
        self.last = n
        self.peak = n if self.peak is None else max(n,self.peak)
        return True

    def summary(self, t):
        score = '?' if self.last is None or self.peak is None else f'{self.last:g} peak={self.peak:g} rises={self.gain:+g}'
        return f'{self.name} {t-self.start:.1f}s moving={self.active:.1f}s SCORE? {score}'


class Controller:
    """A compiled controller and its run state."""

    def __init__(self, fn, src, el):
        self.fn, self.src = fn, src
        self.t0 = el
        self.cut = ''
        self.feedback_from = (el, 0)
        self.run = Run('controller', el, src)
        self.quiet = 0
        self.mem, self.n, self.errors, self.still = {}, 0, 0, 0
        self.last, self.last_t, self.err, self.on, self.stopped = '', -1e9, '', True, ''
        self.trace = _collections.deque(maxlen=CTL_TRACE)   # (command or '(error)', {query: blobs found})
        self.last_seen = {}
        self.owner = (id(self), el)
        self.frozen_frame = None

    def call(self, cur, prev, el, tracker=None):
        """(command line, '') or (None, failure). An empty command line means: keep the current input."""
        s = CtlState(cur, prev, self.mem, el - self.t0, self.n, self.last, tracker)
        t0 = _time.perf_counter()
        why = ''
        try:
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
        if not why and out is not None and not isinstance(out, str):
            why = f'returned {type(out).__name__}, not a command line'
        self.last_seen = s.seen
        if why:
            self.errors += 1
            self.err = why
            self.trace.append(('(error)', {q: len(b) for q, b in s.seen.items()}))
            return None, why
        out = (out or '').strip()
        line = out.splitlines()[0].strip() if out else ''
        if not line or line.upper().startswith('DONE') or parse_program(line):
            self.errors = 0
        self.trace.append((line, {q: len(b) for q, b in s.seen.items()}))
        return line, ''

    def blind(self, count=30):
        recent = list(self.trace)[-count:]
        return (len(recent)==count and bool(recent[0][0]) and
                all(cmd==recent[0][0] and seen and not any(seen.values()) for cmd,seen in recent))

    def _signal(self):
        # Snapshot only model-authored measurements, including in-place edits.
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
        """For the coach: running / paused, what each query found in the recent calls, what was sent."""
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
        if self.on and self.blind():
            out.append('30 identical commands with zero recorded blob hits. Check actual progress; repair targeting if stuck.')
        if self.trace:
            hits, total = _collections.Counter(), _collections.Counter()
            for _, seen in self.trace:
                for q, k in seen.items():
                    total[q] += 1
                    hits[q] += k > 0
            for q in list(total)[:8]:
                name = (f's.find({q[1]}, tol={q[2]})' if q[0] == 'find' else f's.fg(tol={q[1]})' if q[0]=='fg' else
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
        return '\n'.join(out)


PROBE_OPEN_S = 3.2      # start-step candidates play freely this long into a game
MENU_SCREEN_RE = re.compile(r'title|main menu|start menu|pause menu|game menu|menu screen|on the menu|'
                            r'start screen|splash|press (any key|a key|space|enter|start)|'
                            r'click (to |on )?(start|play|begin|continue)|tap to (start|play)|'
                            r'play button|start button|game ?over|you (died|lose|lost)|try again|retry|'
                            r'continue\?|paused|level (complete|cleared|select)|stage clear|victory|'
                            r'you win|dialog|pop-?up|modal|enter (your )?name|loading', re.I)


def coach_reads_menu(notes):
    """The coach's latest SCREEN line names a screen that waits for a start / continue input."""
    screen = next((l for l in (notes or '').splitlines() if l.upper().startswith('SCREEN')), '')
    return bool(MENU_SCREEN_RE.search(screen))


PY_ANALYSIS = 'Python analysis only (no s): rgb(x,y) samples NOW; diff_regions() compares prior to NOW.'
TURN_MEMORY = ('mem is a game-long literal dict (32 KiB). Refresh stale keys after level changes. '
               'Reuse plain def helpers with source(name); pass changing data explicitly.')
CTL_SCOPE = ('control(s) runs separately: use s.pixel(x,y), s.mem (fresh per install), s.t (seconds). '
             'No tool variables, helpers or imports. math and random are built in.')
CTL_COACH = '''LIVE. The Actor keeps playing. Give PLAN with CODE: actor to guide it. Install control only for a repeatable advantage over observed play.
Use short timed sequences for repeatable timing. For steady rhythms, use s.t and s.mem; recheck after a short cycle. For changing targets use fresh observations. To take over, call python with def control(s) then install(control) on its own line for immediate validation. Fenced CODE: remains available. It runs every 0.2s. Return one command line with the entire desired input, e.g. hold w+Mouse 610 340. Semicolons separate steps. A later command can replace unfinished steps. wait 100 releases. Empty string sends no new input; holds expire. DONE hands back. CODE: keep preserves or resumes the controller; actor or none hands back; rollback reinstalls the best measured controller.
s.find((r,g,b),tol=30) gives largest blobs first. x,y center and w,h use 0..999, n pixels, fill 0..1, rgb mean, static unchanged for 5s. find accepts box=(x0,y0,x1,y1). s.fg(box=None) finds foreground. s.scan(y,rgb) and s.vscan(x,rgb) give matching intervals. s.moving() compensates scrolling. s.nearest(blobs,x,y) may return None. s.dist(a,b) accepts points or blobs. s.lead(blob,0.2) predicts xy.
Use COLOURS and measured hits. If color is uncertain use python rgb on NOW before revising. Skip tools when unnecessary. Account for camera movement. Check which command actually preceded the result. A rejected draft never ran. Repair the specific error or failed assumption.'''

# ---- timing / budget knobs ---------------------------------------------------------------------------
# reply timing and token limits live with the backend (MANAGER.timing)
def T(key):
    return MANAGER.timing[key]


TRAIL_HOLD_MS = 1600     # a final open-ended hold lasts this long (covers the next think time, then releases)
MAX_PROGRAM_MS = 5000
IMG_SIDE = 1024          # screenshot long side handed to the processor
FROZEN_EPS = 0.004       # mean |diff| (0..1) under which the screen counts as unchanged
BIG_CHANGE = 0.22        # scene change (level / game over / menu) -> re-plan
UNSTICK_AFTER = 6        # frozen replies before scripted probes are interleaved
GRID_OVERLAY = True      # faint 0-999 axis grid drawn on the screenshot (axis-grid grounding scaffold)

_COMMAND_AXES = 'Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom'
_COMMAND_ROWS = '''; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot (N up to 40, about 16 per second)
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

Coordinates use the current screenshot, 0..999 left to right and top to bottom.
Use the native python tool with code only OR give a final answer starting with SCREEN:. Compute instead of guessing. Print compact evidence. Keep computations short.
SCREEN: current situation
SCORE: visible score or ?
LEARNED: verified rules, what actually happened and what to correct
PLAN: next tactic and predicted observable effect for a trial
"""
OPENING = """Reply with one word. MENU if a start, tutorial or selection screen blocks play.
Otherwise classify normal gameplay from the rules, not just this instant:
LIVE if the world advances between inputs or reaction time matters, even after a quiet setup phase or on a grid.
TURNS if each move waits for the player. Ignore decorative motion, slide animations and clocks that only measure elapsed time."""

TURN_GUIDE = """TURNS. You own every move. Give ACT: one deliberate command (tap KEY, click X Y, drag X Y X2 Y2, wait MS) or use python. Verify one outcome before chaining moves. If there is no readable grid, use screen coordinates or keys."""
TURN_TOOLS = '''Settled board. Choose how to act from what changes between moves. Use python to compute, test or execute. For a single known move, ACT: cell c r clicks a zero-based cell. click X Y uses screen coordinates. Separate cells with semicolons.
grid=(cols,rows), cell(c,r) gives center xy. board[row][col] is a visual ID, not a value. Check NOW and objects[id] (cells, rgb, shape, relative rotation). IDs can be ambiguous. Actions: (c,r), (c,r,c2,r2) drag, or key name. history[i]=(command,before,after), moves[i]=action or None, changes(i) gives (col,row,old,new).
{guide}
play(path,step) checks each prediction before continuing. For private states use play(path,step,start=state,render=to_board) where to_board returns visual IDs. play(actions) alone sends up to 8 moves while the board changes. It cannot tell whether your intended effect occurred.
When the next choice depends on the result, define choose(b) and submit repeat(choose). Each call gets the latest 2D visual ID board. You can reuse your perception code with fresh rgb(x,y), cell, objects and changes(). Return one action, ranked key names, or None to stop. Use private persistent mem for predictions and observations. Compare the intended effect with what changed, including counters. Replan as you go. Repeat keeps playing during reviews.
Plain defs and small literal constants can be reused. Planning has up to 16 CPU seconds per call, less near deadline. Later repeat moves have 1 CPU second each.'''

TURN_SEARCH = '''For a deterministic puzzle, infer ONE short step(b,a) from the observed changes and visible pieces. It gets a fresh board. Return the resulting board or None if unknown. Define actions(b) for legal choices and goal(b) from the objective. Prefer built-in BFS on board directly. Submit a verified solution in the SAME call, not just print it:
bad = check_history(step)
if bad: print(bad[0], changes(bad[0][0]))
else:
    p = search(board, actions, step, goal)
    if p and p[0]: play(*p)
search returns (moves, predicted boards) up to 64 steps. Reuse working functions across levels. If stuck, check the first mismatch or an untested interaction. With limited moves, try alternatives in Python before spending a move. If a plan no longer fits, compare alternatives with a fresh attempt where available.
For uncertain rules, play([a]) can test a prediction. Learn from the actual result. For budgeted choices consider DP. For varying outcomes consider expected value over possible replies (expectimax). Test stronger ideas as evidence accumulates.'''


def _mode_guide(track):
    if track == 'live':
        return '\n'.join(('Analysis s has the same perception, game time and separate mem. rgb and diff_regions available.', CTL_COACH, CTL_SCOPE, _COMMAND_AXES + _COMMAND_ROWS))
    planning = (TURN_TOOLS.format(guide=TURN_SEARCH) if track == 'board' else
                'Python planning: 16 CPU seconds. Without a grid repeat passes img to choose.')
    planning += (" Read-only RGB img[y,x] uses native pixels. inspect(x0,y0,x1,y1) returns up to two crops."
                 " Screen actions for play or repeat: 'click X Y', 'drag X Y X2 Y2', 'tap KEY' (0..999).")
    return '\n'.join((PY_ANALYSIS, TURN_MEMORY, 'Imports: collections (deque, Counter, defaultdict), heapq, itertools, math, copy, bisect, functools, statistics, random, fractions, decimal, cmath, numbers, re, string, time (monotonic/perf_counter only).', TURN_GUIDE, planning))


# ---- key normalisation -------------------------------------------------------------------------------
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


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---- command language: parse -> ops -----------------------------------------------------------------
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


def parse_program(text):
    ops = []
    line = _LITERAL_TAP.sub(
        lambda m: m[1] + m[2] + f'ascii{ord(next(c for c in m.groups()[2:] if c is not None)):02x}',
        _pick_line(text),
    )
    for part in re.split(r'[;|]', line):
        keyboard = re.match(r'^\s*(?:tap|press|key|hold|keys)\b', part, re.I)
        # In keyboard commands, a bare "=" (including in a chord) is a key.
        separators = r'[,()]|(?<=\w)=|=(?=\w)' if keyboard else r'[,()=]'
        toks = re.sub(separators, ' ', part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
        if (verb in ('hold','keys') and len(args)>=3 and _NUM.fullmatch(args[1])
                and any(k.lower() in _LMB | _RMB for k in args[0].split('+'))):
            y, plus, extra = args[2].partition('+')
            if plus and _NUM.fullmatch(y) and all(norm_key(k) for k in extra.split('+')):
                args[0] += '+'+extra
                args[2] = y
        if keyboard:
            # A chord is one token. Only immediately following numbers are parameters.
            if not args:
                continue
            if (args[0].lower() == 'a' and len(args) > 1 and not _NUM.match(args[1])
                    and args[1].lower() != 'to'):
                continue  # "press a button" does not name the A key
            for i in range(1, len(args)):
                if not _NUM.match(args[i]):
                    args = args[:i]
                    break
        if verb in ('hold', 'keys') and args[0] in '0123456789' and len(args[0]) == 1:
            args[0] = f'ascii{ord(args[0]):02x}'
        nums = [float(a) for a in args if _NUM.match(a)]
        words = [a for a in args if not _NUM.match(a)]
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
                ops.append({'op': 'drag', 'xy': xy(0), 'xy2': xy(2)})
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
                        continue
                    counts = nums
                if len(keys) == 1:
                    n = _clamp(int(counts[0]), 1, 20) if counts else 1
                    ops.append({'op': 'tap', 'key': keys[0], 'n': n})
                elif keys:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': [], 'xy': None, 'ms': 120})
            elif verb in ('hold', 'keys') or (verb not in _VERBS and norm_key(toks[0]) and len(toks[0]) > 1):
                if verb not in ('hold', 'keys'):
                    if words:
                        continue  # bare key shorthand accepts numbers only
                    words = [toks[0]]
                keys, buttons = [], []
                for w in words:
                    if w.startswith('+') and w[1:].lower() in _LMB | _RMB and len(nums) >= 2:
                        w = w[1:]  # Empty movement prefix, mouse button only.
                    for k in w.split('+'):
                        lk = k.lower().strip()
                        if lk in _LMB:
                            buttons.append('left')
                        elif lk in _RMB:
                            buttons.append('right')
                        else:
                            nk = norm_key(k)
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
                ops.append({'op': 'wait', 'ms': _clamp(int(nums[0]) if nums else 300, 0, 3000)})
            elif verb == 'clear':
                ops.append({'op': 'clear'})
            elif verb == 'type':
                txt = part.split(None, 1)[1].strip().strip('"\'') if len(part.split(None, 1)) > 1 else ''
                if txt:
                    ops.append({'op': 'type', 'text': txt[:30]})
            elif verb in ('skip', 'noop'):
                ops.append({'op': 'wait', 'ms': 300})
        except (ValueError, IndexError):
            continue
        if len(ops) >= 12:
            break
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
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")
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


# ---- tool schemas (read at runtime, so compiled actions respect the harness' bounds) -----------------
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


# ---- compile ops -> Action -----------------------------------------------------------------------------
def _target_vacated(before, now, xy):
    def patch(im, x, y):
        a, b = round(x*im.width/999), round(y*im.height/999)
        return np.asarray(im.crop((a-16,b-16,a+16,b+16)).convert("L"), np.int16)
    # Only question a formerly distinct target that faded into a flat patch.
    # A new object arriving at a planned destination is a reason to continue.
    a, b = (patch(im, *xy) for im in (before, now))
    return a.std() > 12 and b.std() <= 12 and np.abs(a-b).mean() > 16


def _turn_batch(ops, table, seq):
    """Bound by BOTH step slots and duration, never split an input gesture."""
    if not seq or not table.has('sequence') or ops[0]['op'] == 'scroll':
        return ops[:1], ops[1:] or None
    nsteps = 1  # reserve final release
    ms = 0
    batch = []
    for i, op in enumerate(ops):
        if op['op'] == 'scroll':
            break
        if op['op'] == 'hold' and op['ms'] is None and i+1 < len(ops):
            op = dict(op, ms=300)
        # Use the existing compiler on one op, independent of the SDK cap.
        probe = Compiler(1000, 1000, _TURN_COST, None)
        steps = probe.sequence([op]).params['steps'][:-1]
        cost = sum(s['duration_ms'] for s in steps)
        if nsteps+len(steps)>table.max_steps or ms+cost>MAX_PROGRAM_MS:
            break
        batch.append(op)
        nsteps += len(steps)
        ms += cost
    return batch, ops[len(batch):] or None

_TURN_COST = ToolTable([])


class Compiler:
    def __init__(self, W, H, table, pointer, box=None):
        self.W, self.H, self.t = W, H, table
        self.box = box or (0, 0, W, H)      # the 0-999 grid covers this box (the game area the model sees)
        px, py = pointer if pointer else (W // 2, H // 2)
        self.px, self.py = int(_clamp(px, 0, max(0, W - 1))), int(_clamp(py, 0, max(0, H - 1)))
        self.sent = 0  # Number of operations represented in the SDK request.
        self.committed_ms = 0               # timed part of the last compiled program (not its open-ended hold)

    def pix(self, xy):
        x0, y0, x1, y1 = self.box
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        rx = int(round(x0 + xy[0] * (bw - 1) / 999))
        ry = int(round(y0 + xy[1] * (bh - 1) / 999))
        return (int(_clamp(rx, 0, max(0, self.W - 1))), int(_clamp(ry, 0, max(0, self.H - 1))))

    def single(self, o):
        """One op as a plain tool, when that is enough (fewer moving parts, never refused for length)."""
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
        cap = max(4, self.t.max_steps) - 1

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
            if total >= MAX_PROGRAM_MS or len(steps) >= cap:
                break
            self.sent = i + 1
            last = i == len(ops) - 1
            k = o['op']
            if k == 'click':
                xy = self.pix(o['xy'])
                # At 20 Hz, separate release from the next pointer move without extending the click.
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
                add([], [], 30, (x1, y1)); add([], ['left'], 60, (x1, y1))
                for j in range(1, 7):
                    add([], ['left'], 30, (x1 + (x2 - x1) * j // 6, y1 + (y2 - y1) * j // 6))
                add([], ['left'], 60, (x2, y2)); add([], [], 30)
            elif k == 'tap':
                for _ in range(o['n']):
                    add([o['key']], [], 70); add([], [], 40)
            elif k == 'hold':
                ms = o['ms'] if o['ms'] is not None else (TRAIL_HOLD_MS if last else 300)
                if last and o['ms'] is None:
                    open_ms = ms                  # runs until the next reply: not part of the committed time
                add(o['keys'], o['buttons'], ms, self.pix(o['xy']) if o['xy'] else None)
            elif k == 'wait':
                add([], [], o['ms'])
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
        steps.append({'keys': [], 'buttons': [], 'x': self.px, 'y': self.py, 'duration_ms': 0})  # release all
        self.committed_ms = max(0, total - open_ms)
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        return Action('sequence', {'steps': steps})

    def fallback(self, o):
        """Without `sequence`: the first op as the closest single tool."""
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
        # A wheel event is a standalone SDK request. Never reorder it ahead of earlier input.
        end = next((i for i,o in enumerate(ops) if o['op'] == 'scroll'), len(ops))
        if not end or not use_sequence or not self.t.has('sequence'):
            action = self.fallback(ops[0])
            self.sent = int(action.tool != 'skip')
            return action
        if end == 1 and ops[0]['op'] != 'drag':  # Keep the existing timed sequence when available.
            a = self.single(ops[0])
            if a is not None:
                self.sent = 1
                return a
        if end < len(ops) and ops[end-1]['op'] == 'hold' and ops[end-1]['ms'] is None:
            ops = ops[:end-1] + [dict(ops[end-1], ms=300)]
        return self.sequence(ops[:end])


# ---- perception scaffolds ------------------------------------------------------------------------------
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


_GRID_CACHE = {}


def _line_board(im):
    """Fit a shared square pitch; require repeated support on both axes."""
    a=im
    if min(a.shape[:2])<120:return
    axes=[]
    for b in (a,a.transpose(1,0,2)):
        gray=b[::max(1,len(b)//96),:,1].astype(np.int16)
        sig=np.r_[0.,(np.abs(np.diff(gray,axis=1))>10).mean(0)]
        v=np.maximum(0,sig-np.convolve(sig,np.ones(9)/9,'same'))
        power=v@v
        if power<.05:return
        ac=np.correlate(v,v,'full')[len(v)-1:]/power
        axes.append((sig,v,ac))
    n=min(240,min(a.shape[:2])//4)
    ac=axes[0][2][:n]*axes[1][2][:n]
    k=20+int(np.argmax(ac[20:]))
    if ac[k]<.045:return
    def fit(sig,v,p):
        offsets=np.arange(round(p))[:,None]
        seq=np.arange(int(len(v)/p)+1)
        loc=np.rint(offsets+p*seq).astype(int)
        vals=np.where(loc<len(v),v[loc.clip(max=len(v)-1)],0)
        cost=vals.sum(1)
        j=cost.argmax()
        return cost[j],j,vals[j]
    candidates=[k/i+d/20 for i in (1,2,3) if k/i>=19 for d in range(-10,11)]
    def merit(p):
        return p*fit(*axes[0][:2],p)[0]*fit(*axes[1][:2],p)[0]
    p=max(candidates,key=merit)
    # Sparse, borderless tiled scenes may have no continuous outer line. Require
    # independent support on both axes and an integral span between outer edges.
    sparse = []
    for sig,_,_ in axes:
        edges=np.flatnonzero(sig>.20)
        if len(edges)<2:
            break
        lo,hi = edges[0],edges[-1]
        count = round((hi-lo)/p)
        if count<6 or abs(hi-lo-count*p)>p*.08:
            break
        lines = np.linspace(lo,hi,count+1)
        if np.mean([max(sig[max(0,round(x)-1):round(x)+2])>.15 for x in lines])<.65:
            break
        sparse.append(tuple(lines))
    def centered(pairs, pitch):
        return all(abs(e[0]+e[-1]-len(sig))<pitch*.5 for e,(sig,_,_) in zip(pairs,axes))
    if len(sparse)==2 and any(sig.max()<.6 for sig,_,_ in axes) and centered(sparse,p):
        return tuple(sparse)
    # In textured tiles a repeated detail can outscore the true pitch.
    # Require two strong borders per axis and support at one and two periods.
    edges = [np.flatnonzero(sig>.6) for sig,_,_ in axes]
    if all(len(e)>=2 for e in edges):
        spans = np.array([e[-1]-e[0] for e in edges])
        for j in np.argsort(ac[40:])[::-1][:3]+40:
            counts = np.rint(spans/(j/2)).astype(int)
            if min(counts)<6 or max(counts)>48 or ac[j]<.15:
                continue
            pitch = spans/counts
            if (np.ptp(pitch)<.2 and abs(pitch.mean()*2-j)<.5 and ac[round(pitch.mean())]>.1
                    and centered(edges,pitch.mean())):
                return tuple(tuple(np.linspace(e[0],e[-1],n+1)) for e,n in zip(edges,counts))
    result=[]
    for sig,v,_ in axes:
        score,j,z=fit(sig,v,p)
        good=np.flatnonzero(z>max(.035,.25*np.quantile(z,.9)))
        if len(good)<5 or len(good)<.6*(good[-1]-good[0]+1):return
        lo,hi=good[0],good[-1]
        lines=j+p*np.arange(lo,hi+1)
        inner=np.array([np.mean(sig[round(x)+3:round(y)-2]) for x,y in zip(lines,lines[1:])])
        lim=max(.03,3*np.median(inner))
        lines=lines[int(inner[0]>lim):len(lines)-int(inner[-1]>lim)]
        if len(lines)<5:return
        # Snap to the outside borders, including the dark part of a textured edge cell.
        if np.median(inner) > .05:
            edges=np.flatnonzero(sig > .6)
            if len(edges)<2:return
            bounds=edges[0],edges[-1]
            if max(abs(x-y) for x,y in zip(bounds, (lines[0],lines[-1])))>p*1.25:return
            n=round((bounds[1]-bounds[0])/p)
            if abs(bounds[1]-bounds[0]-n*p)>p*.15:return
            lines=np.linspace(*bounds,n+1)
        def strength(x):
            return max(sig[max(0,round(x)-3):round(x)+4])
        if min(strength(lines[0]), strength(lines[-1])) < .25:return
        # A panel separator as strong as the outer frame makes the origin ambiguous.
        if any(strength(lines[i]) >= .95 * strength(lines[j]) for i,j in ((1,0),(-2,-1))):
            return
        result.append(tuple(lines))
    return tuple(result)


def _find_flat_board(arr: np.ndarray) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
    h, w, _ = arr.shape
    s = 4
    small = arr[::s, ::s, :]
    sh, sw, _ = small.shape
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    q = (small // 16).astype(np.int32)
    keys = q[:, :, 0] * 256 + q[:, :, 1] * 16 + q[:, :, 2]
    vals, cnts = np.unique(keys, return_counts=True)
    for idx in np.argsort(-cnts)[:8]:
        if cnts[idx] < sh * sw * 0.12 or cnts[idx] > sh * sw * 0.85:
            continue
        k = int(vals[idx])
        c_est = np.array([(k // 256) * 16 + 8, ((k // 16) % 16) * 16 + 8, (k % 16) * 16 + 8], dtype=np.float32)
        if np.abs(c_est - bg).max() < 16:
            continue
        mask = np.abs(small.astype(np.float32) - c_est).max(axis=2) <= 18
        ys, xs = np.where(mask)
        if len(xs) < 100:
            continue
        x0, x1 = int(np.percentile(xs, 1)), int(np.percentile(xs, 99))
        y0, y1 = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
        if (x1 - x0 + 1) < sw * 0.25 or (y1 - y0 + 1) < sh * 0.25:
            continue
        sub_m = mask[y0:y1 + 1, x0:x1 + 1]
        ry = np.where(sub_m.mean(axis=1) >= 0.40)[0]
        rx = np.where(sub_m.mean(axis=0) >= 0.40)[0]
        if len(rx) < 20 or len(ry) < 20:
            continue
        bx0, bx1 = (x0 + int(rx[0])) * s, min(w, (x0 + int(rx[-1]) + 1) * s)
        by0, by1 = (y0 + int(ry[0])) * s, min(h, (y0 + int(ry[-1]) + 1) * s)
        sub_full = arr[by0:by1:2, bx0:bx1:2]
        m_full = np.abs(sub_full.astype(np.float32) - c_est).max(axis=2) <= 20
        if m_full.mean() < 0.45:
            continue
        bcol = np.median(sub_full[m_full], axis=0).astype(np.float32)
        # Re-tighten strictly (tol=8) to exclude 3D bottom drop-shadow strips
        strict = np.abs(sub_full.astype(np.float32) - bcol).max(axis=2) <= 8
        ry2 = np.where(strict.mean(axis=1) >= 0.45)[0]
        rx2 = np.where(strict.mean(axis=0) >= 0.45)[0]
        if len(rx2) < 40 or len(ry2) < 40:
            continue
        return (bx0 + 2*int(rx2[0]), by0 + 2*int(ry2[0]), bx0 + 2*int(rx2[-1]) + 2, by0 + 2*int(ry2[-1]) + 2), bcol
    return None, None


def _connected_blobs(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    h, w = mask.shape
    vis = np.zeros((h, w), dtype=bool)
    blobs = []
    ys, xs = np.where(mask)
    for y, x in zip(ys, xs):
        yi, xi = int(y), int(x)
        if vis[yi, xi]:
            continue
        q = deque([(yi, xi)])
        vis[yi, xi] = True
        x0 = x1 = xi
        y0 = y1 = yi
        area = 0
        while q:
            cy, cx = q.popleft()
            area += 1
            if cx < x0: x0 = cx
            if cx > x1: x1 = cx
            if cy < y0: y0 = cy
            if cy > y1: y1 = cy
            if cy > 0 and mask[cy - 1, cx] and not vis[cy - 1, cx]:
                vis[cy - 1, cx] = True; q.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not vis[cy + 1, cx]:
                vis[cy + 1, cx] = True; q.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not vis[cy, cx - 1]:
                vis[cy, cx - 1] = True; q.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not vis[cy, cx + 1]:
                vis[cy, cx + 1] = True; q.append((cy, cx + 1))
        blobs.append((x0, y0, x1 + 1, y1 + 1, area))
    return blobs


def _detect_implicit_board_grid(arr: np.ndarray):
    """Detect implicit N x M grid on flat-coloured boards.
    Handles touching/merged adjacent blocks by splitting blobs into single-tile units via median minor dimension."""
    box, bcol = _find_flat_board(arr)
    if box is None or bcol is None:
        return None
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0
    # A bounding box around the sky/background is not a bounded play surface.
    pad = max(4, min(bw, bh)//40)
    outside = [arr[by0:by1:4, x] for x in (max(0,bx0-pad), min(arr.shape[1]-1,bx1+pad))
               if x < bx0 or x >= bx1]
    outside += [arr[y, bx0:bx1:4] for y in (max(0,by0-pad), min(arr.shape[0]-1,by1+pad))
                if y < by0 or y >= by1]
    if sum((np.abs(strip-bcol).max(1) <= 22).mean() > .35 for strip in outside) >= 2:
        return None
    sub = arr[by0:by1, bx0:bx1]
    s = 4
    fg = np.abs(sub[::s, ::s].astype(np.float32) - bcol).max(axis=2) > 22
    fg[:1, :] = fg[-1:, :] = fg[:, :1] = fg[:, -1:] = False
    blobs = _connected_blobs(fg)
    raw = []
    for x0, y0, x1, y1, area in blobs:
        tw, th = (x1 - x0) * s, (y1 - y0) * s
        fill = area / max(1, (x1 - x0) * (y1 - y0))
        if tw >= 24 and th >= 24 and tw <= bw * 0.75 and th <= bh * 0.75 and fill >= 0.55:
            raw.append((x0 * s, y0 * s, x1 * s, y1 * s, tw, th, fill))
    if not raw:
        return None
    # Single-tile candidates (roughly square); if some blocks touch (2x1), minor side still reveals unit tile size
    singles = [r for r in raw if max(r[4], r[5]) / max(1, min(r[4], r[5])) <= 1.35 and r[4] <= bw * 0.45 and r[5] <= bh * 0.45 and r[6] >= 0.65]
    if singles:
        unit = float(np.median([min(r[4], r[5]) for r in singles]))
    else:
        unit = float(np.median([min(r[4], r[5]) for r in raw]))
    # Keep single tiles matching unit size (within 25%) + verify touching multi-tile blobs are integer multiples
    tiles = [r for r in singles if abs(min(r[4], r[5]) - unit) <= unit * 0.25]
    # Also decompose clean 2x1 / 1x2 / 3x1 touching strips into virtual tile centres if needed
    pts = [((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5) for r in tiles]
    for r in raw:
        if r in tiles:
            continue
        x0, y0, x1, y1, tw, th, fill = r
        nx_m = int(round(tw / (unit * 1.12)))
        ny_m = int(round(th / (unit * 1.12)))
        if 1 <= nx_m <= 4 and 1 <= ny_m <= 4 and (nx_m > 1 or ny_m > 1) and fill >= 0.60:
            if abs(tw / nx_m - unit) <= unit * 0.35 and abs(th / ny_m - unit) <= unit * 0.35:
                for ix in range(nx_m):
                    for iy in range(ny_m):
                        pts.append((x0 + (ix + 0.5) * tw / nx_m, y0 + (iy + 0.5) * th / ny_m))

    is_sq = 0.95 <= bw / max(1, bh) <= 1.05
    min_pts = 2 if is_sq else 3
    if len(pts) < min_pts or len(tiles) < 1:
        return None
    max_err = 0.10 if len(pts) == 2 else 0.14
    cxs = np.array([p[0] for p in pts], dtype=np.float64)
    cys = np.array([p[1] for p in pts], dtype=np.float64)

    best = None
    for cols in range(3, 17):
        dx = bw / cols
        if dx < unit * 0.95 or dx > unit * 1.50:
            continue
        err_x = float(np.abs((cxs / dx - 0.5) - np.round(cxs / dx - 0.5)).max())
        if err_x > max_err:
            continue
        for rows in ([cols] if is_sq else range(3, 17)):
            dy = bh / rows
            if dy < unit * 0.95 or dy > unit * 1.50 or max(dx, dy) / min(dx, dy) > 1.25:
                continue
            err_y = float(np.abs((cys / dy - 0.5) - np.round(cys / dy - 0.5)).max())
            if err_y > max_err:
                continue
            cells = {(int(round(cx / dx - 0.5)), int(round(cy / dy - 0.5))) for cx, cy in zip(cxs, cys)}
            if len(cells) != len(pts):
                continue
            score = err_x + err_y
            if best is None or score < best[0]:
                best = (score, cols, rows, dx, dy, err_x, err_y)
    if best is None:
        return None
    _, cols, rows, dx, dy, err_x, err_y = best
    return tuple(np.linspace(bx0, bx1, cols+1)), tuple(np.linspace(by0, by1, rows+1))


def _tile_lattice(a):
    """Regular, separated tiles on a borderless uniform page. Reject sparse or uneven UI."""
    small = a[::3,::3].astype(np.int16)
    rim = np.concatenate((small[0],small[-1],small[:,0],small[:,-1]))
    bg = rim[0]
    if (np.abs(rim-bg).max(1)>12).mean()>.02:
        return None
    mask = np.abs(small-bg).max(2)>32
    axes = []
    for dim in (0,1):
        edges = np.flatnonzero(np.diff(np.pad(mask.any(axis=dim).astype(int),1)))
        if not 6<=len(edges)<=32:
            return None
        left,right = edges[::2],edges[1::2]
        mid = (left+right)*1.5
        pitch = (mid[-1]-mid[0])/(len(mid)-1)
        if pitch<22 or np.max(abs(np.diff(mid)-pitch))>pitch*.07 or not np.all(
                (3*(right-left)>.72*pitch) & (3*(right-left)<pitch)):
            return None
        lines = mid[0]+(np.arange(len(mid)+1)-.5)*pitch
        if lines[0]<0 or lines[-1]>a.shape[1-dim]:
            return None
        axes.append(lines)
    xs,ys = axes
    dx,dy = xs[1]-xs[0],ys[1]-ys[0]
    if abs(dx-dy)>.12*dx:
        return None
    fill = [mask[round(y/3):round((y+dy)/3),round(x/3):round((x+dx)/3)].mean()
            for y in ys[:-1] for x in xs[:-1]]
    if np.mean(np.array(fill)>.48)>=.8 and all(v<.05 or v>.48 for v in fill):
        return xs,ys


class _SpriteGrid(tuple):
    """Grid inferred from colourful repeated sprites, without explicit lines."""

def _sprite_grid(a):
    """Find a dense array of similarly sized colourful pieces without grid lines."""
    stride=max(1,round(max(a.shape[:2])/220))
    z=a[::stride,::stride].astype(np.int16)
    hue=np.where(np.ptp(z,2)>55,1+3*z.argmax(2)+z.argmin(2),0)
    pts=[]
    for k in np.unique(hue):
        if not k: continue
        for l,t,r,b,n in _connected_blobs(hue==k):
            w,h=r-l,b-t
            if min(w,h)>=4 and max(w,h)<=min(w,h)*1.7 and n>.43*w*h:
                pts.append(((l+r-1)/2,(t+b-1)/2,max(w,h),k))
    if not 12<=len(pts)<=320: return
    xy=np.array(pts)
    x,y,size,color=xy.T
    dx,dy=np.abs(x-x[:,None]),np.abs(y-y[:,None])
    d=np.maximum(dx,dy)
    near=(np.minimum(dx,dy)<.16*d)&(size>.58*d)&(size<1.12*d)
    votes=d[near & near.T]
    if len(votes)<16: return
    pitch=np.bincount(np.rint(votes*2).astype(int)).argmax()/2
    pitch=np.mean(votes[abs(votes-pitch)<pitch*.14])
    good=(size>.56*pitch)&(size<1.15*pitch)
    for _ in range(2):
        fits=[]
        for axis in (x,y):
            phase=np.angle(np.exp(2j*np.pi*axis[good]/pitch).mean())/(2*np.pi)
            idx=np.rint(axis/pitch-phase)
            fits.append((idx,(idx+phase)*pitch))
        good &= np.maximum(abs(x-fits[0][1]),abs(y-fits[1][1]))<.2*pitch
        if good.sum()<12: return
        axes=[]
        for axis,(idx,_) in zip((x,y),fits):
            bins,count=np.unique(idx[good],return_counts=True)
            keep=bins[count>=2]
            if not 4<=len(keep)<=16 or keep[-1]-keep[0]>=16: return
            valid=good&(idx>=keep[0])&(idx<=keep[-1])
            centers=[np.median(axis[valid&(idx==k)]) for k in keep]
            p,offset=np.polyfit(keep-keep[0],centers,1)
            axes.append((offset+p*(np.arange(keep[-1]-keep[0]+2)-.5))*stride)
            good=valid
        pitch=np.mean([v[1]-v[0] for v in axes])/stride
    xs,ys=axes
    if any(v[0]<0 or v[-1]>n or abs((v[1]-v[0])/stride-pitch)>.05*pitch
           for v,n in zip(axes,a.shape[1::-1])): return
    occupied=set(zip(fits[0][0][good],fits[1][0][good]))
    if len(occupied)<.35*(len(xs)-1)*(len(ys)-1) or len(set(color[good]))<2:
        return
    # Recover sparse outer ranks using repeated artwork, including pieces
    # whose colours broke into several small components on the coarse pass.
    def samples(lines,limit):
        pitch=lines[1]-lines[0]
        centers=lines[0]+(np.arange(-1,len(lines))+.5)*pitch
        return np.clip(np.rint(centers[:,None]+np.linspace(-.3,.3,5)*pitch).astype(int),0,limit-1)
    ix,iy=samples(xs,a.shape[1]),samples(ys,a.shape[0])
    chips=a[iy[:,None,:,None],ix[None,:,None,:]].astype(np.int16)
    inside=chips[1:-1,1:-1].reshape(-1,5,5,3)
    colored=np.ptp(inside,axis=3).mean((1,2))>55
    if colored.sum()<.5*len(inside): return
    refs=inside[colored].reshape(-1,75)
    def repeats(edge):
        return sum(np.abs(refs-c.reshape(75)).mean(1).min()<24 for c in edge)>=2
    for j,(lines,limit,tiles) in enumerate(zip(axes,a.shape[1::-1],(chips.swapaxes(0,1),chips))):
        step=lines[1]-lines[0]
        if lines[0]>=step and repeats(tiles[0,1:-1]):
            lines=np.r_[lines[0]-step,lines]
        if lines[-1]+step<=limit and repeats(tiles[-1,1:-1]):
            lines=np.r_[lines,lines[-1]+step]
        axes[j]=lines
    return tuple(axes)


class _GutterGrid(tuple):
    """Visible cell gutters already locate each tile. Do not recenter on adjacent artwork."""

    def visible(self, frame):
        # Recheck both edges of every gutter at their original screen positions.
        a = np.asarray(frame)
        for image,(edges,minimum) in zip((a,a.transpose(1,0,2)),self.edges):
            d = image[::3,edges].astype(np.int16) - image[::3,edges-1]
            if (np.abs(d).max(2)>8).sum(0).min() < minimum:
                return False
        return True

def _gutter_grid(a, description):
    """Use a public board size only if both edges of every gutter are visible."""
    from itertools import combinations
    m = re.search(r'\b(\d+)\s*[x×]\s*(\d+)\s+(?:grid|board)\b', description or '', re.I)
    if not m or not all(3 <= int(n) <= 20 for n in m.groups()):
        return
    axes, pitches, checks = [], [], []
    for image, n in zip((a, a.transpose(1, 0, 2)), map(int, m.groups())):
        diff = np.diff(image[::3].astype(np.int16), axis=1)
        strength = np.r_[0, (np.abs(diff).max(2) > 8).sum(0)]
        edges = sorted(i for i in strength.argsort()[-8*n:] if strength[i] > .12*len(diff))
        if len(edges) < 2*n:
            return
        left, right = np.array(list(combinations(edges, 2))).T
        pitch = (right-left)[:, None]/n
        widths = np.arange(2, round(.24*pitch.max())+1)
        pair, index = np.where((widths >= .05*pitch) & (widths <= .24*pitch) & (pitch >= 24))
        if not len(pair):
            return
        gap = widths[index]
        step = (right[pair]-left[pair]-gap)/n
        starts = np.rint(np.arange(n+1)*step[:, None]+left[pair, None]).astype(int)
        peak = np.lib.stride_tricks.sliding_window_view(np.pad(strength, 2), 5).max(1)
        votes = peak[np.c_[starts, starts+gap[:, None]]]
        scores = votes.sum(1)*(votes.min(1) >= .26*step*n/3)
        k = scores.argmax()
        if not scores[k]:
            return
        target = np.r_[starts[k],starts[k]+gap[k]]
        nearby = (target[:,None]+np.arange(-2,3)).clip(1,len(strength)-1)
        checks.append((nearby[np.arange(len(target)),strength[nearby].argmax(1)],.26*step[k]*n/3))
        axes.append(starts[k]+gap[k]/2)
        pitches.append(step[k])
    if abs(pitches[0]/pitches[1]-1) < .08:
        grid = _GutterGrid(axes)
        grid.edges = checks
        return grid


def _board(frame, crop, cache, description=None):
    key = frame.size, crop
    sig = np.asarray(frame.resize((96, 64), Image.NEAREST), dtype=np.int16)
    if cache and key == cache[0]:
        delta = np.max(np.abs(sig-cache[1]), axis=2)
        if np.mean(delta > 24) < (.016 if cache[2] else .002):
            return cache[2], cache
    a = np.asarray(frame)
    gutters = _gutter_grid(a, description)
    raw = gutters or _line_board(a) or _detect_implicit_board_grid(a) or _tile_lattice(a)
    sprite = raw is None
    if sprite:
        raw = _sprite_grid(a)
    result = None
    if raw:
        l,t,r,b = crop or (0,0,*frame.size)
        xs,ys = raw
        if l <= xs[0] < xs[-1] <= r and t <= ys[0] < ys[-1] <= b:
            result = tuple(tuple((float(q)-lo)/(hi-lo) for q in lines)
                           for lines,lo,hi in ((xs,l,r),(ys,t,b)))
            if sprite:
                result = _SpriteGrid(result)
            elif gutters:
                result = _GutterGrid(result)
                result.edges = gutters.edges
    # Do not label a sliding board during a transition. Re-detect on the next request.
    if result and cache and key == cache[0] and cache[2]:
        if any(len(a) == len(b) and abs(a[0]-b[0]) > (a[1]-a[0])/2
               for a,b in zip(result,cache[2])):
            return None, None
    return result, (key,sig,result)


class BoardReader:
    """Visual labels only. A label describes a tile's appearance, not its meaning."""
    def __init__(self):
        self.tiles = []
        self.previous_cells = {}
        self.shape = None
        self.history = deque(maxlen=160)
        self.pending = deque(maxlen=3)
        self.moves = deque(maxlen=self.history.maxlen)
        self.boundaries = deque(maxlen=self.history.maxlen)
        self.comparison = ''

    def ingest(self,raw,box,grid):
        for command,before,after,old,new,crop in self.pending:
            if grid and box==crop and all(len(a)==len(b)==len(c) for a,b,c in zip(grid,old,new)):
                first,last = self.read(raw(before),old),self.read(raw(after),new)
                if first and last:
                    self.record(command,first,last,old)
        self.pending.clear()

    def record(self,cmd,before,after,grid,expected=None):
        # Resolve in the original input grid. Never assign a macro to a single cell.
        move = None
        tap = re.fullmatch(r'tap (\S+)',cmd)
        pointer = re.fullmatch(r'(?:click (\d+) (\d+)|drag (\d+) (\d+) (\d+) (\d+))',cmd)
        if tap:
            move = tap[1]
        elif pointer and grid:
            coords = [v for v in pointer.groups() if v is not None]
            axes = tuple(grid)*(len(coords)//2)
            xy = tuple(int(np.searchsorted(axis,int(v)/999,side='right'))-1
                       for axis,v in zip(axes,coords))
            if all(0<=i<len(axis)-1 for i,axis in zip(xy,axes)):
                move = xy
        while before and len(self.history) >= max(1, 24000//max(1,len(before)*len(before[0]))):
            self.history.popleft()
            self.moves.popleft()
            self.boundaries.popleft()
        boundary = self._boundary(before, after, expected)
        self.boundaries.append(boundary)
        self.history.append((cmd,before,after))
        self.moves.append(move)
        if boundary:
            self.comparison = ''
        elif isinstance(move,tuple) and before and after:
            mismatch = expected is not None and expected!=after
            note = self.contrast(len(self.history)-1,mismatch)
            self.comparison = note

    def _boundary(self, before, after, expected):
        # Keep the observation. Only quarantine a likely repopulation of a
        # sparse board, never a lone relabel, ordinary undo or predicted cascade.
        if not before or not after or before == after or expected == after:
            return False
        reset = any(after == old for _,old,_ in self.history)
        if not reset and expected is None:
            return False
        values = [v for row in before for v in row]
        bg, count = _collections.Counter(values).most_common(1)[0]
        if count*2 <= len(values):
            return False
        def occupied(b):
            return {(x,y) for y,row in enumerate(b) for x,v in enumerate(row) if v != bg}
        new, old = occupied(after), occupied(before)
        added = new - old
        if len(added)<2 or 2*len(added)<len(new):
            return False
        return (reset and len(new)>len(old)) or (expected is not None and
                len(new)>len(occupied(expected)) and len(new-occupied(expected))>=2 and
                any(before[y][x]!=after[y][x] for x,y in old))

    def contrast(self,index,mismatch):
        # Align by the action, compare the UNION of affected offsets. A cell
        # that did not change in one trial may explain a different outcome.
        def sample(k,offset):
            x,y = self.moves[k]
            x,y = x+offset[0],y+offset[1]
            _,b,t = self.history[k]
            return (b[y][x],t[y][x]) if 0<=y<len(b) and 0<=x<len(b[y]) else ('edge','edge')
        def effect(k):
            _,b,t = self.history[k]
            x,y = self.moves[k]
            return {(i-x,j-y):(v,t[j][i]) for j,row in enumerate(b) for i,v in enumerate(row)
                    if v!=t[j][i]}
        if not isinstance(self.moves[index],tuple) or len(self.moves[index])!=2:
            return ''
        key = sample(index,(0,0))[0]
        now = effect(index)
        if len(now)>12:
            return ''
        other = None
        for j in range(index-1,-1,-1):
            if self.boundaries[j] or not isinstance(self.moves[j],tuple) or len(self.moves[j])!=2 or sample(j,(0,0))[0]!=key:
                continue
            old = effect(j)
            if old==now and not mismatch:
                return ''
            if old!=now and len(old)<=12 and other is None:
                other = j,old
                if mismatch:
                    break
        if other:
            j,old = other
            offsets = sorted(set(old)|set(now)|{(0,0)},key=lambda p:(abs(p[0])+abs(p[1]),p))[:6]
            def row(k):
                return ' '.join('%s>%s'%sample(k,p) for p in offsets)
            return (f'Same clicked ID {key}, different effects. Relative offsets {offsets}: '
                    f'history[{j}] {row(j)} vs history[{index}] {row(index)}. '
                    'Compare unchanged context too. Test a conditional rule, not the latest patch.')
        return ''

    def describe(self, board):
        """Group like-looking tiles, not necessarily the same physical object."""
        groups = {}
        for y,row in enumerate(board):
            for x,k in enumerate(row):
                groups.setdefault(k,[]).append((x,y))
        poses = {}
        objects = {}
        for k,xy in sorted(groups.items()):
            tile = self.tiles[k]
            shape = tile[:-3].reshape(18,18)
            family,rot = k,0
            if shape.std()>10 and len(groups)<=32:
                # Align the ink, ignoring the position of the glyph in its tile.
                ink = np.abs(shape-np.median(shape))
                yy,xx = np.where(ink>ink.max()*.5)
                glyph = ink[yy.min():yy.max()+1,xx.min():xx.max()+1]
                norm = np.asarray(Image.fromarray(glyph).resize((12,12),Image.BILINEAR))
                norm = norm / max(1,float(np.sqrt(np.mean(norm**2))))
                for other,template in poses.items():
                    errors = [np.mean((np.rot90(template,-i)-norm)**2) for i in range(4)]
                    if min(errors)<.16:
                        family,rot = other,90*int(np.argmin(errors))
                        break
                if family==k:
                    poses[k] = norm
            objects[k] = dict(cells=xy,rgb=tuple(map(round,tile[-3:])),shape=family,rotation=rot)
        return objects

    def read(self, image, grid):
        xs,ys = grid
        shape = (len(ys)-1,len(xs)-1)
        if self.shape != shape:
            self.tiles.clear()
            self.history.clear()
            self.moves.clear()
            self.boundaries.clear()
            self.comparison = ''
            self.shape = shape
            self.previous_cells = {}
        h,w = shape
        bounds = tuple(round(p*n) for p,n in zip((xs[0],ys[0],xs[-1],ys[-1]),image.size*2))
        im = image.crop(bounds).resize((w*24,h*24),Image.BILINEAR)
        cells = np.asarray(im,dtype=np.float32).reshape(h,24,w,24,3).transpose(0,2,1,3,4)
        # Recenter isolated sprites on uniform boards before comparing them. A
        # subcell grid fit can move by a few pixels as edge sprites disappear.
        if h*w<=144 and not isinstance(grid,_GutterGrid):
            bg = np.median(cells[:,:,::4,::4].reshape(-1,3),axis=0)
            if (np.abs(cells-bg).max(-1)<12).mean()>.35:
                cells = cells.copy()
                for j,i in np.argwhere((np.abs(cells-bg).max(-1)>18).mean((2,3))>.2):
                    bounds = (xs[i],ys[j],xs[i+1],ys[j+1])
                    l,t,r,b = (round(p*n) for p,n in zip(bounds,image.size*2))
                    dx,dy = (r-l)//8,(b-t)//8
                    tile = image.crop((l-dx,t-dy,r+dx,b+dy))
                    # A margin outside the board can itself contrast with the board.
                    # Reject weak surrounding bands relative to the sprite, not its hue.
                    distance = np.abs(np.asarray(tile)-bg).max(2)
                    mask = distance>max(18, .4*np.median(distance[dy:dy+b-t,dx:dx+r-l]))
                    def central(axis):
                        indices = np.flatnonzero(mask.mean(axis)>.35)
                        return max(np.split(indices,np.flatnonzero(np.diff(indices)>1)+1),key=len)
                    x,y = central(0),central(1)
                    if len(x)>.4*tile.width and len(y)>.4*tile.height:
                        obj = tile.crop((x[0],y[0],x[-1]+1,y[-1]+1))
                        cells[j,i] = np.asarray(obj.resize((24,24),Image.BILINEAR))
        cores = cells[:,:,3:-3,3:-3].reshape(h*w,-1,3)
        patches = cores.mean(2)
        patches -= patches.mean(1,keepdims=True)
        if isinstance(grid,_GutterGrid):
            # Suppress subpixel jitter before comparing glyphs.
            a = cells[:,:,2:-2,2:-2].mean(4)
            a = (a[:,:,:-2]+2*a[:,:,1:-1]+a[:,:,2:])*.25
            patches = ((a[:,:,:,:-2]+2*a[:,:,:,1:-1]+a[:,:,:,2:])*.25).reshape(h*w,-1)
            patches -= patches.mean(1,keepdims=True)
        colors = cores.mean(1)
        if isinstance(grid,_SpriteGrid):
            # Ignore bevels and edge shadows, pool highlights to tolerate subpixel shifts.
            colors = cells[:,:,7:17,7:17].mean((2,3)).reshape(h*w,3)
            pooled = patches.reshape(-1,3,6,3,6).mean((2,4))
            patches = pooled.repeat(6,1).repeat(6,2).reshape(h*w,-1)
        # Compare interiors in RGB. Keep identities stable across moves and conversation trims.
        bank = np.empty((1024,patches.shape[1]+3),np.float32)
        if self.tiles:
            bank[:len(self.tiles)] = self.tiles
        labels = []
        exact = {}
        for p,col,contrast in zip(patches,colors,patches.std(1)):
            key = p.tobytes()+col.tobytes()
            if key in self.previous_cells:
                labels.append(self.previous_cells[key])
                exact[key] = labels[-1]
                continue
            n = len(self.tiles)
            if n:
                candidates = np.flatnonzero(np.abs(bank[:n,-3:]-col).max(1)<20)
                if len(candidates):
                    templates = bank[candidates,:-3]
                    err = ((templates-p)**2).mean(1)
                    limit = max(18 if isinstance(grid,_SpriteGrid) else 5,contrast*.20)
                    if not isinstance(grid,_SpriteGrid) and contrast>3:
                        # Match the nearest shape, allowing sub-cell rounding at grid boundaries.
                        limit = max(2,contrast*.30)
                        if err.min()>limit**2:
                            shifts = np.lib.stride_tricks.sliding_window_view(p.reshape(18,18),(16,16))
                            if isinstance(grid,_GutterGrid):
                                shifts = np.concatenate((shifts,(shifts[1:]+shifts[:-1])*.5))
                                shifts = np.concatenate((shifts,(shifts[:,1:]+shifts[:,:-1])*.5),axis=1)
                            if h*w>144 and len(candidates)>8:
                                nearest = np.argpartition(err,7)[:8]
                                candidates,templates = candidates[nearest],templates[nearest]
                            delta = templates.reshape(-1,18,18)[:,None,None,1:-1,1:-1]-shifts
                            err = (delta*delta).mean((-2,-1)).min((1,2))
                    best = int(err.argmin())
                    if err[best]<limit**2:
                        exact[key] = int(candidates[best])
                        labels.append(exact[key])
                        continue
            if n==len(bank):
                return None
            bank[n,:-3],bank[n,-3:] = p,col
            self.tiles.append(bank[n].copy())
            labels.append(n)
            exact[key] = n
        self.previous_cells = exact
        return [labels[i:i+w] for i in range(0,len(labels),w)]


def _marks(frame,grid):
    """Representative contrasting RGB, from the unannotated grid interiors."""
    xs,ys = grid
    w,h = len(xs)-1,len(ys)-1
    box = tuple(round(q*n) for q,n in zip((xs[0],ys[0],xs[-1],ys[-1]),frame.size*2))
    im = frame.crop(box).resize((12*w,12*h),Image.BILINEAR)
    cells = np.asarray(im,dtype=np.int16).reshape(h,12,w,12,3).transpose(0,2,1,3,4)
    a = cells[:,:,1:-1,1:-1].reshape(-1,100,3)
    contrast = np.abs(a-np.median(a[:,::8],axis=(0,1))).max(2)
    hits = np.argpartition(contrast,-5,axis=1)[:,-5:]
    return a[np.arange(len(a))[:,None],hits].mean(1).round().astype(int)


def _probe_changes(a,b,w,events=None):
    # Pair nearby rare marks only when the match is unique both ways.
    if (np.abs(a-b).max(1)>45).mean()>.3:
        return 'broad change; do not infer a single transition'
    def xy(i):
        return f'{i%w},{i//w}'
    def local(ids,k):
        return ids[(abs(ids%w-k%w)<=1)&(abs(ids//w-k//w)<=1)]
    notes = []
    for i in np.argsort(-np.ptp(a,axis=1))[:16]:
        near = np.flatnonzero(np.abs(a-a[i]).max(1)<32)
        if len(near)>6:
            continue
        dst = local(np.flatnonzero(np.abs(b-a[i]).max(1)<32),i)
        if not len(dst):
            if events is not None:
                events.append((a[i], 'lost'))
            notes.append((False,len(near),f'{",".join(map(str,a[i]))}@{xy(i)}>lost'))
        elif len(dst)==1 and len(local(near,dst[0]))==1:
            j = dst[0]
            if events is not None:
                events.append((a[i], 'still' if i==j else 'moved'))
            notes.append((i==j,len(near),f'{",".join(map(str,a[i]))}@{xy(i)}>'+("same" if i==j else xy(j))))
    for i in np.argsort(-np.ptp(b,axis=1))[:16]:
        near = np.flatnonzero(np.abs(b-b[i]).max(1)<32)
        if len(near)<=6 and not len(local(np.flatnonzero(np.abs(a-b[i]).max(1)<32),i)):
            notes.append((False,len(near),f'new:{",".join(map(str,b[i]))}@{xy(i)}'))
    return ' '.join(t for _,_,t in sorted(notes,key=lambda r:(r[1],r[0]))[:10])


def _margin_delta(before, after, grid):
    """Visible changes outside the board. Show both readings, never infer a score."""
    w,h = before.size
    xs,ys = grid
    l,r = round(w*xs[0]),round(w*xs[-1])
    t,b = round(h*ys[0]),round(h*ys[-1])
    pairs = []
    for box in ((0,0,w,t),(0,b,w,h),(0,t,l,b),(r,t,w,b)):
        if min(box[2]-box[0],box[3]-box[1])<5:
            continue
        a,c = before.crop(box),after.crop(box)
        d = np.abs(np.asarray(a,dtype=np.int16)-np.asarray(c)).max(2)>55
        if d.sum()<4 or d.mean()>.18:
            continue
        y,x = np.nonzero(d)
        # Group nearby changed glyphs with their surrounding labels.
        for group in np.split(np.arange(len(y)),np.flatnonzero(np.diff(y)>16)+1)[:3]:
            xx = np.sort(x[group])
            for cols in np.split(xx,np.flatnonzero(np.diff(xx)>245)+1):
                if len(cols)<4: continue
                rect = (max(0,int(cols[0])-175),max(0,int(y[group[0]])-9),
                        min(a.width,int(cols[-1])+50),min(a.height,int(y[group[-1]])+10))
                if rect[3]-rect[1]<=70:
                    pairs.append((len(cols),a.crop(rect),c.crop(rect)))
    return sorted(pairs,key=lambda z:-z[0])[:3]


class TurnExperience:
    """Per-game visual experiments. Only compare settled observations across accepted input."""
    def __init__(self):
        self.path = deque(maxlen=128)
        self.examples = deque(maxlen=24)
        self.probes = deque(maxlen=4)
        self.observations = deque(maxlen=24)
        self.contrasts = deque(maxlen=3)
        self.pending = []
        self.before = None

    @staticmethod
    def patches(frame, grid):
        # Sample the interiors before drawing either coordinate overlay.
        xs, ys = grid
        cols, rows = len(xs)-1, len(ys)-1
        box = tuple(round(q*n) for q,n in zip((xs[0],ys[0],xs[-1],ys[-1]), frame.size*2))
        im = frame.crop(box).convert('L').resize((cols*12, rows*12), Image.BILINEAR)
        return np.asarray(im, dtype=np.int16).reshape(rows,12,cols,12).transpose(0,2,1,3)[:,:,1:-1,1:-1].copy()

    def feedback(self,frame,grid,crop):
        self.panel = None
        probes = list(self.probes)
        self.probes.clear()
        if not probes or not grid:
            return ''
        lines = []
        prev = frame.crop(crop) if crop else frame
        last = _marks(prev,grid)
        strips, batch = [], []
        for e,data,old,box in reversed(probes):
            if (box!=crop or not old or e.get('ack')!='accepted' or e.get('replaced')
                    or e.get('change') is None or e.get('accepted') is False
                    or any(len(a)!=len(b) or max(abs(x-y) for x,y in zip(a,b))>.01 for a,b in zip(old,grid))):
                break
            image = Image.open(io.BytesIO(data))
            if image.size!=frame.size:
                break
            view = (image.crop(box) if box else image).convert('RGB')
            first = _marks(view,grid)
            events = []
            diff = _probe_changes(first,last,len(grid[0])-1,events)
            batch.append((e['t'],events,e['cmd'],diff))
            pairs = _margin_delta(view,prev,grid)
            if pairs:
                strips.append((e['t'],pairs))
            if diff or pairs:
                lines.append(f"{e['t']:.1f}s {e['cmd']}: {diff}")
                if e.get('hypothesis'):
                    lines.append('Prior PLAN (untested; compare to the next observation): '+e['hypothesis'])
            last,prev = first,view
        for t,events,cmd,diff in reversed(batch):
            # Save observations independently of the model's interpretation.
            if '>lost' in diff:
                facts = sorted(diff.split(), key=lambda x: '>lost' not in x)[:4]
                self.contrasts.append(f"{t:.1f}s {cmd}: " + ' '.join(facts))
            if events:
                self.observations.append((t,events))
            else:
                self.observations.clear()
        if not lines:
            return ''
        if strips:
            rows = []
            for tm,pairs in reversed(strips):
                height = max(32,max(a.height for _,a,_ in pairs))
                row = Image.new('RGB',(1024,height*2+4),(36,36,36))
                draw = ImageDraw.Draw(row)
                for j,label in enumerate((f'{tm:.1f}s','after')):
                    draw.text((4,j*(height+4)),label,fill='white',font=ImageFont.load_default())
                x = 70
                for _,a,c in pairs:
                    width = min(round(a.width*height/a.height),940//len(pairs))
                    for j,im in enumerate((a,c)):
                        row.paste(im.resize((width,height)),(x,j*(height+4)))
                    x += width+4
                rows.append(row.crop((0,0,x,row.height)))
            self.panel = Image.new('RGB',(max(r.width for r in rows),sum(r.height+4 for r in rows)))
            y = 0
            for row in rows:
                self.panel.paste(row,(0,y))
                y += row.height+4
        evidence = []
        for rgb,_ in batch[0][1]:
            if any(np.max(abs(rgb-old))<32 for old,_ in evidence):
                continue
            seen = [(t,{kind for c,kind in marks if np.max(abs(c-rgb))<32})
                    for t,marks in self.observations]
            moves = [t for t,k in seen if 'moved' in k]
            lost = [t for t,k in seen if 'lost' in k]
            if moves or lost:
                evidence.append((rgb, f'{",".join(map(str,rgb))}: moved {len(moves)} turns, '
                                      + (f'last lost {lost[-1]:.1f}s' if lost else 'no loss seen')))
        if evidence:
            lines.insert(0,'Recent similar colours (not identities): ' + ' | '.join(s for _,s in evidence[:4])
                         + '. Compare a loss to ordinary motion on the indicated turns. If the effect is untested, '
                           'try a safe interaction rather than assuming danger or benefit.')
        return ('Accepted key probes, possible local matches RGB@col,row>next (same = same cell; '
                'lost/new = no nearby match, not proof of removal/spawn). Compare each action with its own '
                'outcome, even without displacement. Test competing explanations before repeating a failed plan.\n'
                + '\n'.join(reversed(lines)))

    def sent(self, entry, frame, grid, crop):
        if grid and entry.get('tool')=='press_key' and entry['cmd'].startswith('tap '):
            self.probes.append((entry,frame,grid,crop))
        else:
            self.probes.clear()
        if not self.pending:
            self.before = None
            if grid:
                image = Image.open(io.BytesIO(frame))
                self.before = self.patches(image.crop(crop) if crop else image, grid)
        self.pending.append(entry)

    def observe(self, frame, grid):
        entries, self.pending = self.pending, []
        old, self.before = self.before, None
        if not grid or old is None or not entries or any(
                e.get('ack') != 'accepted' or e.get('replaced') or e['change'] is None for e in entries):
            self.path.clear()
            return ''
        cur = self.patches(frame, grid)
        if cur.shape != old.shape:
            self.path.clear()
            return ''
        cols = cur.shape[1]
        def label(i):
            return f'({i%cols},{i//cols})'
        def fingerprint(a):
            return a.reshape(*a.shape[:2],5,2,5,2).mean((3,5)).astype(np.int16)
        state, now = fingerprint(old), fingerprint(cur)
        def same(a,b):
            if a.shape != b.shape:
                return False
            diff = np.abs(a-b)
            return diff.max() < 32 and diff.mean((2,3)).max() < 12
        if self.path and not same(self.path[-1][1],state):
            self.path.clear()
        actions = []
        for e in entries:
            cmd = e['cmd']
            drag = re.fullmatch(r'drag (\d+) (\d+) (\d+) (\d+)(?: \d+)?',cmd)
            if drag:
                x,y,u,v = map(int,drag.groups())
                cmd = f'drag dx={u-x:+} dy={v-y:+}'
            actions.append(cmd)
        cmd = '; '.join(actions)
        delta = np.abs(old-cur).mean((2,3)).ravel()
        changed = np.flatnonzero(delta > 16)
        effect = 'no clear cell change'
        if len(changed):
            effect = 'changed ' + ' '.join(map(label,changed[:8]))
            if len(changed)>8:
                effect += f' (+{len(changed)-8} more)'
        a,b = old.reshape(-1,100),cur.reshape(-1,100)
        # A repeated texture has no unique identity. Never assign a whole macro to its first click.
        if 1 < len(changed) <= 8 and len(entries) == 1 and 'target' in entries[0]:
            matches = []
            for i in changed:
                if a[i].std() <= 12:
                    continue
                hits = np.flatnonzero(np.abs(b[changed]-a[i]).mean(1)<16)
                if len(hits)==1:
                    j = changed[hits[0]]
                    if np.count_nonzero(np.abs(a[changed]-b[j]).mean(1)<16)==1:
                        matches.append(label(i)+'->'+label(j))
                        xy = entries[0]['target']
                        if (cmd.startswith('click ') and len(changed)==2
                                and all(axis[k] <= pos/999 < axis[k+1]
                                        for axis,k,pos in zip(grid,(i%cols,i//cols),xy))):
                            self.examples.append((a[i].copy(), (j%cols-i%cols,j//cols-i//cols)))
            if matches:
                effect += '; similar patches ' + ', '.join(matches[:4])
        self.path.append((state,now,cmd,effect))
        short = cmd if len(cmd)<=96 else cmd[:38]+' ... '+cmd[-50:]
        lines = [f'SDK accepted: {short}. Approximate visual changes (not a full ID diff): {effect}.']
        if not len(changed) and same(state,now):
            if re.fullmatch(r'wait(?: \d+)?',cmd):
                lines.append('Waiting left this board unchanged. Unless a timer or animation matters, '
                             'try a move or compute a plan now.')
            elif any(c==cmd and same(start,state) and same(end,state)
                     for start,end,c,_ in list(self.path)[:-1]):
                lines.append('Repeated input without visible effect. Recheck the rule or try a different '
                             'action; repeat only if timing or hidden state matters.')
        prior = [(i,c,r) for i,(start,_,c,r) in enumerate(self.path) if same(start,now)]
        if prior:
            lines.append('Similar layout before (not proof a move fails): ' + ' | '.join(
                f'{c[:48]}: {r[:80]}, back after {len(self.path)-i} plans' for i,c,r in prior[-3:]))
            route = [p[2][:45] for p in list(self.path)[prior[-1][0]:]]
            if len(route)>1:
                lines.append('Return path: '+' / '.join(route if len(route)<=4 else route[:2]+['...']+route[-2:]))
        if self.examples:
            seen = {}
            for patch,shift in self.examples:
                for i in np.flatnonzero(np.abs(b-patch).mean(1)<16):
                    seen.setdefault(i,set()).add(shift)
            hints = [f'{label(i)} {next(iter(shifts))}' for i,shifts in seen.items() if len(shifts)==1]
            if hints:
                lines.append('Past click on similar shape, observed (dc,dr): '+'; '.join(hints[:3]))
        return '\n'.join(lines)


def _map_cells(act, board):
    if not board:
        raise ValueError('no grid on NOW')
    parts = re.split(r'([;|])', _command_line(act))
    for i, part in enumerate(parts):
        if not re.search(r'\bcell\b', part, re.I):
            continue
        m = re.fullmatch(r'\s*cell\s+([0-9]+)\s+([0-9]+)\s*', part, re.I)
        if not m:
            raise ValueError('expected cell col row')
        xy = []
        for axis, idx in zip(board, map(int, m.groups())):
            if idx >= len(axis)-1:
                raise ValueError('cell outside grid')
            xy.append(round(999*(axis[idx]+axis[idx+1])/2))
        parts[i] = f'click {xy[0]} {xy[1]}'
    return ''.join(parts)


def _board_overlay(im, xs, ys):
    d = ImageDraw.Draw(im, 'RGBA')
    w,h = im.size
    xx,yy = [round(x*(w-1)) for x in xs], [round(y*(h-1)) for y in ys]
    font = _font(max(10,min(15,(xx[1]-xx[0])//2,(yy[1]-yy[0])//2)))
    for vertical, lines, a, b, extent in ((True,xx,yy[0],yy[-1],h),(False,yy,xx[0],xx[-1],w)):
        for i,v in enumerate(lines):
            d.line((v,a,v,b) if vertical else (a,v,b,v), (50,235,226,115))
            if i:
                mid = (v+lines[i-1])//2
                off = b+10 if b+19<extent else a-10
                d.text((mid,off) if vertical else (off,mid),str(i-1),font=font,anchor='mm',
                       fill='gold',stroke_width=1,stroke_fill='black')



def grid_overlay(img):
    """Faint lines every 100 units of the 0-999 action grid with edge labels (cached per resolution)."""
    im = img.convert('RGBA')
    w, h = im.size
    layer = _GRID_CACHE.get((w, h))
    if layer is None:
        if len(_GRID_CACHE) >= 8:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fs = max(10, min(w, h) // 45)
        font = _font(fs)
        for v in range(100, 1000, 100):
            x = round(v * (w - 1) / 999)
            y = round(v * (h - 1) / 999)
            d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
            d.line([(0, y), (w, y)], fill=(255, 0, 255, 46), width=1)
            for (tx, ty) in ((x + 2, 1), (1, y + 1)):
                d.rectangle([tx - 1, ty - 1, tx + 3 * fs * 0.62, ty + fs + 1], fill=(0, 0, 0, 120))
                d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=font)
        _GRID_CACHE[(w, h)] = layer
    return Image.alpha_composite(im, layer).convert('RGB')


# ---- pixels ------------------------------------------------------------------------------------------------
def _small(img):
    return np.asarray(img.convert('L').resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


def _screen_key(small):
    q = (small[::6, ::6] * 7).astype(np.uint8)   # coarse: robust to small HUD/timer changes
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def _jpeg_of(item):
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ('image', 'jpeg', 'data'):
        v = getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def _refusal(last):
    """Error text if the previous reply was refused, else ''."""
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


# deterministic probes for a screen that ignores the model's inputs (menus, focus, game-over)
UNSTICK = [
    'click 500 500', 'tap Enter', 'tap Space', 'click 500 620', 'click 500 760', 'tap ArrowDown; tap Enter',
    'click 500 380', 'hold ArrowRight 600; tap ArrowUp', 'click 500 880', 'click 320 500',
]


from concurrent.futures import ThreadPoolExecutor
_LIVE_DECODE = ThreadPoolExecutor(max_workers=3)

def _prepare_live(data, box):
    # Decode the SDK JPEG once. Share full RGB bytes with the reduction before wrapping for PIL.
    if hasattr(_cv,'IMREAD_COLOR_RGB') and data[:2]==b'\xff\xd8':
        pixels = _cv.imdecode(np.frombuffer(data,np.uint8),_cv.IMREAD_COLOR_RGB | _cv.IMREAD_IGNORE_ORIENTATION)
        if pixels is not None:
            area = pixels
            if box:
                x,y,r,b = box
                area = pixels[y:b,x:r]
            return _LIVE_DECODE.submit(_reduce_pixels,area), Image.fromarray(pixels)
    frame = _live_frame(data)
    return _LIVE_DECODE.submit(ctl_view,frame,box), frame


def _live_frame(data):
    im = Image.open(io.BytesIO(data))
    if im.mode != 'RGB': return im.convert('RGB')
    im.load()
    return im


SEARCH_TOKENS = 12288
SEARCH_LIFETIME = 180.0
COACH_STALE_S = 75.0   # coach replies older than this (game time since the request started) are dropped


class BackgroundCoach:
    """One outstanding planner request across games (after lightningv08); the second server slot stays for the actor."""

    def __init__(self, client):
        self.client = client
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current = None

    def available(self):
        return self.current is None or self.current.done()

    def start(self, request):
        self.current = self.pool.submit(self.client.generate, *request)
        return self.current


BACKGROUND_COACH = BackgroundCoach(FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME))


# ---- v2 additions: game-area crop, program commit window, correct effect attribution -------------------
COMMIT_MAX_S = 1.5       # the timed part of a program (taps, clicks, waits, timed holds) runs to its end, up to this
CROP = True              # send the model only the game area when the page around it is a flat colour
CROP_TOL = 20            # colour distance (max over RGB, 0-255) still counted as the page colour
CROP_MIN_CUT = 0.15      # crop only when that removes at least this share of the frame
CROP_MIN_SIDE = 0.2      # ... and the game area is at least this share of each frame side
CROP_MARGIN = 0.03       # margin kept around the game area, share of each frame side
UPSCALE_TO = 448         # a game area smaller than this (long side) is enlarged by an integer factor (<= 3)


def content_box(frame):
    """Bounding box (frame px) of everything that differs from a flat page colour around the frame, or None
    when the frame's border is not one flat colour (the game reaches the edge of the page)."""
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = np.asarray(frame.reduce(k) if k > 1 else frame, dtype=np.int16)
    h, w, _ = a.shape
    ring = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3),
                           a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    if (np.abs(ring - bg).max(1) > CROP_TOL).mean() > 0.03:
        return None
    # Channel medians are integral or half-integral. Keep the comparison exact.
    mask = np.zeros((h,w),dtype=bool)
    for i in range(3):
        mask |= np.abs(a[:,:,i]*2-int(bg[i]*2)) > 2*CROP_TOL
    rows = np.flatnonzero(mask.sum(1) >= 2)
    cols = np.flatnonzero(mask.sum(0) >= 2)
    if rows.size == 0 or cols.size == 0:
        return (fw * 0.5, fh * 0.5, fw * 0.5, fh * 0.5)     # blank screen: an empty box
    sx, sy = fw / w, fh / h
    return (cols[0] * sx, rows[0] * sy, (cols[-1] + 1) * sx, (rows[-1] + 1) * sy)


TURN_SETTLE_S = 0.8       # turns mode: after the coach's move has played, wait this long, then for a still
TURN_SETTLE_MAX_S = 3.0   # screen (3 grid points) or this much longer, before asking the coach again
TURN_LIVE_EPS = 0.008     # ... when the screen changes by more than this (mean |diff|, 0..1)

JOURNAL_N = 8             # coach replies kept as the coach's memory of this game
JOURNAL_FIELD_MAX = 400    # characters kept per field of a remembered reply
JOURNAL_MAX_CHARS = 4000   # the remembered replies shown per coach request (oldest dropped first)
JOURNAL_NOTE_MAX = 450     # characters per SCREEN / LEARNED / PLAN line in the actor's notes

DIFF_EPS, DIFF_MIN_SHARE = 24, .0005

def _trial_pairs(events, plan=''):
    # Match literal controls only to prioritize pictures, never to infer intent.
    if not events: return []
    def channel(cmd):
        return re.sub(r'\s+\d+', '', cmd)
    def mentioned(op):
        words = op.split()
        if words and words[0]=='hold' and len(words) in (3,5) and words[-1].isdigit():
            op = ' '.join(words[:-1])
        return bool(plan and op and re.search(r'(?<!\w)'+re.escape(op)+r'(?!\w)', plan, re.I))
    def rank(event):
        a,b,cmd = event
        return (not any(map(mentioned,cmd.split('; '))), ';' in cmd, not plan and cmd.startswith('wait'),
                abs(round((b-a)*1000)-400), -b)
    first = min(events,key=rank)
    others = [e for e in events if channel(e[2])!=channel(first[2])]
    if not others:
        others = [e for e in events if e[2]!=first[2]]
    if not others: return [first]
    return sorted([first, min(others,key=lambda e:(rank(e)[:-1],min(abs(e[1]-first[0]),abs(e[0]-first[1]))))])


def change_report(before, after):
    """Compact observed component changes, in the same grid as actions."""
    if before.size != after.size:
        return 'Viewport changed. Compare the new layout separately.'
    def sample(im):
        return np.asarray(im.resize((192,108), Image.BILINEAR), dtype=np.int16)
    a, b = sample(before), sample(after)
    mask = np.abs(a-b).max(-1) > DIFF_EPS
    inner = mask[6:-6, 10:-10]
    if not mask.any():
        return 'No visible change at sample resolution.'
    if not inner.any():
        return 'Change confined to edges. Check HUD or edge objects.'
    if mask.mean() > BIG_CHANGE:
        return 'Large change. Verify a new layout or restart before reusing earlier coordinates.'
    blobs = ctl_blobs(mask, limit=3, min_n=3, img=b)
    parts = []
    for blob in blobs:
        x0, y0 = blob.x0 * 192 // 1000, blob.y0 * 108 // 1000
        x1, y1 = (blob.x1+1)*192//1000+1, (blob.y1+1)*108//1000+1
        sl = np.s_[y0:y1, x0:x1]
        if not mask[sl].any():
            continue
        rgb = tuple(map(int, a[sl][mask[sl]].mean(0)))
        parts.append(f'{blob.x},{blob.y} {blob.w}x{blob.h} {rgb}->{blob.rgb}')
    return 'Changed patches (center size RGB): ' + ' | '.join(parts) if parts else 'Only isolated pixels changed.'


class QwenAgent:
    gemma = property(lambda self: self)  # legacy recorder reads agent.gemma.mode
    def __init__(self):
        self.last_elapsed = float('inf')
        self.desc = None
        self.game_epoch = 0
        self.table, self._tools_id = ToolTable([]), None
        self._new_game()

    # -- per-game state --------------------------------------------------------------------------------
    def reset_game(self):
        self.last_elapsed = float('inf')
        self.desc = None
        self._new_game()

    def _new_game(self):
        self.game_epoch = getattr(self, 'game_epoch', 0) + 1
        print('coach thinking so far:', COACH_STATS)
        self.steps = 0
        self.notes = ''
        self.big_before = None
        self.ignored = ''
        self.turn_before = self.turn_window = self.plan_box = None
        self.plan_grid = self.board_cache = None
        self.turn_experience = TurnExperience()
        self.opening_drag = self.skip_direction = None
        self.unsent = self.turn_reference = None
        if worker := getattr(getattr(self,'convo',None),'worker',None):
            with worker.lock: worker.close()
        self.convo = CoachConvo()

        self.search_plan = None
        self.search_report = []
        self.live_frame = None
        self.ordinary_before = None
        self.journal = []
        self.actor_run = Run('Actor',0)
        self.actor_end = self.best_run = self.request_run = self.actor_best = self.reading = None
        self.play_mode = None
        self.input_busy = False
        self.play_start = self.trial_after = self.plan_sent = None
        self.plan_id = 0
        self.actor_plan = ''
        self.evidence = deque(maxlen=96)
        self.version = 0
        self.turn_hold, self.turn_ops, self.turn_until, self.turn_t = False, None, None, 0.0
        self.turn_moves, self.turn_still = 0, 0
        self.last_prog_s = 0.0
        self.actor_advanced = False
        self.plan_t = None
        self.pending_plan = None
        self.coach_reply_can_act = False
        self.log = deque(maxlen=8)          # {'t', 'cmd', 'change', 'active', 'key', 'ops', 'commit'}
        self.frames = deque(maxlen=48)      # (elapsed, jpeg bytes)
        self.prev_small = None
        self.live_boundary = None
        self.frozen = 0
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.noop = {}                      # screen_key -> commands with low visual change
        self.unstick_i = 0
        self.last_action = 'none'
        self.thought_s = 0.0
        self.mode = ''
        self.run_entry = None               # log entry whose program ran during the last interval
        self.next_entry = None              # sent last step; it starts at the next observation
        self.commit_until = -1.0
        self.lat_est = 0.4                  # game seconds from a model step to its program's start
        self.win_active = 0.0               # largest change since the last model step
        self.union, self.full = None, False
        self.box = self.fbox = None         # crop box in screen px / frame px, None = whole frame
        self.view_box = None
        self.ctl = None                     # the coach's running controller (Controller) or None
        self.macro_note = ''
        self.ctl_cur = self.ctl_prev = None # controller views of this and the previous observation
        self.ctl_note = ''                  # why the last controller was rejected or dropped (told to the coach)
        self.ctl_handoff = None
        self.ctl_events = []                # start / stop / reject events (diagnostic logs)
        self.ctl_track = CtlTracker()
        self.ctl_vnow = None                # controller view of this observation (the tracker's)
        self.ctl_deferred = deque(maxlen=3)
        self.ctl_samples = deque(maxlen=3)  # recent views for compile-time controller dry-run

    # -- public interface ------------------------------------------------------------------------------
    def step(self, obs, tools):
        t0 = time.time()
        pad = T('ACT_SECONDS')
        try:
            action, pad = self._step(obs, tools)
        except Exception as e:
            print('agent error:', repr(e)[:300])
            action = Action('skip')
        self.thought_s = time.time() - t0
        time.sleep(max(0.0, pad - self.thought_s))
        return action

    # -- core --------------------------------------------------------------------------------------------
    def _step(self, obs, tools):
        tick_deadline = time.monotonic() + .16
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        info = getattr(obs, 'info', None) or {}
        desc = str(info.get('description', ''))
        receipt = getattr(obs, 'last_action', None) or {}
        restarted = any(d.get('code') in ('reload', 'relaunch') for d in (receipt.get('dropped') or []))
        # reset_game already initialized this epoch. Avoid a second reset on its first step.
        if restarted or (self.steps and el < self.last_elapsed - 0.5) or (self.desc is not None and desc != self.desc):
            self._new_game()
        self.desc = desc
        dt = max(0.,el-self.last_elapsed)
        self.last_elapsed = el
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        # Reuse only identical encoded observations. Keep all SDK and motion checks.
        live = self.ctl and self.ctl.on
        cached = self.live_frame if live else None
        recent = getattr(obs, 'frames', None) or ()
        pair = len(recent)>=2
        before = None
        if pair:
            a,b = _jpeg_of(recent[0]),_jpeg_of(recent[-1])
            if a and b and a!=b and a!=obs.image and live and (not cached or a!=cached[0]):
                before = _LIVE_DECODE.submit(lambda raw: _small(Image.open(io.BytesIO(raw))), a)
        reduced = small = None
        if cached and cached[0] == obs.image:
            frame,small = cached[1:3]
            if live and cached[3] == self.fbox:
                reduced = cached[4]
        else:
            if live:
                reduced, frame = _prepare_live(obs.image,self.fbox)
            else:
                frame = _live_frame(obs.image)
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])

        # Start the pure pixel reduction early. Only consume it for the same crop.
        predicted_box = self.fbox
        if reduced is None and self.ctl and self.ctl.on:
            reduced = _LIVE_DECODE.submit(ctl_view, frame, predicted_box)
        # screen change in the interval that just ended
        crop = None
        if reduced and CROP and not self.full:
            crop = cached[5] if live and cached and frame is cached[1] else None
            if crop is None:
                crop = _LIVE_DECODE.submit(content_box,frame)
        if small is None:
            small = _small(frame)
        # Reuse pixels only. Motion, receipts, crop votes and tracking still advance every tick.
        self.live_frame = (obs.image,frame,small,predicted_box,reduced,crop) if live else None
        diff = None if self.prev_small is None else np.abs(small - self.prev_small)
        delta = 1.0 if diff is None else float(diff.mean())
        window = self.turn_window if self.turn_hold else None
        local_motion = window is not None and diff is not None and np.count_nonzero(diff[window] > 0.02) >= 2
        motion = 0.0
        if pair:
            if a and b and a!=b:
                first = (small if a == obs.image else cached[2] if cached and a == cached[0]
                         else before.result() if before else _small(Image.open(io.BytesIO(a))))
                last = (small if b == obs.image else cached[2] if cached and b == cached[0]
                        else _small(Image.open(io.BytesIO(b))))
                span = np.abs(last-first)
                motion = float(span.mean())
                if window is not None:
                    local_motion |= np.count_nonzero(span[window] > 0.02) >= 2
        active = max(delta, motion) if self.prev_small is not None else 1.0
        # A reply takes effect at the grid point of the NEXT observation, so the change seen now belongs to the
        # program that was running before this point, not to the one sent last step (that one starts now).
        if self.run_entry is not None and self.prev_small is not None:
            e = self.run_entry
            e['change'] = max(e['change'] or 0.0, delta)
            e['active'] = max(e['active'], active)
        ran = self.run_entry
        if self.next_entry is not None:
            entry = self.next_entry
            if receipt.get('notice') or receipt.get('tool') != entry['tool']:
                entry['ack'] = 'unconfirmed'
            elif receipt.get('ok') is True:
                entry['ack'] = 'accepted'
            else:
                entry['ack'] = 'refused' if receipt.get('ok') is False else 'unconfirmed'
            entry['run_frame'] = receipt.get('run_frame')
            if entry['ack'] == 'accepted':
                entry['start'] = receipt.get('frame')
            if receipt.get('replaced') and ran:
                ran['replaced'] = True
        if receipt.get('dropped') and ran:
            ran['ack'] = 'dropped'
        if self.next_entry is not None and 'board' in self.next_entry:
            e = self.next_entry
            e['accepted'] = (receipt.get('ok') is True and receipt.get('tool') == e['tool']
                             and not receipt.get('notice') and not receipt.get('dropped'))
        if receipt.get('dropped') and ran and 'board' in ran:
            ran['accepted'] = False
        if self.next_entry is not None:
            self._finish(self.run_entry)
            self.run_entry, self.next_entry = self.next_entry, None
            self.lat_est = _clamp(0.7 * self.lat_est + 0.3 * (el - self.run_entry['t']), 0.2, 1.5)
            self.commit_until = el + self.run_entry['commit']
        prog = getattr(obs, 'program', None) or []
        self.input_busy = bool(prog or any((getattr(obs,'held',None) or {}).get(k) for k in ('keys','buttons')))
        self.ctl_tail_pending = (len(prog) > 2 and prog[-2]['keys'] and not any(p['buttons'] for p in prog)
                                 and prog[-2]['start_frame'] > (getattr(obs, 'frame', None) or receipt.get('frame') or 0))
        started = self.run_entry if self.run_entry is not ran else None
        # The newly accepted input cannot explain the picture at its own start frame.
        if (self.pending_plan and not self.turn_hold and ran and ran['source'] == 'Actor'
                and ran.get('ack') == 'accepted' and ran.get('start') is not None
                and ran['t'] >= self.plan_t and ran['start'] < obs.frame
                and any(op['op'] not in ('wait', 'move') for op in ran.get('ops') or ())):
            self.actor_advanced = True
        if (self.play_mode=='live' and ran and ran.get('ack')=='accepted' and ran.get('start') is not None
                and ran['t'] >= self.play_start and ran['tool'] != 'skip'
                and (self.trial_after is None or ran.get('plan_id') == self.plan_id)
                and ran['start']<obs.frame and diff is not None and not ran.get('observed')
                and (started or 'trial_start' not in ran or not getattr(obs,'program_left_s',0)
                     or (obs.frame-ran['start'])/20 >= ran['commit'])):
            ran['observed'] = True
            response = np.abs(small-ran['trial_start']) if 'trial_start' in ran else diff
            changed = 100*np.count_nonzero(response>.04)/response.size
            cut = ' replaced' if ran.get('replaced') else ''
            span = (ran.get('pictured'), ran['cmd'], ran['t'], ran['source'])
            who = f"Actor P{ran['plan_id']}" if ran.get('plan_id') else ran['source']
            self.evidence.append((el,f"{el:.2f}s f{ran['start']}->{obs.frame} {who} {ran['cmd']}{cut}: {changed:.1f}% pixels changed",span))
        self._timeline(ran, started, obs, receipt, prog)
        self.win_active = max(self.win_active, active)
        # Small moving pieces can be invisible to the whole-frame mean.
        self.turn_still = self.turn_still + 1 if active < FROZEN_EPS and not local_motion else 0
        previous, self.prev_small = self.prev_small, small
        skey = _screen_key(small)

        refused = _refusal(getattr(obs, 'last_action', None))
        submitted = self.run_entry if self.run_entry is not ran else None
        if submitted and submitted['tool'] == 'sequence':
            if submitted['ack'] == 'refused':
                self.seq_refusals += 1
                if self.seq_refusals >= 3:
                    self.use_sequence = False
            elif submitted['ack'] == 'accepted':
                self.seq_refusals = 0

        self._update_crop(frame, W, H, crop)
        boundary = self._live_change(previous, small, delta, el, refused)
        if (boundary is None or boundary) and self.ctl:
            self.macro_note = ''
        if self.play_mode=='live' and self.evidence:
            t,line,span = self.evidence[-1]
            if t==el and (boundary is None or boundary or (ran and ran.get('view')!=self.fbox)):
                self.evidence[-1] = t,line+' (scene/view change)',(None,*span[1:])
        if boundary is None:
            self.mode = 'scene-check'
            if any((getattr(obs,'held',None) or {}).get(k) for k in ('keys','buttons')):
                return self._send(parse_program('wait 100'), W, H, el, skey), 0.0
            return Action('skip'), 0.0
        owner = self.ctl.run if self.ctl and self.ctl.on else None if self.turn_hold else self.actor_run
        if owner:
            if boundary:
                owner.last = self.reading = None
            elif active >= FROZEN_EPS:
                owner.active += dt
        if boundary:
            delta = max(delta, BIG_CHANGE + 1e-6)
            self.coach_reply_can_act = False
            if self.frames and self.steps > 2:
                self.big_before = (self.frames[-1][0], self.frames[-1][1], el)   # the screen just before a scene change
        if started and started.get('start') == obs.frame:
            started['pictured'],started['view'] = el,self.fbox
            if self.play_mode=='live' and started['source']=='Actor' and started['commit']:
                started['trial_start'] = small
        self.frames.append((el, obs.image))
        if not boundary and delta > BIG_CHANGE:
            delta = 0.0  # returned to the pre-flash view
        held = ran['cmd'] if ran is not None and el - ran['t'] < 2.0 else None
        self._observe_controller(frame, el, held, delta > BIG_CHANGE, reduced if predicted_box==self.fbox else None)
        if self.play_mode=='live' and self.pending_plan:
            self.convo.latest = el,obs.image,self.fbox,tuple(self.ctl_samples),tuple(self.evidence)
        self.steps += 1

        if not MANAGER.ready():   # model server still loading or restarting: cheap probes, no model
            self.mode = 'no-model'
            return Action('skip'), 0.0

        if self.play_mode is None:
            grid,self.board_cache = _board(frame,self.fbox,self.board_cache,self.desc)
            brief = self._brief(info)
            if grid:
                brief += f'\nDetected {len(grid[0])-1} columns x {len(grid[1])-1} rows.'
            try:
                choice = MANAGER.generate(OPENING,[self._view(frame, coach=True)],brief,'',8,'line')
            except Exception:
                return Action('skip'), 0.
            answer = re.match(r'(?i)\W*(menu|turns|live)\b',choice)
            tag = answer[1].lower() if answer else ('turns' if grid else 'menu')
            if tag!='menu':
                self.play_mode = tag
                self.play_start = el
                self.big_before = None
                self.log.clear()
            if tag=='turns':
                self.turn_hold,self.turn_t,self.turn_until = True,el,el
                self._request_coach(info,el,refused,frame)
                self.mode = 'turn-wait'
                return Action('skip'),0.
            if tag=='menu':
                return self._actor_step(frame,info,el,refused,skey,W,H)

        if self.turn_hold or (self.ctl and self.ctl.on):
            self.frozen = 0  # Only count consecutive Actor decision windows.
        since = None if self.plan_t is None else el - self.plan_t
        need_plan = (since is None or since >= (self.ctl.run.period if self.ctl is not None and self.ctl.on
                                               else T('PLAN_EVERY_S'))
                     or (self.frozen >= 3 and since >= T('PLAN_MIN_GAP_S'))
                     or (delta > BIG_CHANGE and since >= T('PLAN_MIN_GAP_S'))
                     or (self._looping() and since >= T('PLAN_MIN_GAP_S')))

        if self.pending_plan is not None:
            fut, fut_epoch = self.pending_plan
            if fut.done():
                try:
                    advice = fut.result()
                except Exception as e:
                    print('coach error:', repr(e)[:200])
                    advice = ''
                self.pending_plan = None
                if fut_epoch == self.game_epoch and advice and (not self.coach_reply_can_act or
                        self.plan_t is None or el - self.plan_t > self.convo.lifetime
                        or (self.convo.deadline is not None and time.monotonic() >= self.convo.deadline)):
                    self.ignored = 'Previous reply ignored after scene change or timeout. No code or ACT from it ran.'
                elif fut_epoch == self.game_epoch and advice:
                    if self.convo.deep and self.turn_hold:
                        self.turn_t = el
                    self._read_advice(advice, self.plan_t, allow_actions=self.coach_reply_can_act)
                    if self.coach_reply_can_act and self.ctl is not None and self.ctl.on:
                        self.ctl.feedback_from = (el, self.ctl.n)
        if self.search_plan is not None:
            fast = (self.search_plan.policy or self.search_plan.screen) and self.search_plan.entry
            if fast and (self.search_plan.entry['change'] is None or
                         getattr(obs,'program_left_s',0) or any((getattr(obs,'held',None) or {}).get(k) for k in ('keys','buttons'))) and el < self.turn_t + TURN_SETTLE_MAX_S:
                self.mode = 'turn-wait'
                return Action('skip'), 0.0
            early_grid = None
            if not fast and self.turn_until is not None and (el < self.turn_until or
                    (self.turn_still < 3 and el < self.turn_until + TURN_SETTLE_MAX_S)):
                early_grid = self._early_grid(frame, el, obs, receipt)
                if early_grid is None:
                    self.mode = 'turn-wait'
                    return Action('skip'), 0.0
            if self._check_search(frame, el, obs, receipt, tick_deadline, early_grid):
                self.mode = 'turn-wait'
                return Action('skip'), 0.0
        if not self.search_plan and self.convo.worker is not None:
            self.convo.worker.close()
            self.convo.worker = None
        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            # turns: ask again once the coach's move has played and the screen has settled
            need_plan = (self.turn_ops is None and self.turn_until is not None and el >= self.turn_until
                         and (self.turn_still >= 3 or el >= self.turn_until + TURN_SETTLE_MAX_S))
        if self.ctl is not None and self.ctl.on:
            observed_from, calls_at_reply = self.ctl.feedback_from
            # A plan made at the old cadence can still be due on the same frame as a new controller.
            if el - observed_from < self.ctl.run.period or self.ctl.n <= calls_at_reply:
                need_plan = False
            if self.ctl.blind() and not self.ctl.blind(31):
                need_plan = True
        if self.play_mode=='live' and self.plan_t is None:
            age = el-self.play_start
            need_plan = (age>=10 or (boundary and age>=3)) and bool(self.evidence)
        if self.ctl and self.ctl.on and self.ctl.quiet==CTL_STILL:
            self.ctl_note = 'No new input or visible progress for four seconds. Check whether waiting helps.'
            need_plan = True
        if self.trial_after is not None:
            # A pending response and an Actor request carrying the plan are different clocks.
            need_plan = ((self.plan_sent is not None and el-self.plan_sent >= 6 and len(self.evidence)>=2)
                         or el-self.trial_after >= 10)
        if need_plan or self.ctl_handoff:
            self._request_coach(info, el, refused, frame)

        # The coach's controller plays every grid point between model replies (variant C).
        if self.ctl is not None and self.ctl.on:
            res = self._ctl_step(frame, el, delta, refused, W, H, skey)
            if res is not None:
                return res
            # The controller stopped on this tick. A busy coach gets the reason at its next free slot.
            self._request_coach(info, el, refused, frame)

        # Turns mode: the coach's move is the only input until its next reply.
        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            waiting_search = (self.pending_plan and self.convo.board_actions and self.coach_reply_can_act
                              and el-self.plan_t <= self.convo.lifetime
                              and time.monotonic() < self.convo.deadline)
            if not waiting_search and not self.search_plan and el - self.turn_t > COACH_STALE_S + 15.0:
                self.turn_before = self.turn_window = None
                if self.turn_ops:
                    self.unsent = "Not sent (timeout): " + fmt_program(self.turn_ops)
                self.turn_t, self.turn_until, self.turn_ops = el, el, None
            elif self.turn_ops:
                first = self.turn_until is None
                reason = ''
                if not first and self.search_plan is None:
                    held = getattr(obs, 'held', None) or {}
                    if refused or receipt.get('dropped') or receipt.get('ok') is False:
                        reason = 'previous input refused or dropped'
                    elif (held.get('keys') or held.get('buttons') or getattr(obs, 'program_left_s', 0)
                          or el < self.turn_until - TURN_SETTLE_S or receipt.get('run_frame') == getattr(obs, 'frame', -1)):
                        self.mode = 'turn-wait'
                        return Action('skip'), 0.0
                    elif self.box != self.plan_box:
                        reason = 'viewport changed'
                    elif self.turn_reference and self.turn_ops[0]['op'] in ('click', 'clicks', 'drag'):
                        data, crop = self.turn_reference
                        before = Image.open(io.BytesIO(data)).convert('RGB')
                        if _target_vacated(before.crop(crop) if crop else before,
                                           frame.crop(self.fbox) if self.fbox else frame, self.turn_ops[0]['xy']):
                            if self.turn_still < 3 and el < self.turn_until + TURN_SETTLE_MAX_S:
                                self.mode = 'turn-wait'
                                return Action('skip'), 0.0
                            reason = 'next target appears to have disappeared'
                if self.search_plan is not None:
                    ops, rest = self.turn_ops[:1], self.turn_ops[1:] or None
                else:
                    ops, rest = _turn_batch(self.turn_ops, self.table, self.use_sequence)
                if reason or not ops:
                    self.unsent = 'Not sent (' + (reason or 'SDK limit') + '): ' + fmt_program(self.turn_ops)
                    self.turn_ops, self.turn_until = None, el
                    self.mode = 'turn-wait'
                    return Action('skip'), 0.0
                self.turn_ops = rest
                self.mode = 'turn'
                self.turn_moves += 1
                if first:
                    self.turn_before = self.frames[-1]
                self.turn_still = 0
                act = self._send(ops, W, H, el, skey)
                if self.search_plan is not None:
                    if act.tool=='skip' or self.next_entry is None:
                        if not self.search_plan.policy: self.search_report.append(self.search_plan.progress())
                        self.search_report.append('Stopped before submission: '+str(self.unsent or 'no action')+'. Not sent: '+fmt_program(ops+(rest or [])))
                        self.search_plan = self.turn_ops = None
                    else:
                        self.search_plan.sent += 1
                        self.search_plan.entry = self.next_entry
                        if self.search_plan.screen: self.search_plan.previous = obs.image
                        if not self.search_plan.policy and rest and self.search_plan.steps[0][1] is None:
                            self.search_plan.previous = obs.image
                    self.turn_t = el
                self.turn_until = (el if self.search_plan and self.search_plan.policy else
                                   el + self.lat_est + self.last_prog_s + TURN_SETTLE_S)
                return act, 0.0
            else:
                self.mode = 'turn-wait'
                return Action('skip'), 0.0

        # Let the timed part of the running program finish: a reply now would cut it (the model plans
        # "move, then jump"; without this only the first ~0.4 s of every program ever ran).
        if (self.run_entry is not None and el + self.lat_est < self.commit_until - 0.05
                and delta <= BIG_CHANGE and not refused):
            self.mode = 'commit'
            return Action('skip'), 0.0

        return self._actor_step(frame,info,el,refused,skey,W,H)

    def _actor_step(self,frame,info,el,refused,skey,W,H):
        self.frozen = self.frozen + 1 if self.win_active < FROZEN_EPS else 0
        self.win_active = 0.0

        if (self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0 and not self.turn_hold
                and self.convo.guide != 'manual'
                and not self.plan_grid and not (self.board_cache and self.board_cache[2]) and (el <= 4 or coach_reads_menu(self.notes))):
            self.mode = 'unstick'
            text = UNSTICK[self.unstick_i % len(UNSTICK)]
            self.unstick_i += 1
        else:
            self.mode = 'act'
            img = self._view(frame)
            try:
                text = MANAGER.generate(SYSTEM_ACT, [img], self._act_prompt(info, el, refused, skey), '',
                                        T('ACT_MAX_TOKENS'), 'line')
            except Exception as e:
                print('actor error:', repr(e)[:160])
                text = ''

        ops = parse_program(text)
        if self.mode == 'act' and not ops and self.frozen < 3:
            good = self._last_good()
            if good:
                ops, self.mode = good, 'repeat'   # no dead turn: keep playing what last moved the screen
        action = self._send(ops, W, H, el, skey)
        if self.mode == 'act' and self.actor_plan:
            if self.plan_sent is None and text:
                self.plan_sent = el
            if action.tool != 'skip':
                self.next_entry['plan_id'] = self.plan_id
        return action, T('ACT_SECONDS')

    def _send(self, ops, W, H, el, skey):
        turn = self.mode == 'turn'
        opening = False
        if self.opening_drag or self.skip_direction:
            for op in ops:
                if op['op'] != 'drag':
                    continue
                dx, dy = (u-x for u,x in zip(op['xy2'],op['xy']))
                direction = ('right' if dx>0 else 'left') if abs(dx)>abs(dy) else ('down' if dy>0 else 'up')
                if (dx or dy) and direction == self.opening_drag and not self.skip_direction:
                    opening = True
                    if len(ops)>1 or (turn and self.turn_ops):
                        self.unsent = 'Not sent: isolate potential skip gesture. '+fmt_program(ops+(self.turn_ops or []))
                        if turn: self.turn_ops = None
                        return Action('skip')
                if (dx or dy) and direction == self.skip_direction:
                    rest = self.turn_ops if turn and self.turn_ops else []
                    self.unsent = f'Not sent (controls: {direction} skips without credit): ' + fmt_program(ops+rest)
                    if turn:
                        self.turn_ops = None
                    self.last_prog_s = 0.
                    self.last_action = self.unsent
                    return Action('skip')
        comp = Compiler(W, H, self.table, self.pointer, self.plan_box if turn else self.box)
        if turn:
            self.turn_window = None
            for op in ops:
                if op['op'] == 'drag':
                    self.turn_window = np.s_[:, :]
                    break
                if op['op'] in ('click', 'clicks'):
                    x, y = comp.pix(op['xy'])
                    u, v = x * 96 // W, y * 54 // H
                    self.turn_window = np.s_[max(0, v-3):v+4, max(0, u-3):u+4]
        action = comp.compile(ops, self.use_sequence)
        tail = ops[comp.sent:]
        if tail:
            ops = ops[:comp.sent]
            if turn and self.turn_ops:
                tail += self.turn_ops
                self.turn_ops = None
            note = 'Not sent (SDK program boundary): ' + fmt_program(tail)
            if note not in (self.unsent or ''):
                self._missed(note)
        self.last_prog_s = comp.committed_ms / 1000.0
        self.pointer = (comp.px, comp.py)
        cmd = fmt_program(ops) or 'skip'
        self.last_action = f'[{self.mode}] {cmd}'
        entry = {'t': el, 'cmd': cmd, 'tool': action.tool, 'change': None, 'active': 0.0, 'key': skey if ops else None,
                 'ops': ops if self.mode in ('act', 'repeat') and ops else None,
                 'commit': min(comp.committed_ms / 1000.0, COMMIT_MAX_S) if action.tool == 'sequence' else 0.0}
        entry['source'] = ('Python' if self.search_plan is not None else 'Coach' if turn else
                           'Controller' if self.mode=='ctl' else 'Actor' if self.mode=='act' else self.mode)
        if entry['source'] == 'Controller' and self.ctl and action.tool != 'skip':
            entry['owner'] = self.ctl.owner
            if len(ops) > 1 and action.tool == 'sequence':
                entry['stages'] = tuple(bool(s.get('keys') or s.get('buttons')) for s in action.params['steps'])
            elif action.tool == 'sequence' and len(ops) == 1 and ops[0]['op'] == 'drag':
                entry['drag'] = True
            elif len(ops) == 1 and ops[0]['op'] in ('hold', 'tap', 'move', 'click'):
                if ops[0]['op']=='hold' and ops[0].get('ms'):
                    entry['hold_ms'] = ops[0]['ms']
        if turn and self.plan_grid:
            targets = []
            for op in ops:
                if op['op'] in ('click','clicks','drag'):
                    for xy in ([op['xy'],op['xy2']] if op['op']=='drag' else [op['xy']]):
                        cell = tuple(next((i for i,(l,r) in enumerate(zip(axis,axis[1:]))
                                           if l<=v/999<r),None) for axis,v in zip(self.plan_grid,xy))
                        targets.append('outside grid' if None in cell else str(cell))
            if targets:
                entry['target_cells'] = ' mapped to '+','.join(targets)
        if tail:
            entry['unsent'] = fmt_program(tail)
        self.log.append(entry)
        if (turn and ops and ops[0]['op'] in ('click', 'drag')
                and (len(ops) == 1 or (len(ops) == 2 and ops[1]['op'] == 'wait' and action.tool == 'sequence'))
                and action.tool in ('sequence', 'click', 'drag') and self.prev_small is not None):
            entry.update(board=self.prev_small, box=self.plan_box, tool=action.tool, target=ops[0]["xy"])
        if not turn:
            self.turn_experience.probes.clear()
        if turn and self.frames:
            if self.search_plan is None and self.plan_grid and not self.turn_experience.pending:
                self.ordinary_before = self.frames[-1][1], self.plan_grid, self.fbox
            if self.search_plan is None and len(ops)==1 and ops[0].get('hypothesis'):
                entry['hypothesis'] = ops[0]['hypothesis']
            self.turn_experience.sent(entry, self.frames[-1][1], self.plan_grid, self.fbox)
        self.next_entry = entry
        return action

    def _timeline(self, ran, started, obs, receipt, prog):
        """Use the SDK schedule, including shifts caused by the inherited input state."""
        self.macro_wait = False
        tick = getattr(obs, 'frame', None)
        if not self.ctl or not self.ctl.on:
            return
        if tick is None or receipt.get('dropped') or receipt.get('notice') or not getattr(obs, 'image', None):
            return
        if started and started.get('owner') == self.ctl.owner and started.get('ack') == 'accepted':
            start = receipt.get('frame')
            if start is None and prog:
                start = prog[0]['start_frame']
            if start == tick and prog and prog[0]['start_frame'] == start:
                started['start'] = start
                if started.get('hold_ms'): started['hold_until'] = prog[0]['end_frame']
                stages = started.get('stages')
                if stages and len(prog) <= len(stages):
                    # program starts at the currently held step. Earlier steps ran at this same boundary.
                    times = [start] * (len(stages)-len(prog)) + [p['start_frame'] for p in prog]
                    started['starts'] = [t for t, active in zip(times, stages) if active]
        if (ran and ran.get('owner')==self.ctl.owner and ran.get('start',tick)<tick<ran.get('hold_until',tick)
                and started and started.get('start')==tick and started.get('owner')==self.ctl.owner):
            released = (receipt.get('replaced') or {}).get('released',{})
            lost = list(released.get('keys',())) + list(released.get('buttons',()))
            if lost:
                n = tick-ran['start']
                self.ctl.cut = f"SDK f{tick}: {ran['cmd'][:60]} cut short by {started['cmd'][:60]}. {'+'.join(lost)} released after {n}f ({n*50}ms of {ran['hold_ms']}ms)."
        if (ran and ran.get('owner') == self.ctl.owner and ran.get('ack') == 'accepted'
                and ran.get('starts') and tick > ran['start']):
            n = sum(t < tick for t in ran['starts'])
            total = len(ran['starts'])
            tail = f"{total-n} not reached before replacement" if ran.get('replaced') and n<total else 'effects unverified'
            note = (f"SDK macro {ran['t']:.1f}s {ran['cmd'][:110]}: {n}/{total} "
                    f"key/button stages had time before frame {tick}; {tail}.")
            cuts = [line for line in self.macro_note.splitlines() if 'not reached before replacement' in line]
            self.macro_note = '\n'.join(cuts[-2:]+[note])
        item = self.run_entry
        if (item and item.get('owner') == self.ctl.owner and item.get('drag')
                and item.get('ack') == 'accepted' and item.get('start') is not None):
            self.macro_wait = any(p['buttons'] and p['end_frame'] > tick for p in prog)
        if item and item.get('owner') == self.ctl.owner and item.get('starts') and item.get('ack') == 'accepted':
            elapsed = (tick - item['start']) / 20
            self.macro_wait = (elapsed < item['commit'] or
                               (elapsed < COMMIT_MAX_S and tick < item['starts'][-1]))

    def _finish(self, e):
        """Remember low visible change only for acknowledged, uninterrupted Actor input."""
        if (e and e.get('ops') and e['key'] and e.get('ack') == 'accepted' and not e.get('replaced')
                and e['change'] is not None and e['active'] < FROZEN_EPS):
            self.noop.setdefault(e['key'], set()).add(e['cmd'])

    def _last_good(self):
        for e in reversed(list(self.log)[-5:]):
            if (e['ops'] and e.get('ack')=='accepted' and not e.get('replaced') and not e.get('unsent')
                    and e['change'] is not None and e['active'] >= FROZEN_EPS):
                return e['ops']
        return None

    def _inspect_target(self):
        """A native crop after a visually ineffective turn, anchored to the same action grid."""
        entry = self.log[-1] if self.log else {}
        if (not self.turn_hold or not entry.get('accepted') or not entry.get('target')
                or entry['box'] != self.box or entry['change'] is None
                or entry['active'] >= FROZEN_EPS):
            return None
        im = Image.open(io.BytesIO(self.frames[-1][1])).convert('RGB')
        if self.fbox:
            im = im.crop(self.fbox)
        w, h = im.size
        side = min(320, w, h)
        x, y = entry['target']
        left = max(0, min(w - side, round(x * (w - 1) / 999) - side // 2))
        top = max(0, min(h - side, round(y * (h - 1) / 999) - side // 2))
        bounds = (left, top, left + side, top + side)
        grid = tuple(round(999 * a / max(1, b - 1)) for a, b in
                     zip((left, top, left + side - 1, top + side - 1), (w, h, w, h)))
        return im.crop(bounds).resize((512, 512), Image.NEAREST), grid

    def _turn_attempts(self):
        # Compare thumbnails, as in Planner13. Similar thumbnails need not imply identical game state.
        tried = []
        for e in self.log:
            if ('board' in e and e.get('accepted') and not e.get('replaced') and e['box'] == self.plan_box and e['change'] is not None
                    and np.max(np.abs(e['board'] - self.prev_small)) < 32 / 255):
                tried.append(e['cmd'])
        if not tried:
            return ''
        counts = _collections.Counter(tried)
        return 'SDK accepted from similar-looking screens: ' + ' | '.join(
            f'{cmd} x{counts[cmd]}' for cmd in list(dict.fromkeys(reversed(tried)))[:3])

    # -- game-area crop --------------------------------------------------------------------------------
    def _update_crop(self, frame, W, H, crop=None):
        if not CROP or self.full:
            self.box = self.fbox = None
            return
        b = crop.result() if crop else content_box(frame)
        if b is None:                          # the game reaches the page edge: whole frame for this game
            self.full, self.box, self.fbox = True, None, None
            return
        u = self.union
        self.union = b if u is None else (min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3]))
        fw, fh = frame.size
        x0, y0, x1, y1 = self.union
        x0, y0 = max(0.0, x0 - CROP_MARGIN * fw), max(0.0, y0 - CROP_MARGIN * fh)
        x1, y1 = min(float(fw), x1 + CROP_MARGIN * fw), min(float(fh), y1 + CROP_MARGIN * fh)
        if (x1 - x0 < CROP_MIN_SIDE * fw or y1 - y0 < CROP_MIN_SIDE * fh
                or (x1 - x0) * (y1 - y0) > (1 - CROP_MIN_CUT) * fw * fh):
            self.box = self.fbox = None
            return
        self.fbox = tuple(int(round(v)) for v in (x0, y0, x1, y1))
        sx, sy = W / fw, H / fh
        self.box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))

    def _view(self, frame, *, coach=False):
        """What the model sees: the game area (or the whole frame), at least UPSCALE_TO px, grid on top."""
        im = frame.crop(self.fbox) if self.fbox else frame.copy()
        side = max(im.size)
        if side < UPSCALE_TO:
            k = min(3, -(-UPSCALE_TO // side))
            im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
        im.thumbnail((IMG_SIDE, IMG_SIDE))
        self.view_box = self.box
        return grid_overlay(im) if GRID_OVERLAY and not coach else im

    def _looping(self):
        if len(self.log) < 4:
            return False
        last = list(self.log)[-4:]
        same = len({e['cmd'] for e in last}) == 1
        changes = [e['change'] for e in last if e['change'] is not None]
        return same and bool(changes) and max(changes) < 0.02

    # -- prompts ---------------------------------------------------------------------------------------
    def _brief(self, info):
        parts = []
        for key in ('title', 'genre'):
            if info.get(key):
                parts.append(f'{key.capitalize()}: {info[key]}')
        parts.append(f"Brief: {info.get('description', '')}")
        parts.append(f"Controls: {info.get('controls', '')}")
        return '\n'.join(parts)

    def _log_text(self, n, receipts=False):
        rows = []
        for e in list(self.log)[-n:]:
            ch = 'not seen yet' if e['change'] is None else f"{100 * e['change']:.1f}%"
            if receipts:
                state = e.get('ack', 'pending') + (' then replaced' if e.get('replaced') else '')
                rows.append(f"  {e['t']:.2f}s {e.get('source','')} {e['cmd'][:90]}{e.get('target_cells','')} / {e['tool']} {state} "
                            f"frame={e.get('start')} observed change={ch}")
                continue
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> screen change while it ran: {ch}")
            if not receipts and e.get('unsent'):
                rows[-1] += '; not sent: ' + e['unsent'][:90]
        return '\n'.join(rows) if rows else '  (no player log yet; startup probes are separate)'

    def _warnings(self, refused, skey, measured=False):
        w = []
        if refused:
            w.append(f'The game refused your previous input: {refused}')
        if measured or self.turn_hold or (self.ctl and self.ctl.on):
            return '\n'.join(w)
        if self.frozen >= 3:
            w.append(f'Little visible change over {self.frozen} Actor decisions. Check progress or counters.')
        if self._looping():
            w.append('Same command 4 times with little visible change. Check its effect.')
        dead = sorted(self.noop.get(skey, ()))[:5]
        if dead:
            w.append('Previously little visible change here after: ' + ' | '.join(d[:60] for d in dead))
        return '\n'.join(w)

    def _time(self, info, el):
        rem = info.get('remaining_s')
        return f'Game time: {el:.0f} s played' + (f', {float(rem):.0f} s left.' if rem is not None else '.')

    def _act_prompt(self, info, el, refused, skey):
        text = [self._brief(info), self._time(info, el)]
        if self.actor_plan:
            text.append(f'NOTES from your coach:\n[P{self.plan_id}] Apply only when visible NOW.\n'+self.actor_plan)
        text.append('Recent inputs (oldest first):\n' + self._log_text(4))
        w = self._warnings(refused, skey)
        if w:
            text.append('WARNING: ' + w)
        text.append('The screenshot is NOW. Your commands:')
        return '\n'.join(text)

    def _request_coach(self, info, el, refused, frame=None):
        if self.pending_plan is None and BACKGROUND_COACH.available():
            remaining = info.get('remaining_s')
            left = (600-el if remaining is None else float(remaining)) - 2
            if (left-1)*(self.convo.rate or 105)*.8 < 512:
                return
            self.coach_reply_can_act = True
            self.pending_plan = (BACKGROUND_COACH.start(self._plan_request(info, el, refused, frame)), self.game_epoch)
            self.actor_advanced = False
            self.plan_t = el
            self.ignored = ''
            if self.ctl: self.ctl.cut = ''
            self.ctl_note = ''  # consume only after submitting the request
            self.ctl_handoff = None

    def _plan_request(self, info, el, refused, frame=None):
        started = time.monotonic()
        self.request_run = self.ctl.run if self.ctl and self.ctl.on else None if self.turn_hold else self.actor_run
        self.convo.intro = self.play_mode=='live' and not self.plan_id
        imgs = self._plan_images(el, frame)
        self.convo.latest = None
        self.convo.crops.clear()
        now = imgs[-1][1]
        self.plan_box = self.view_box
        self.turn_reference = self.frames[-1][1], self.fbox
        text = ([] if self.convo.turns else [self._brief(info)]) + [self._time(info, el)]
        if self.convo.turns:
            pass                  # the conversation holds the coach's earlier replies
        elif self.journal:
            text.append(self._journal_text(el))
        elif self.notes:
            text.append('Your previous notes:\n' + self.notes)
        turns = self.play_mode == 'turns'
        if not turns and self.evidence:
            text.append(_observations(self.evidence, self.plan_t) or 'No newly observed input.')
        if self.convo.intro:
            text.append('First review. Identify the player, controls and visible score, death or restart clues. Distinguish observations from guesses. Choose one useful test during normal play.')
        elif self.trial_after is not None:
            delivery = f'first Actor request at {self.plan_sent:.2f}s' if self.plan_sent is not None else 'no confirmed Actor reply'
            text.append(f'P{self.plan_id} issued at {self.trial_after:.2f}s, {delivery}. '
                        f'{len(self.evidence)} accepted inputs observed. Check what the Actor actually tried before judging the prediction.')
            text.append('Tested guidance:\n'+self.actor_plan+'\nCompare expected vs observed. Keep what worked, change what failed. If untried, say so.')
            self.trial_after = None
        if not turns and not (self.ctl and self.ctl.on):
            text.append('The Actor reads PLAN and a short LEARNED. Write one actionable line: visible cue, exact input, expected result, when to stop or adjust.')
        if self.convo.samples:
            text.append('Python trial_rgb(i,x,y) samples Trial image i (0..999). history() lists input events. observe(event_id) requests its before/after pair.')
        else:
            text.append('Recent inputs (oldest first):\n' + self._log_text(8, receipts=True))
        if self.ignored:
            text.append(self.ignored)
        if self.plan_t is not None and not any(e['t'] >= self.plan_t for e in self.log):
            text.append('No new program submitted since last request. Earlier outcomes are history, not new events.')
        if self.probe_feedback:
            text.append(self.probe_feedback)
        if self.turn_hold and self.turn_experience.contrasts:
            text.append('Past observations, not rules (lost may mean occlusion). Compare predicted and actual endpoints, including unchanged positions. Test a different explanation before reusing a route.\n'
                        + '\n'.join(self.turn_experience.contrasts))
        w = self._warnings(refused, _screen_key(self.prev_small), bool(self.probe_feedback))
        if w:
            text.append('WARNING: ' + w)
        if turns:
            text.append(f'{self.turn_moves} moves. Check what actually ran before choosing the next move.')
            history = self._turn_attempts()
            if self.turn_evidence:
                text.append(self.turn_evidence)
            if history:
                text.append(history)
        if self.unsent:
            text.append(self.unsent)
            self.unsent = None
        if self.convo.tool_error:
            text.append(self.convo.tool_error)
            self.convo.tool_error = ''
        if self.search_report:
            text.append('Python execution (check your predictions and repair the model):\n' +
                        '\n'.join(self.search_report))
            self.search_report = []
        brief = '' if turns else self._ctl_brief(el)
        if brief:
            text.append(brief)
        if self.ctl_handoff and not turns:
            stopped_at, calls, reason, failed_src = self.ctl_handoff
            if reason not in brief:
                text.append(f'Controller stopped at {stopped_at:.1f}s after {calls} calls: {reason}')
            if failed_src:
                text.append('Failed controller at this stop (not the current status above):\n' + failed_src)
        bb, self.big_before = self.big_before, None
        since = self.plan_t if self.plan_t is not None else -1
        action = self.turn_before[0] if self.turn_hold and self.turn_before else None
        if bb and bb[2] > since and self.plan_t is not None:
            imgs = [(bb[0], self._view(Image.open(io.BytesIO(bb[1])).convert('RGB'), coach=True)), imgs[-1]]
            text.append(f'Scene changed after {bb[0]:.2f}s. Use NOW for actions.')
        else:
            ages = ', '.join(f'{el-t:.1f} s ago' for t, _ in imgs[:-1])
            diff = self._diff_image(imgs[-2][1], imgs[-1][1]) if turns and len(imgs) >= 2 else None
            text.append(f'Screenshots: {ages + ", " if ages else ""}NOW (last).')
            if diff is not None:
                text[-1] = text[-1].replace('NOW (last).', 'NOW, then CHANGES (changed pixels in color).')
                if self.turn_hold:
                    text.append(change_report(imgs[-2][1], imgs[-1][1]))
                diff.info['event_label'] = 'CHANGES only, not a scene'
                imgs.append((el, diff))
        detail = self._inspect_target() if turns else None
        if detail is not None:
            zoom, bounds = detail
            text[-1] = text[-1].replace("NOW (last)", "NOW")
            text.append(f'Extra detail of NOW near last input, bounds x1,y1,x2,y2={bounds}. '
                        'Use the full NOW grid for all actions.')
            zoom.info['event_label'] = 'NOW detail, not action coordinates'
            imgs.append((el, zoom))
        if turns and self.turn_experience.panel is not None:
            text = [s.replace('NOW (last).','NOW.') for s in text]
            text.append('Last image: changed margins only, timestamped BEFORE above AFTER for each input. '
                        'Compare visible counters with the same input and nearby lost/new marks. Ignore unrelated animation.')
            self.turn_experience.panel.info['event_label'] = 'Counters: before above after, paired by time'
            imgs.append((el,self.turn_experience.panel))
        for t, im in imgs:
            im.info.setdefault('event_label', f'{"NOW" if im is now else "History"} at {t:.2f}s')
        text = '\n'.join(text)
        controls = str(info.get('controls', ''))
        skip = re.search(r'\b(?:drag|swipe) (left|right|up|down) to skip\b[^.]*'
                         r'\b(?:do not count|no points|no credit)\b', controls, re.I)
        self.opening_drag = skip[1].lower() if skip else None
        self.skip_direction = self.opening_drag if self.plan_grid else None
        if turns and skip and not self.plan_grid:
            text += ('\nA navigation gesture can skip without credit. Check NOW. For a static page '
                     'use MODE: turns and only one explicitly requested gesture. Wait through transitions.')
        if self.plan_grid and turns:
            xs, ys = self.plan_grid
            _board_overlay(now, xs, ys)
            text += (f'\nGRID {len(xs)-1}x{len(ys)-1} on NOW: yellow labels col,row from 0. '
                     'For turns board targets write ACT: cell c r. Never use click with cell indices. click X Y uses 0..999 screen units.')
            # Opening gestures may have a different meaning before a board is visible.
            if skip:
                text += (f'\nControls: do not drag {self.skip_direction} to skip. Skips earn no credit. '
                         'After solving, wait for automatic advance before any navigation.')
            if self.turn_hold:
                text += (' Compare the last prediction with observed changes. Correct LEARNED from actual inputs, '
                         'keep useful prefixes and recheck what moves together before chaining.')
        c = self.convo
        c.coding = bool(turns and self.plan_grid)
        c.probe_board = None
        c.repeat_allowed = c.coding
        if c.coding:
            c.snapshot = (*c.snapshot[:3], self.plan_grid)
        # Open the long budget after a probe, never on the opening live grid
        # or during controller ownership. The output type is unknown before decoding.
        c.deep = bool(c.coding and (c.programming or c.reader.pending or any(a is not None for a in c.reader.moves)))
        rem = info.get('remaining_s')
        c.remaining = max(0., min(600.-el, float(rem)) if rem is not None else 600.-el)
        c.lifetime = min(c.remaining-2, 270 if c.intro else SEARCH_LIFETIME if c.deep else COACH_STALE_S)
        c.deadline = started+c.lifetime
        if c.coding:
            xs,ys = self.plan_grid
            if (len(xs)-1)*(len(ys)-1)<=144:
                data,crop = self.turn_reference
                def view(buf):
                    raw = Image.open(io.BytesIO(buf)).convert('RGB')
                    return raw.crop(crop) if crop else raw
                c.reader.ingest(view,crop,self.plan_grid)
                board = c.probe_board = c.reader.read(view(data),self.plan_grid)
                if board:
                    text += '\nNOW visual IDs (rows top down; match to image):\n' + '\n'.join(
                        ' '.join(map(str,r)) for r in board)
                    matches = [f"{i}~{v['shape']}+{v['rotation']}" for i,v in c.reader.describe(board).items()
                               if i!=v['shape']]
                    if matches:
                        text += '\nPossible same shape (ID~other+clockwise degrees): '+', '.join(matches[:12])
        if c.deep and c.reader.comparison:
            text += '\n'+c.reader.comparison
            c.reader.comparison = ''
        if c.deep:
            text += ('\nUse the extra budget only for reusable code or hard search. '
                     'For simple probes or known moves act promptly. Test learned rules on history before play.')
        track = 'board' if c.coding else 'manual' if turns else 'live'
        guide = ('Python on NOW: rgb(x,y), s.pixel(x,y), s.find(rgb,tol), s.moving(), diff_regions(). '
                 'Finish with a PLAN for the Actor. You will see the results next turn.'
                 if c.intro else _mode_guide(track))
        if turns and c.helpers:
            text += '\nReusable: ' + _signatures(c.helpers)
        c.recovery_head = self._brief(info)+'\n'+guide+'\n'
        trims = c.trims
        self._convo_trim(info, el, imgs, text+'\n'+guide)
        if self.ctl and self.ctl.on and c.trims != trims:
            text += '\nCurrent controller:\n'+self.ctl.src
        if c.guide != track or c.trims != trims or not c.messages or (track=='live' and not c.intro and not c.controller_guide):
            text += '\n'+guide
            c.guide = track
            c.controller_guide = track=='live' and not c.intro
        return (SYSTEM_PLAN + ('\nTURNS: each move is yours.' if turns else '\nLIVE: the Actor plays while you reason.'), [im for _, im in imgs], text, 'SCREEN:', T('PLAN_MAX_TOKENS'), 'plan',
                None, self.convo)

    def _stale_target(self, xy):
        data, crop = self.turn_reference
        before = Image.open(io.BytesIO(data)).convert('RGB')
        now = Image.open(io.BytesIO(self.frames[-1][1])).convert('RGB')
        if crop:
            before = before.crop(crop)
        if self.fbox:
            now = now.crop(self.fbox)
        if np.abs(_small(before) - _small(now)).mean() < 2 * TURN_LIVE_EPS:
            return False
        # Ignore a cursor or distant animation. Compare the same normalized patch.
        def patch(im):
            x, y = (round(v*(n-1)/999) for v,n in zip(xy,im.size))
            r = max(1, min(im.size)//24)
            area = max(0,x-r), max(0,y-r), min(im.width,x+r+1), min(im.height,y+r+1)
            return np.asarray(im.crop(area).resize((32,32)), np.int16)
        return (np.abs(patch(before)-patch(now)).max(-1) > CTL_TOL).mean() > .5

    def _turn_advice(self, fields):
        """MODE: turns -> the coach's ACT is the only input until its next reply (turn-based games)."""
        mode = fields.get('MODE','').strip()
        turns = _turn_mode(mode)
        act = fields.get('ACT', '')
        if ((turns or (not mode and self.convo.guide in ('board','manual')))
                and re.fullmatch(r'Arrow(?:Left|Right|Up|Down)', act.strip(), re.I)):
            act = 'tap '+act.strip()
            fields = dict(fields, ACT=act)
        if re.search(r'\bcell\b', act, re.I):
            try:
                act = _map_cells(act, self.plan_grid)
            except ValueError as exc:
                self.unsent = f'Not sent ({exc}): {act}'
                act = ''
        ops = parse_program('ACT: ' + act) if act else []
        busy = self.ctl is not None and self.ctl.on



        mouse = any(o.get('op') in ('click', 'clicks', 'drag') or (o.get('op') == 'hold' and o.get('buttons'))
                    for o in ops)
        # A single key probe also works on a detected board.
        waiting = (self.turn_hold or (busy and turns)) and ops and all(o['op'] == 'wait' for o in ops)
        single = (self.turn_hold and len(ops) == 1 and ops[0]['op'] == 'tap' and ops[0]['n'] == 1
                  and re.fullmatch(r'tap\s+(?:[^\s;|]+|[;|])(?:\s+1)?', _command_line(fields['ACT']), re.I))
        if (self.turn_hold and fields.get('_passive') and turns
                and [o['op'] for o in ops] == ['wait', 'tap'] and ops[1]['n'] == 1):
            canonical = fmt_program(ops).lower()
            single = _command_line(fields['ACT']).lower() in (canonical, canonical + ' 1')
        keyboard = (self.convo.coding or self.convo.guide is not None) and len(ops)==1 and ops[0]['op']=='tap' and ops[0]['n']==1
        # A bare single-key probe inherits an already established turns session.
        if (single and 'MODE' not in fields and fields.get('_passive') and not busy
                and self.convo.guide in ('board','manual')):
            turns = True
        valid = mouse or waiting or single or keyboard
        # Yield only when a real turn is ready. A malformed ACT cannot evict working code.
        if busy and turns and fields.get("_passive"):
            self._ctl_stop('coach switched to turns', self.last_elapsed)
            self.turn_t = self.last_elapsed
            busy = False
        if not busy and (turns and not valid or not mode and self.convo.guide in ('board','manual')):
            self.turn_hold = True
            self.convo.tool_error = 'No valid ACT; nothing sent. Give one valid ACT or use python.'
            self.turn_ops, self.turn_until, self.turn_t = None, self.last_elapsed, self.last_elapsed
            return
        if turns and valid and not busy:
            self.turn_hold, self.turn_ops, self.turn_until = True, ops, None
            if keyboard and fields.get('PLAN'):
                ops[0]['hypothesis'] = fields['PLAN'][:160]
            if mouse or keyboard:
                self.turn_t = self.last_elapsed
        else:
            self.turn_hold, self.turn_ops, self.turn_until = False, None, None
            self.turn_before = self.turn_window = None

    def _convo_trim(self, info, el, imgs, text):
        """Use actual history usage and reserve for new visual tokens, reasoning and continuation."""
        c = self.convo
        visual = sum(((im.width + 27) // 28) * ((im.height + 27) // 28) for _, im in imgs)
        reserve = visual + len(text.encode()) // 2 + 4096 + int(T('PLAN_MAX_TOKENS'))
        if c.deep:
            reserve += SEARCH_TOKENS - 2800 + 4400
        if c.coding:
            reserve += 2200 + (4800 if c.repeat_allowed and not c.deep else 2800) - 2*int(T("PLAN_MAX_TOKENS"))
        if c.snapshot:
            reserve += 2048 + int(T('PLAN_MAX_TOKENS'))
        if not c.messages or c.tokens + reserve < CONVO_WINDOW:
            return
        keep = n = 0
        for cost in reversed(c.pair_tokens):
            if keep and keep + cost > CONVO_KEEP_TOKENS:
                break
            keep += cost
            n += 1
        kept = [json.loads(json.dumps(m)) for m in c.messages[-2 * n:]]
        c.pair_tokens = c.pair_tokens[-n:]
        head = (self._brief(info) + '\n' + self._journal_text(el) + '\n(The earlier turns of this game were '
                'dropped to save memory; the replies listed above are yours from them.)\n\n')
        first = kept[0]
        if isinstance(first['content'], list):
            for p in reversed(first['content']):
                if p.get('type') == 'text':
                    p['text'] = head + p['text']
                    break
        else:
            first['content'] = head + str(first['content'])
        c.messages, c.tokens = kept, 0
        c.trims += 1
        COACH_STATS['trims'] += 1

    def _diff_image(self, prev, cur):
        """Changed pixels in colour on dark grey; None when (almost) nothing changed or sizes differ."""
        try:
            a = np.asarray(prev.convert('RGB'), dtype=np.int16)
            b = np.asarray(cur.convert('RGB'), dtype=np.int16)
            if a.shape != b.shape:
                return None
            mask = np.abs(a - b).max(axis=2) > DIFF_EPS
            if mask.mean() < DIFF_MIN_SHARE:
                return None
            out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12).astype(np.uint8)
            out[mask] = b[mask].astype(np.uint8)
            return Image.fromarray(out)
        except Exception as e:
            print('diff image error:', repr(e)[:120])
            return None

    def _journal_text(self, el):
        """The coach's memory of this game: its last replies, oldest first, with their age."""
        rows = []
        for t, f in self.journal:
            parts = [f'{k}: {f[k]}' for k in ('SCREEN', 'LEARNED', 'PLAN', 'MODE', 'ACT') if f.get(k)]
            rows.append(f'[{max(0.0, el - t):.0f} s ago] ' + ' | '.join(parts))
        while len(rows) > 1 and sum(len(r) + 1 for r in rows) > JOURNAL_MAX_CHARS:
            rows.pop(0)
        return ('Your replies so far in this game (oldest first; this is your memory of the game: build on '
                'what you established, and change it where the screenshots now contradict it):\n' + '\n'.join(rows))

    def _early_grid(self, frame, el, obs, receipt):
        """A queued path may advance only after two matching observations on released input."""
        plan = self.search_plan
        e = plan.entry
        if plan.policy or not e or not self.turn_ops or plan.index+1 >= len(plan.steps):
            return
        expected = plan.steps[plan.index][1]
        last = e.pop('preview_match', None)
        held = getattr(obs, 'held', None) or {}
        if (expected is None or expected == plan.start or frame.size != plan.size
                or el-self.turn_t < .399 or e.get('ack')!='accepted' or e.get('replaced')
                or e.get('accepted') is False or e.get('change') is None or receipt.get('dropped')
                or held.get('keys') or held.get('buttons') or getattr(obs,'program_left_s',0)):
            return
        crop = self.turn_reference[1]
        grid = self.plan_grid
        if not isinstance(grid,_GutterGrid) or not grid.visible(frame):
            grid,_ = _board(frame,crop,None,self.desc)
        if not grid or type(grid) is not type(self.plan_grid) or any(
                len(a)!=len(b) or max(abs(x-y) for x,y in zip(a,b))>.01
                for a,b in zip(grid,self.plan_grid)):
            return
        # A provisional observation must not allocate IDs in the live reader.
        trial = BoardReader()
        trial.shape = self.convo.reader.shape
        trial.previous_cells = self.convo.reader.previous_cells
        trial.tiles = self.convo.reader.tiles.copy()
        if trial.read(frame.crop(crop) if crop else frame,grid) != expected or len(trial.tiles)!=len(self.convo.reader.tiles):
            return
        e['preview_match'] = el
        if self.turn_still and last is not None and 0 < el-last <= .201:
            return grid

    def _screen_step(self, plan, frame, obs, el, crop):
        # None waits. A nonempty reason stops. An empty string accepts the next step.
        if self.fbox != crop: return 'viewport changed'
        now = frame.crop(crop) if crop else frame
        if plan.entry:
            if self.turn_still<2:
                return None if el-self.turn_t<TURN_SETTLE_MAX_S else 'screen still moving'
            if plan.pending is None:
                old = Image.open(io.BytesIO(plan.previous)).convert('RGB')
                old = old.crop(crop) if crop else old
                change = float(np.abs(_small(now)-_small(old)).mean())
                local = 0
                for xy in (plan.steps[plan.index][0].get(k) for k in ('xy','xy2')):
                    if xy:
                        x,y = (round(p*(n-1)/999) for p,n in zip(xy,now.size))
                        box = x-24,y-24,x+24,y+24
                        local = max(local,np.abs(np.asarray(now.crop(box),float)-np.asarray(old.crop(box))).mean())
                plan.idle = plan.idle+1 if change<FROZEN_EPS and local<1 else 0
                self.search_report.append(f'{plan.entry["cmd"]}: screen change {change:.2%}')
                self.search_report = self.search_report[-12:]
                plan.index += 1
                if plan.idle >= 2: return 'no visible change'
                if plan.policy:
                    import copy
                    state = copy.copy(self.convo)
                    state.snapshot = obs.image,plan.previous,crop,self.plan_grid
                    if self.plan_grid:
                        board = state.reader.read(now,self.plan_grid)
                        if not board: return 'visual IDs unavailable'
                        state.reader.record(plan.entry['cmd'],plan.start,board,self.plan_grid)
                        plan.start = board
                    plan.pending = BACKGROUND_COACH.pool.submit(_compute,state,
                        'TOOL: python\nrepeat('+plan.policy+')',plan.start or [],plan.memory,now)
                    plan.previous = obs.image
                    return None
            if plan.pending:
                try: proposal = plan.pending.result()
                except Exception as exc: return str(exc)[:220]
                finally: plan.pending = None
                if not isinstance(proposal,_GridPlan) or proposal.policy!=plan.policy or not proposal.screen:
                    return str(proposal)[:300]
                if plan.previous!=obs.image and np.abs(_small(Image.open(io.BytesIO(plan.previous)))-_small(frame)).mean()>FROZEN_EPS:
                    return 'screen changed during repeat'
                plan.steps,plan.memory,plan.index = proposal.steps,proposal.memory,0
                self.turn_ops = plan.batch()
            elif not self.turn_ops and plan.index<len(plan.steps):
                self.turn_ops = plan.batch()
        if self.turn_ops and self.turn_ops[0]['op'] in ('click','drag'):
            ref = Image.open(io.BytesIO(self.turn_reference[0] if not plan.policy else plan.previous)).convert('RGB')
            if _target_vacated(ref.crop(crop) if crop else ref,now,self.turn_ops[0]['xy']):
                return 'target changed'
        return ''

    def _check_search(self, frame, el, obs, receipt, tick_deadline=0, early_grid=None):
        plan = self.search_plan
        if plan.policy and self.convo.worker is None and sys.platform.startswith('linux') and hasattr(os,'memfd_create'):
            self.convo.worker = _RepeatWorker()
        reason = ''
        e = plan.entry
        held = getattr(obs,'held',None) or {}
        crop = self.turn_reference[1]
        remaining = (getattr(obs,'info',None) or {}).get('remaining_s')
        if el>=598 or remaining is not None and float(remaining)<=2:
            reason = 'game budget exhausted'
        elif plan.policy and self.ctl and self.ctl.on:
            reason = 'live controller took control'
        elif receipt.get('dropped') or (e and receipt.get('ok') is False):
            reason = 'SDK refused or dropped input'
        elif plan.policy and plan.pending is not None and not plan.pending.done():
            return True
        elif frame.size != plan.size or (not plan.policy and len(plan.steps)>1
                and plan.steps[0][1] is None and self.fbox != crop):
            reason = 'viewport changed'
        elif e and (e.get('ack')!='accepted' or e.get('replaced') or e['change'] is None
                    or receipt.get('dropped') or e.get('accepted') is False):
            reason = 'unverified SDK execution: '+str(e.get('ack'))
        elif held.get('keys') or held.get('buttons') or getattr(obs,'program_left_s',0):
            # Let a preceding program finish before validating the first board.
            if not e and el < self.turn_t + TURN_SETTLE_MAX_S:
                return True
            reason = 'previous input still active'
        elif plan.screen:
            reason = self._screen_step(plan,frame,obs,el,crop)
            if reason is None: return True
        elif e and plan.policy and plan.pending is None and not e.get('sampled'):
            # Key release may precede the final animation frame. Observe once before computing.
            e['sampled'] = True
            return True
        elif e and self.turn_still < 3 and not plan.policy and early_grid is None:
            reason = 'board still moving'
        else:
            # The ordinary crop can grow by a few pixels. Recheck the physical
            # grid in the original viewport used to compile the whole plan.
            grid = early_grid or self.plan_grid
            if early_grid is None and not (plan.policy and isinstance(grid,_GutterGrid) and grid.visible(frame)):
                grid,_ = _board(frame,crop,self.board_cache,self.desc)
            # During a slide the tiles can briefly cover the gutters. Never
            # act on the cached matrix; wait for a readable current frame.
            if not grid and el < (self.turn_until if e else self.turn_t) + TURN_SETTLE_MAX_S:
                return True
            if not grid or any(len(a)!=len(b) or max(abs(x-y) for x,y in zip(a,b))>.01
                               for a,b in zip(grid,self.plan_grid)):
                reason = 'grid changed or lost'
            else:
                known = len(self.convo.reader.tiles)
                current = frame.crop(crop) if crop else frame
                cur = self.convo.reader.read(current, self.plan_grid if plan.policy else grid)
                if cur is None:
                    reason = 'visual ID budget exhausted'
                elif not e:
                    if plan.policy and plan.pending is not None:
                        try:
                            proposal = plan.pending.result()
                        except Exception as exc:
                            proposal = 'Policy error: '+str(exc)[:160]
                        plan.pending = None
                        if (isinstance(proposal,_GridPlan) and proposal.policy==plan.policy
                                and proposal.start==cur):
                            plan.start, plan.steps, plan.memory = cur, proposal.steps, proposal.memory
                            plan.options = proposal.options
                            self.turn_ops = [plan.steps[0][0]]
                            self.search_report.append('Recomputed first action on current board.')
                        else:
                            reason = 'unstable first board or policy stopped: '+str(proposal)[:160]
                    elif cur != plan.start and plan.policy:
                        import copy
                        state = copy.copy(self.convo)
                        state.snapshot = (obs.image,plan.previous,crop,self.plan_grid)
                        plan.previous = obs.image
                        plan.pending = BACKGROUND_COACH.pool.submit(
                            _compute,state,'TOOL: python\nrepeat('+plan.policy+')',cur)
                        return True
                    elif cur != plan.start:
                        # Idle animation may cycle back. Never accept a mismatched start.
                        if plan.index==0 and el-self.turn_t < 1.0:
                            return True
                        reason = 'board changed while computing'
                else:
                    # A released key on a still board can report a no-op without waiting for Coach.
                    settled_key = e.get('tool')=='press_key' and self.turn_still>=2 and el-self.turn_t>=.599
                    if plan.policy and cur == plan.start and not settled_key and el < self.turn_t + TURN_SETTLE_MAX_S:
                        return True
                    expected = plan.steps[plan.index][1]
                    diff = [(x,y,a,b) for y,row in enumerate(cur)
                            for x,b in enumerate(row) if (a:=plan.start[y][x])!=b]
                    if not diff and (not plan.policy or expected is not None):
                        reason = 'no visible tile change'
                    elif expected is not None and cur!=expected:
                        mismatch = [(x,y,expected[y][x],b) for y,row in enumerate(cur)
                                    for x,b in enumerate(row) if b!=expected[y][x]]
                        reason = 'mismatch (col,row,predicted,seen) '+str(mismatch[:5])
                    ranked_retry = not diff and plan.policy and plan.options is not None and not reason
                    if (plan.policy and not reason and plan.pending and cur!=plan.observed
                            and not plan.pending.cancelled() and not plan.pending.exception()
                            and expected is None and self.turn_still>=2):
                        # Ignore only observed, reversible idle flips outside the proposed contact.
                        proposal = plan.pending.result()
                        if isinstance(proposal,_GridPlan) and _idle_only(plan,cur,proposal,grid):
                            plan.observed = cur
                    if plan.policy and not reason and not ranked_retry and (plan.pending is None or cur!=plan.observed):
                        # A late cascade invalidates the unsent decision. Retry once on fresh pixels.
                        if plan.pending is not None and plan.retried:
                            reason = 'board kept changing during calculation'
                        else:
                            import copy
                            plan.retried = plan.pending is not None
                            plan.first_read = plan.observed if plan.retried else None
                            plan.observed = cur
                            # Never commit a provisional outcome to history until rechecked.
                            state = copy.copy(self.convo)
                            state.reader = copy.copy(self.convo.reader)
                            state.reader.history = state.reader.history.copy()
                            state.reader.moves = state.reader.moves.copy()
                            state.reader.boundaries = state.reader.boundaries.copy()
                            state.reader.record(e['cmd'],plan.start,cur,self.plan_grid,expected)
                            state.snapshot = (obs.image,plan.previous,crop,self.plan_grid)
                            plan.pending = BACKGROUND_COACH.pool.submit(
                                _compute,state,'TOOL: python\nrepeat('+plan.policy+')',cur,plan.memory,current)
                            # After release + one observation, a reactive key policy on familiar
                            # tiles can finish inside this tick. Slow jobs still need revalidation.
                            if (expected is not None or plan.retried or e.get('tool')!='press_key'
                                    or len(self.convo.reader.tiles)!=known or tick_deadline<=time.monotonic()):
                                return True
                            from concurrent.futures import wait
                            if not wait([plan.pending],timeout=max(0,tick_deadline-time.monotonic())).done:
                                return True
                    self.convo.reader.record(e['cmd'],plan.start,cur,self.plan_grid,expected)
                    reader = self.convo.reader
                    seen = next((i for i,(_,b,_) in reversed(list(enumerate(reader.history))) if diff and b==cur),None)
                    tag = f' matches board before #{seen}' if seen is not None else ''
                    self.search_report.append(f'#{len(reader.moves)-1} {reader.moves[-1]} ok changes {diff[:5]}{tag}')
                    if not plan.policy and len(self.search_report)>14:
                        self.search_report[1:-12] = [f'{plan.index} earlier moves checked; last changes:']
                    if not reason and not plan.policy and expected is None and self.turn_ops:
                        loop = seen is not None and seen >= len(reader.history)-1-plan.index
                        if loop or reader.boundaries[-1] or reader._boundary(plan.start,cur,plan.start):
                            reason = 'possible reset or new board'
                        elif self.turn_ops[0]['op'] in ('click','drag'):
                            prior = Image.open(io.BytesIO(plan.previous)).convert('RGB')
                            if _target_vacated(prior.crop(crop) if crop else prior,current,self.turn_ops[0]['xy']):
                                reason = 'next target appears to have disappeared'
                    if plan.policy and not reason:
                        plan.recent.append((plan.start,plan.steps[0][0]))
                        self.search_report = self.search_report[:1]+self.search_report[1:][-12:]
                        try:
                            if ranked_retry:
                                proposal = plan
                                while plan.options and (cur,plan.options[0][0]) in plan.recent:
                                    plan.options.pop(0)
                                if plan.options:
                                    plan.steps = [plan.options.pop(0)]
                                else:
                                    proposal = 'ranked keys exhausted without visible change'
                            else:
                                proposal = plan.pending.result()
                        except Exception as exc:
                            proposal = 'Policy error: '+str(exc)[:200]
                        if not isinstance(proposal,_GridPlan) or proposal.policy!=plan.policy:
                            reason = str(proposal)[:500]
                        elif (cur,proposal.steps[0][0]) in plan.recent:
                            reason = 'repeated board and same action'
                        else:
                            plan.memory,plan.options = proposal.memory,proposal.options
                            plan.steps,plan.pending,plan.previous = proposal.steps,None,obs.image
                            self.turn_ops = [plan.steps[0][0]]
                    else:
                        if not reason:
                            plan.index += 1
                            if not self.turn_ops:
                                self.turn_ops = plan.batch()
                    plan.start = cur
        if reason or not self.turn_ops:
            if not plan.policy:
                self.search_report.append(plan.progress())
            if reason:
                self.search_report.append('Stopped: '+reason+'. Not sent: '+(fmt_program(self.turn_ops) if self.turn_ops else 'none'))
            self.search_plan = self.turn_ops = None
            self.turn_until = el

    def _score(self, value, el):
        import copy
        run = self.request_run
        if not run or not run.read(value): return
        self.reading = run.last
        if not run.src:
            self.actor_best = run.peak if self.actor_best is None else max(self.actor_best,run.peak)
        elif run.active and (run.gain>self.best_run.gain if self.best_run else run.gain>0 or (run.baseline is None and run.peak>0)):
            self.best_run = copy.copy(run)
            self.best_run.end = el

    def _read_advice(self, out, el, *, allow_actions=True):
        if not allow_actions:
            return
        if isinstance(out,_Install):
            self._score(getattr(out,'score',''),el)
            if self.turn_hold or self.convo.guide!='live' or self.search_plan is not None:
                self._missed('Controller not installed: no longer live.')
            else:
                self._install_controller(out)
                if getattr(out,'probe',''):
                    self.ctl_note += '\n'+out.probe
            return
        if isinstance(out,_GridPlan):
            if not self.convo.board_actions:
                self.unsent = 'Python plan not sent: no longer on a turns grid.'
                return
            if self.ctl and self.ctl.on:
                self.unsent = 'Python plan not sent: controller owns input.'
                return
            out.entry, out.index, out.sent = None, 0, 0
            out.previous, out.idle = self.turn_reference[0],0
            out.size = Image.open(io.BytesIO(self.turn_reference[0])).size
            if out.policy:
                out.recent = deque(maxlen=8)
                out.previous = self.turn_reference[0]
            self.search_plan = out
            self.search_report.append((f'repeat({out.policy}) ' if out.policy else '')+str(out))
            self.turn_hold,self.turn_until,self.turn_t = True,None,self.last_elapsed
            self.turn_ops = out.batch()
            return
        # Transport/tool diagnostics are not observations, tactics or requests to switch modes.
        if out in (_OUT_OF_TIME, _INCOMPLETE, _NO_PLAN, _NO_CONTROLLER, _FINAL_REQUIRED):
            self.convo.tool_error = self.convo.tool_error or out.removeprefix('SCREEN: ')
            if self.turn_hold or self.convo.repeat_allowed:
                self.turn_hold = True
                self.turn_ops, self.turn_until, self.turn_t = None, self.last_elapsed, self.last_elapsed
            return
        fields = {}
        for line in out.splitlines():
            m = _FIELD.match(line)
            if m:
                if m[1].upper()=='CODE': break
                fields[m[1].upper()] = line[m.end():].removeprefix('**').strip()
        self._score(fields.get('SCORE',''),el)
        if self.play_mode: fields['MODE'] = self.play_mode
        notes = [f'{k}: {fields[k][:JOURNAL_NOTE_MAX]}' for k in ('SCREEN', 'LEARNED', 'PLAN') if fields.get(k)]
        kept = {k: fields[k][:JOURNAL_FIELD_MAX] for k in ('SCREEN', 'LEARNED', 'PLAN', 'MODE', 'ACT')
                if fields.get(k)}
        if kept:
            self.journal.append((self.last_elapsed if self.play_mode=='live' else el, kept))
            del self.journal[:-JOURNAL_N]
        if notes:
            self.notes = '\n'.join(notes)
        code = re.search(r'(?im)^[ 	*#]*CODE[ 	*]*:', out)
        fields['_passive'] = not code or _stop_code(out[code.end():])
        if self.convo.intro:
            if code and not fields['_passive']:
                self._missed('Opening draft not installed. Check the Actor trial before submitting code.')
            if not fields.get('PLAN'):
                self.convo.tool_error = 'No PLAN received. What should the Actor try and what would confirm it?'
        elif self.play_mode!='turns' and (code or not _turn_mode(fields.get('MODE', ''))):
            self._ctl_advice(out)
        if self.play_mode=='live' and fields.get('PLAN') and not (self.ctl and self.ctl.on):
            self.actor_plan = 'PLAN: '+fields['PLAN'][:JOURNAL_NOTE_MAX]
            if fields.get('LEARNED'):
                self.actor_plan += '\nLEARNED: '+fields['LEARNED'][:180]
            self.plan_id += 1
            self.plan_sent = None
            if self.convo.intro:
                self.trial_after = self.last_elapsed
                self.evidence.clear()
        entering = not self.turn_hold and not self.turn_moves and self.actor_advanced
        self._turn_advice(fields)
        if (entering and self.turn_hold and self.turn_ops and self.turn_reference and self.frames
                and self.turn_ops[0]['op'] in ('click', 'clicks', 'drag')
                and self._stale_target(self.turn_ops[0]['xy'])):
            self.unsent = 'Not sent (view and target changed during Actor play). Recheck NOW: '+fmt_program(self.turn_ops)
            self.turn_ops, self.turn_until = None, self.last_elapsed
            return  # Valid ACT already reported as stale.
        if self.turn_ops or not self.turn_hold:
            self.convo.stalled_tools = 0
        act = fields.get('ACT','')
        if act and act.lower()!='none' and not self.turn_ops:
            why = ('controller active' if self.ctl and self.ctl.on else
                   'live player owns input' if fields.get('MODE','').lower()=='live' else
                   'invalid or unsupported turn command')
            self._missed(f'Unsent ACT ({why}): {act[:220]!r}')

    # -- coach-written controllers (variant C) ---------------------------------------------------------
    def _live_change(self, previous, small, delta, el, refused):
        # Defer live replies and controller inputs briefly, never replay stale ACTs.
        changed = delta > BIG_CHANGE
        if (self.turn_hold or self.search_plan is not None or refused or previous is None
                or self.convo.guide != 'live'):
            pending, self.live_boundary = self.live_boundary, None
            return changed or pending is not None
        if self.live_boundary is None:
            if not changed:
                return False
            self.live_boundary = (previous, el, self.fbox)
        before, start, box = self.live_boundary
        returned = box == self.fbox and np.abs(before-small).mean() < BIG_CHANGE / 4
        if not returned and el-start < 0.39:
            return None
        self.live_boundary = None
        if returned and self.ctl and self.ctl.on:
            self.ctl.last = ''  # allow a fresh hold after releasing inputs
        return not returned

    def _observe_controller(self, frame, el, held, changed, reduced=None):
        # Settled turns never consume live tracking. Keep the original trial window.
        defer = self.turn_hold and self.ctl is None
        if len(self.ctl_deferred) == self.ctl_deferred.maxlen and self.ctl_track.view is not None:
            self.ctl_track.reset()

            self.ctl_samples.clear()
            self.ctl_vnow = None
        self.ctl_deferred.append((frame, self.fbox, el, held, changed))
        if not defer:
            self._flush_controller(reduced)

    def _flush_controller(self, reduced=None):
        while self.ctl_deferred:
            frame, box, el, held, changed = self.ctl_deferred.popleft()
            try:
                self.ctl_vnow = reduced.result() if reduced and not self.ctl_deferred else ctl_view(frame, box)

                changed = changed or self.ctl_track.box!=box
                self.ctl_track.box = box
                self.ctl_track.update(self.ctl_vnow, el, held, scene_change=changed)
                if changed:
                    self.ctl_samples.clear()
                self.ctl_samples.append((el, self.ctl_vnow, _TrialView(self.ctl_track, el)))
            except Exception as e:
                print('ctl tracker error:', repr(e)[:160])
                self.ctl_vnow = None

    def _ctl_step(self, frame, el, delta, refused, W, H, skey):
        """One controller call; (action, pad) while it plays, None once it has handed back to the actor."""
        c = self.ctl
        why = ('scene change' if delta > BIG_CHANGE else
               'input refused: ' + refused[:60] if refused else '')
        if not why:
            self.ctl_prev, self.ctl_cur = self.ctl_cur, (self.ctl_vnow if self.ctl_vnow is not None
                                                        else ctl_view(frame, self.fbox))
            c.still = c.still + 1 if c.last and el-c.last_t <= 4.0 and ctl_still(self.ctl_cur, self.ctl_prev) else 0
            self.win_active = 0.0
            if c.still >= CTL_STILL:
                why = 'frozen screen'
        if not why:
            if getattr(self, 'macro_wait', False) and self.run_entry['t'] == c.last_t:
                self.last_action = '[ctl] (commit) ' + c.last
                return Action('skip'), 0.0
            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.ctl_track)
            c.quiet = c.quiet+1 if not text and not fail and delta<FROZEN_EPS and not self.input_busy else 0
            self.mode = 'ctl'
            if fail:
                if c.errors < CTL_MAX_ERR:
                    self.last_action = '[ctl] error: ' + fail[:100]
                    return Action('skip'), 0.0
                why = 'error: ' + fail
            elif text.upper().startswith('DONE'):
                why = 'it returned ' + text[:200]
            elif not text or (text == c.last and el - c.last_t < CTL_RESEND_S
                              and text.lower().startswith(('hold ', 'keys ', 'move '))
                              and len(parse_program(text)) == 1
                              and not parse_program(text)[0].get('ms')):
                self.last_action = '[ctl] (keep) ' + c.last
                return Action('skip'), 0.0
            else:
                ops = parse_program(text)
                if ops:
                    if text == c.last and self.run_entry and (el + 0.20 < self.commit_until - 0.05
                            or (getattr(self, 'ctl_tail_pending', False) and c.last_t == self.run_entry['t']
                                and any(o['op'] == 'tap' or o.get('keys') for o in ops[:-1])
                                and ops[-1]['op'] == 'hold' and ops[-1]['ms'] is None)):
                        self.last_action = '[ctl] (commit) ' + c.last
                        return Action('skip'), 0.0
                    c.last, c.last_t = text, el
                    return self._send(ops, W, H, el, skey), 0.0
                c.errors += 1
                c.err = 'unreadable command ' + repr(text[:60])
                if c.errors < CTL_MAX_ERR:
                    self.last_action = '[ctl] ' + c.err
                    return Action('skip'), 0.0
                why = 'error: ' + c.err
        self._ctl_stop(why, el, drop=why.startswith('error'))
        # A reply already in flight can replace the controller before the next request.
        self.ctl_handoff = (el, c.n, why, c.src if why.startswith('error:') else '')
        return None

    def _ctl_stop(self, why, el, drop=False):
        c = self.ctl
        if c is None:
            return
        if c.on:
            self.actor_run, self.actor_end = Run('Actor',el), None
            self.ctl_events.append(f'stop {el:.1f}s after {c.n} calls: {why}')
        c.on, c.stopped, c.stop_t = False, why, el
        c.frozen_frame = self.prev_small if why == 'frozen screen' else None
        self.ctl_cur = self.ctl_prev = None
        if drop:
            self.ctl_note = self.ctl_note or f'your last controller was dropped: {why}'
            self.ctl = None
            self.macro_note = ''

    def _ctl_resume(self, same_code=False):
        c = self.ctl
        el = self.last_elapsed
        if not c.on:
            if c.stopped == 'frozen screen':
                frame, frozen = self.prev_small, c.frozen_frame
                if frame is None or frozen is None or np.abs(frame - frozen).mean() < FROZEN_EPS:
                    self.ctl_events.append(f'ignore resume {el:.1f}s: screen still frozen')
                    return
            suffix = ' (same code)' if same_code else ''
            self.ctl_events.append(f'resume {el:.1f}s{suffix}')
            c.run = Run(c.run.name,el,c.src)
            c.run.last = c.run.baseline = self.reading
            self.actor_end = el
            c.still = c.quiet = 0
            c.frozen_frame = None
            c.last, c.last_t = '', el  # The previous hold and inactivity window ended at pause.
        c.on, c.errors = True, 0

    def _missed(self, note):
        self.unsent = (self.unsent+'\n' if self.unsent else '') + note

    def _ctl_advice(self, out):
        """The coach's CODE field: none / keep / a new controller."""
        m = re.search(r'(?im)^[ \t*#]*CODE[ \t*]*:', out)
        rest = out[m.end():] if m else ctl_unlabelled_block(out)
        if rest is None:
            return
        if not m and rest.startswith('def control('):
            return self._install_controller(rest)
        head = rest.strip().lower()
        if 'def control' not in rest:
            if head.strip(' .').lower()=='rollback':
                if self.best_run:
                    self._install_controller(self.best_run.src)
                else:
                    self._missed('No prior controller with a measured gain. Use CODE: actor or supply code.')
                return
            if head.startswith('keep') and self.ctl is not None:
                self._ctl_resume()
                if not self.ctl.on:
                    self._missed('CODE keep not resumed: screen still frozen.')
            elif _stop_code(head) or head.strip(' .')=='actor':
                if self.ctl is not None:
                    self._ctl_stop('the coach said none', self.last_elapsed)
                    self.ctl = None
                    self.macro_note = ''
            elif head:
                why = 'no controller to keep' if head.startswith('keep') else 'missing def control(s)'
                self._missed(f'Unparsed CODE ({why}): {rest.strip()[:220]!r}')
            return
        self._install_controller(ctl_source(rest))

    def _install_controller(self, code):
        el = self.last_elapsed
        fn, err = ctl_compile(code)
        if fn is not None and not isinstance(code,_Install) and (self.ctl is None or self.ctl.src != code):
            self._flush_controller()
            t_err = ctl_trial(fn, code, list(self.ctl_samples), self.ctl_track)
            if t_err:
                fn, err = None, t_err
        if fn is None:
            self._missed(f'CODE never installed ({err}): {code[:220]!r}')
            self.ctl_events.append(f'reject {el:.1f}s: {err}\n{code[:1500]}')
            return
        if self.ctl is not None and self.ctl.src == code:
            self._ctl_resume(same_code=True)
            if not self.ctl.on: self._missed('CODE not resumed: unchanged frozen scene.')
            return
        if not self.ctl or not self.ctl.on:
            self.actor_end = el
        self.ctl_handoff = None
        self.ctl = Controller(fn, code, el)
        self.ctl.run.last = self.ctl.run.baseline = self.reading
        self.version += 1
        self.ctl.run.name = f'v{self.version}'
        self.macro_note = ''
        self.ctl_note = ''
        self.ctl_cur = self.ctl_prev = None
        self.ctl_events.append(f'start {el:.1f}s:\n{code}')

    def _ctl_brief(self, el):
        """Coach request text: colours and blobs of the game area now, and the controller's state."""
        parts = ['Analysis: s.pixel(x,y) or rgb(x,y) on NOW. Coordinates 0..999.']
        try:
            self._flush_controller()
            tr = self.ctl_track
            if tr.view is not None:
                cur, prev = tr.view, tr.prev
            else:
                tr = None
                fr = list(self.frames)
                cur = ctl_view(Image.open(io.BytesIO(fr[-1][1])).convert('RGB'), self.fbox)
                prev = ctl_view(Image.open(io.BytesIO(fr[-2][1])).convert('RGB'), self.fbox) if len(fr) >= 2 else None
            parts.append('COLOURS now (approximate rgb, share of the game area, largest blobs as x,y wxh on the '
                         '0-999 grid; static = unchanged for 5 s):\n' + ctl_palette(cur, prev, tracker=tr))
        except Exception as e:
            print('ctl palette error:', repr(e)[:160])
        if self.ctl is not None:
            if getattr(self, 'macro_note', ''):
                parts.append(self.macro_note)
            parts.append('CONTROLLER: ' + self.ctl.status(el))
            parts.append('Current '+self.ctl.run.summary(el if self.ctl.on else self.ctl.stop_t))
        elif not self.convo.intro:
            parts.append('CONTROLLER: none')
        if self.ctl or self.actor_best is not None or self.best_run:
            parts.append(f'Unverified HUD. Actor best={self.actor_best}. '+self.actor_run.summary(self.actor_end or el))
            if self.best_run: parts.append('Best '+self.best_run.summary(self.best_run.end))
        if self.ctl_note:
            parts.append(self.ctl_note)
        return '\n'.join(parts)

    def _plan_images(self, el, frame=None):
        """Frames ~8 s and ~3 s ago and now, all cut to the CURRENT game area, so every image (and the
        coordinates in the coach's notes) share one frame of reference with the actor's screenshot."""
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        before = self.turn_before if self.turn_hold else None
        for age in ((8.0,) if before else (8.0, 3.0)):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        if before and before[0] < now[0]:
            chosen = [f for f in chosen if f[0] < before[0]] + [before]
        self.convo.samples = []
        trials = self.convo.intro or self.trial_after is not None
        if self.convo.turns or not self.turn_hold:
            chosen = chosen[-1:]
        self.convo.events = []
        if trials:
            history = dict(frames)
            spans = []
            for t,line,(start,cmd,sent,who) in self.evidence:
                if start not in history or t not in history or who!='Actor' or cmd=='skip': continue
                if self.big_before and start<self.big_before[2]: continue
                spans.append((start,t,cmd))
                self.convo.events.append((line,history[start],history[t]))
            sample = _trial_pairs(spans, self.actor_plan.partition('\n')[0] if self.trial_after is not None else '')
            labels = {}
            for a,b,cmd in sample:
                labels.setdefault(a,[]).append('before '+cmd)
                labels.setdefault(b,[]).append('after '+cmd)
            chosen = [(t,history[t]) for t in sorted(labels) if t!=el]
        if frame is None:
            frame = Image.open(io.BytesIO(now[1])).convert('RGB')
        earlier = [(t, self._view(Image.open(io.BytesIO(j)).convert('RGB'), coach=True)) for t, j in chosen]
        if self.play_mode == 'live':
            self.plan_grid = self.board_cache = None
        else:
            self.plan_grid, self.board_cache = _board(frame, self.fbox, self.board_cache, self.desc)
        before, self.ordinary_before = self.ordinary_before, None
        entries = self.turn_experience.pending
        if (before and self.turn_hold and self.plan_grid and before[2]==self.fbox and entries
                and all(e.get('ack')=='accepted' and e.get('accepted') is not False
                        and not e.get('replaced') and e['change'] is not None for e in entries)):
            self.convo.reader.pending.append(('; '.join(e['cmd'] for e in entries),before[0],
                                              now[1],before[1],self.plan_grid,self.fbox))
        self.convo.snapshot_time = now[0]
        tr = self.ctl_track
        self.convo.trial_views = tuple(self.ctl_samples) if not self.turn_hold else ()
        self.convo.sense = self.ctl_samples[-1][2] if self.ctl_samples and not self.turn_hold else None
        self.convo.snapshot = (now[1], chosen[-1][1] if chosen else None, self.fbox, None)
        self.probe_feedback = self.turn_experience.feedback(frame,self.plan_grid if self.turn_hold else None,self.fbox)
        self.turn_evidence = self.turn_experience.observe(
            frame.crop(self.fbox) if self.fbox and self.turn_hold else frame,
            self.plan_grid if self.turn_hold else None)
        out = earlier + [(now[0], self._view(frame, coach=True))]
        if trials:
            for t,im in out:
                if t not in labels: continue
                if t!=el: im.thumbnail((640,640))
                im.info['event_label'] = ('NOW ' if t==el else '')+f'Trial {len(self.convo.samples)} at {t:.2f}s: '+', '.join(labels[t])
                self.convo.samples.append(im)
        return out

Agent = QwenAgent

if SAMPLE_ROUTES:
    _raw = _NB_SOLVERS.read_bytes()
    if hashlib.sha256(_raw).hexdigest() != _NB_SOLVERS_SHA:
        raise RuntimeError('reference notebook sha mismatch')
    _dest = _OZ_MODULE_ROOT / 'solvers'
    _dest.mkdir(parents=True, exist_ok=True)
    for _cell in json.loads(_raw.decode('utf-8'))['cells']:
        _src = ''.join(_cell.get('source', []))
        _first, _, _body = _src.partition('\n')
        if _first.startswith(_WRITEFILE_SOLVERS):
            (_dest / _first.rsplit('/', 1)[-1]).write_bytes(_body.replace('\r\n', '\n').encode('utf-8'))
    from solvers.dispatch import Agent as Dispatch
    _StartStepAgent = Agent

    class Agent(Dispatch):
        def __init__(self):
            super().__init__(fallback=_StartStepAgent())
