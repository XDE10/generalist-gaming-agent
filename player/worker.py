import ast, sys, json, math, heapq, itertools, collections, dis, traceback, builtins, time
from types import SimpleNamespace
payload = json.loads(sys.stdin.buffer.readline())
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
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30,)*2)
    cpu = payload.get('cpu',1)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu,cpu+1))
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
w,h = payload['size']
pixels = sys.stdin.buffer.read()
def rgb(x,y):
    if not (0 <= x <= 999 and 0 <= y <= 999):
        raise ValueError('coordinates must be 0..999')
    i = 3*(round(y*(h-1)/999)*w+round(x*(w-1)/999))
    return tuple(pixels[i:i+3])
def cell(c,r):
    xs,ys = payload['grid']
    if not (0 <= c < len(xs)-1 and 0 <= r < len(ys)-1):
        raise ValueError('out of grid')
    return ScreenPoint(round(999*(axis[i]+axis[i+1])/2) for axis,i in ((xs,c),(ys,r)))
crops = []
def inspect(x0,y0,x1,y1,label=''):
    def span(a,b,n):
        lo,hi = sorted(round(max(0,min(999,x))*(n-1)/999) for x in (a,b))
        return lo,hi+1
    left,right = span(x0,x1,w)
    top,bottom = span(y0,y1,h)
    name = f'{label} ({x0},{y0})-({x1},{y1})'
    crops.append((name,[left,top,right,bottom]))
    emit('inspect',name,right-left,'x',bottom-top)

_look_cache = dict(payload.get('look_cache') or {})
_look_updates = {}
_look_calls = 0
_score_box = None
def set_score_box(*args):
    global _score_box
    _score_box = _score_bounds(args)
    emit('score_box set:', _score_box)
    return _score_box
def _encode_png(rgb_bytes, cw, ch):
    import struct, zlib
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    stride = cw * 3
    raw = b''.join(b'\x00' + rgb_bytes[y*stride:(y+1)*stride] for y in range(ch))
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', cw, ch, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 1)) + chunk(b'IEND', b'')
def look(*args, question='Read the exact visible text, numbers, or card rank/suit. Be concise and literal. If unreadable, say ?.'):
    global _look_calls
    if len(args) == 2 and isinstance(args[0], (tuple, list)) and len(args[0]) == 4 and isinstance(args[1], str):
        box, question = args[0], args[1]
    elif len(args) == 5 and isinstance(args[4], str):
        box, question = args[:4], args[4]
    else:
        box = _box_args(args)
    x0, y0, x1, y1 = box
    def span(a, b, n):
        lo, hi = sorted(round(max(0, min(999, x)) * (n - 1) / 999) for x in (a, b))
        return lo, hi + 1
    left, right = span(x0, x1, w)
    top, bottom = span(y0, y1, h)
    cw, ch = right - left, bottom - top
    if cw < 2 or ch < 2:
        return 'blank'
    crop_rgb = b''.join(pixels[3*(y*w + left):3*(y*w + right)] for y in range(top, bottom))
    if max(cw, ch) > 512:
        step = max(2, (max(cw, ch) + 511) // 512)
        ncw, nch = (cw + step - 1) // step, (ch + step - 1) // step
        stride, s3, n3 = cw * 3, step * 3, ncw * 3
        out_buf = bytearray(ncw * nch * 3)
        dst = 0
        for y in range(0, ch, step):
            row = crop_rgb[y * stride : y * stride + stride]
            out_buf[dst : dst + n3 : 3] = row[0::s3]
            out_buf[dst + 1 : dst + n3 : 3] = row[1::s3]
            out_buf[dst + 2 : dst + n3 : 3] = row[2::s3]
            dst += n3
        crop_rgb, cw, ch = bytes(out_buf), ncw, nch
    if max(max(crop_rgb[c::3]) - min(crop_rgb[c::3]) for c in range(3)) < 12:
        return 'blank'
    import hashlib
    key = hashlib.md5(crop_rgb + b'|' + question.encode('utf-8', 'ignore')).hexdigest()[:20]
    if key in _look_cache:
        return _look_cache[key]
    url, model = payload.get('look_url'), payload.get('look_model')
    if not url or not model or _look_calls >= 12:
        return '?'
    _look_calls += 1
    import base64 as _b64, urllib.request as _ur, re as _re
    b64 = _b64.b64encode(_encode_png(crop_rgb, cw, ch)).decode('ascii')
    body = {
        'model': model, 'temperature': 0.0, 'top_p': 1.0, 'top_k': 1, 'max_tokens': 64,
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
        opener = _ur.build_opener(_ur.ProxyHandler({}))
        req = _ur.Request(url.rstrip('/') + '/v1/chat/completions', data=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
        with opener.open(req, timeout=4) as r:
            msg = json.loads(r.read())['choices'][0]['message']
        ans = _re.sub(r'(?s)<think>.*?</think>', '', (msg.get('content') or '')).strip() or '?'
    except Exception:
        return '?'
    if ans != '?':
        _look_cache[key] = ans
        _look_updates[key] = ans
    return ans
def _look_meta():
    values = {k:ast.unparse(node) for k in payload.get('bindings',())
              if k in ns and (node:=literal(ns[k],49152)) is not None}
    return {'look_updates': _look_updates, 'score_box': _score_box, 'bindings': values}

output = ''
def emit(*args,sep=' ',end='\n'):
    global output
    output += sep.join(map(str,args))+end
    if len(output)>12288:
        output = output[:8100]+'\n... output shortened ...\n'+output[-4100:]
from os.path import dirname
sys.path.insert(0, dirname(__file__))
from sandbox import ScreenPoint, _box_args, _score_bounds, _get_public, _public, _public_dir, _set_public, numeric_modules

api = numeric_modules()


class ObservedQueue(collections.deque):
    pops = 0
    def popleft(self):
        item = super().popleft()
        ObservedQueue.pops += 1
        return item
api['collections'].deque = ObservedQueue
def load(name, globals=None, locals=None, fromlist=(), level=0):
    if name in ('numpy._core._methods','numpy.core._methods','numpy._core._dtype','numpy.core._dtype') and name in sys.modules and 'np' in ns:
        return sys.modules[name]
    if level or name not in api:
        raise ImportError('available: '+', '.join(api))
    return api[name]
safe = {k:getattr(builtins,k) for k in (
        'abs all any ascii bin bool bytearray bytes callable chr classmethod complex dict divmod enumerate '
        'filter float format frozenset hash hex int isinstance issubclass iter len list map max memoryview '
        'min next object oct ord pow property range repr reversed round set slice sorted staticmethod str '
        'sum super tuple zip __build_class__').split()}
safe.update({k:v for k,v in vars(builtins).items() if isinstance(v,type) and issubclass(v,Exception)})
safe.update(print=emit, deque=ObservedQueue, __import__=load, type=lambda obj: type(obj),
            getattr=_get_public, setattr=_set_public, dir=_public_dir, hasattr=lambda obj,k: _public(k) and hasattr(obj,k), __name__='compute')
MAX_PATH = 64
plan = []
policy = []
def repeat(fn):
    if policy or plan or not callable(fn):
        raise ValueError('choose one repeat(function) OR play(...)')
    policy.append(fn)
def play(actions, predictions=None, *, start=None, render=None):
    if not payload['board'] and predictions is not None:
        raise ValueError('No board for matrix predictions. Use play(actions) for screen commands.')
    if not isinstance(actions,(list,tuple)) or not actions or plan:
        raise ValueError('need one nonempty play plan')
    unverified = predictions is None
    if unverified: predictions = ()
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
        plan.append([('click', *a) if isinstance(a, ScreenPoint) else a,after])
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

ns = dict(__builtins__=safe,mem=ast.literal_eval(payload.get("scratch","{}")),objects=objects,changes=changes,rgb=rgb,inspect=inspect,cell=cell,grid=tuple(payload['shape']),
          moves=moves,check_history=check_history,search=search,diff_regions=lambda:payload['diff'],
          board=payload['board'],history=payload['history'],play=play,repeat=repeat,
          look=look,set_score_box=set_score_box,
          source=lambda name:payload['helpers'].get(name,'No such helper'))
if 'sense' in payload:
    meta = payload['sense']
    sys.path.append(meta['packages'])
    import numpy as _np
    from vision import Blob, CtlState, vision_modules
    try:
        import cv2 as cv
        cv.setNumThreads(1)
    except ImportError:
        cv = None
    shape = meta['shape']
    view = _np.frombuffer(pixels,_np.int16,math.prod(shape),w*h*3).reshape(shape)
    offset = w*h*3+view.nbytes
    prev = None
    if meta['prev']:
        prev = _np.frombuffer(pixels,_np.int16,view.size,offset).reshape(shape)
        offset += view.nbytes
    mask = _np.frombuffer(pixels,bool,shape[0]*shape[1],offset=offset).reshape(shape[:2]) if meta['mask'] else None
    player = Blob(*meta['player']) if meta['player'] else None
    track = SimpleNamespace(view=view, t=meta['time'], shift=meta['shift'], tracks=meta['tracks'],
                            me=lambda:player, static_mask=lambda:mask)
    track.prev, track.dt = prev, meta['dt']
    state = CtlState(view,prev,ns['mem'],meta['time'],0,'',track,getattr(cv,'connectedComponents',None))
    if payload.get('program_memory') is not None:
        snapshot_text, partial = payload['program_memory']
        state.mem = ast.literal_eval(snapshot_text)
        if partial:
            emit('Partial controller snapshot: lists may show recent entries only, unsupported data omitted, nonfinite values shown as None.')
    if meta.get('clock'):
        state.t,state.n,state.last = meta['clock']
    state.budget = lambda: max(0.,min(1-time.process_time()/payload['cpu'],(meta['deadline']-time.monotonic())/meta['wall']))
    ns['s'] = state
    state._cache['raw'] = _np.frombuffer(pixels,_np.uint8,w*h*3).reshape(h,w,3)
    offset += mask.nbytes if mask is not None else 0
    planes = _np.frombuffer(pixels, _np.int16, view.size*(1+meta['prev']), offset).reshape((-1,*shape))
    state._cache.update(img=planes[0], prev=planes[1] if prev is not None else None)
    offset += planes.nbytes
    if len(pixels)>offset:
        state._cache['prev_raw'] = _np.frombuffer(pixels,_np.uint8,offset=offset).reshape(h,w,3)
    api.update(vision_modules(cv))
    def show(value=None, label='preview', box=None, image=None):
        import base64
        if len(crops) >= 3:
            return emit('Additional preview omitted (3 images per observation).')
        if isinstance(value, (tuple, list)) and len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
            return inspect(*value, label=label)
        if value is None:
            value,image = image,None
        a = _np.asarray(value)
        if a.ndim == 2 and (a.dtype == bool or a.dtype == _np.uint8):
            m = (a > 0) if a.dtype != bool else a
            if image is None and box is None and m.shape not in (state.img.shape[:2],state.raw.shape[:2]):
                a = _np.repeat(m[:,:,None],3,axis=2)*255
            else:
                src, mask = state._mask(m,box,image)
                a = src.copy()
                a[mask] = (255,0,255)
        if a.ndim != 3 or a.shape[2] != 3 or not a.size:
            raise ValueError('show expects RGB, a 2D mask (bool/uint8) matching s.img or s.raw, or a 4-tuple box')
        data = _np.clip(a,0,255).astype(_np.uint8,order='C')
        crops.append((str(label),[a.shape[1],a.shape[0],base64.b64encode(data).decode()]))
        emit('show',label,a.shape)
    ns.update(np=api['np'], math=api['math'], random=api['random'], Image=api['PIL'].Image, show=show)
    if cv is not None: ns['cv2'] = api['cv2']
    api['sdk'] = SimpleNamespace(s=ns['s'])
    state.look = look
    state.set_score_box = set_score_box
    ns['find'] = state.find
reserved = set(ns)
def validate(tree):
    for node in ast.walk(tree):
        if isinstance(node,ast.Attribute) and not _public(node.attr):
            raise ValueError('private or indirect attribute '+node.attr)
        if isinstance(node,ast.Name) and node.id.startswith('__'):
            raise ValueError('private name')
        if isinstance(node,(ast.Import,ast.ImportFrom)) and any(a.name.startswith('_') or a.name=='*' for a in node.names):
            raise ValueError('explicit public imports only')

def _safe_decorator(dec):
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name) and target.id in ('cache', 'lru_cache'):
        return True
    if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
            and target.value.id == 'functools' and target.attr in ('cache', 'lru_cache')):
        return True
    return False

def memory_text(value):
    if 'sense' in payload and int(_np.__version__.split('.')[0]) >= 2:
        with _np.printoptions(legacy='1.25'):
            return repr(value)
    return repr(value)

def literal(value,limit=2048):
    if 'sense' in payload and isinstance(value,_np.generic):
        value = value.item()
    if type(value) not in (int,float,bool,str,list,tuple,ScreenPoint,dict,set,type(None)):
        return None
    try:
        text = memory_text(value)
        if len(text)<=limit and ast.literal_eval(text)==value:
            return ast.parse(text,mode='eval').body
    except (SyntaxError,ValueError,TypeError,RecursionError):
        pass

def defaults_of(fn):
    fn = getattr(fn,'__wrapped__',fn)
    values = getattr(fn,'__defaults__',None) or ()
    defaults = dict(getattr(fn,'__kwdefaults__',None) or {})
    if values:
        code = fn.__code__
        defaults.update(zip(code.co_varnames[code.co_argcount-len(values):code.co_argcount],values))
    return defaults

def standalone(fn,actual):
    if any(not _safe_decorator(d) for d in fn.decorator_list) or any(isinstance(n,ast.Global) for n in ast.walk(fn)):
        return False
    fn.returns = None
    for arg in ast.walk(fn.args):
        if isinstance(arg,ast.arg):
            arg.annotation = None
    args = fn.args
    for params,defaults in ((args.posonlyargs+args.args,args.defaults),(args.kwonlyargs,args.kw_defaults)):
        for i,arg in enumerate(defaults):
            if arg is None: continue
            key = params[i-len(defaults)].arg
            if key in actual and not callable(actual[key]):
                node = literal(actual[key])
                if node is not None:
                    defaults[i] = node
                    continue
            if isinstance(arg,ast.Name) and (arg.id in old or arg.id in saved or arg.id in imports) and callable(ns.get(arg.id)):
                continue
            if (isinstance(arg,ast.Attribute) and isinstance(arg.value,ast.Name)
                    and arg.value.id in api and ns.get(arg.value.id) is api[arg.value.id]
                    and callable(getattr(api[arg.value.id],arg.attr,None))):
                continue
            try: ast.literal_eval(defaults[i])
            except (ValueError,TypeError): return False
    return True
def globals_used(code):
    names = set()
    for op in dis.get_instructions(code):
        if op.opname == 'LOAD_GLOBAL':
            names.add(op.argval)
        elif op.opname == 'LOAD_CONST' and isinstance(op.argval,type(code)):
            names.update(globals_used(op.argval))
    return names
try:
    old, captured, imports = {}, set(), {}
    def remember_imports(nodes):
        for node in nodes:
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                for a in node.names:
                    imports[a.asname or a.name] = node
    for key,source in payload['helpers'].items():
        try:
            tree = ast.parse(source)
            validate(tree)
            exec(compile(tree,'retained','exec'), ns)
            old[key] = source
            remember_imports(tree.body)
            if isinstance(tree.body[0],ast.Assign):
                captured.add(key)
        except Exception as exc:
            emit('Skipped helper',key,type(exc).__name__,str(exc)[:100])
    restored = {key:ns[key] for key in old}
    text = payload['code']
    tree = ast.parse(text)
    validate(tree)
    failure = None
    try:
        tail = tree.body.pop() if tree.body and isinstance(tree.body[-1],ast.Expr) else None
        exec(compile(tree,'compute','exec'),ns)
        if tail:
            value = eval(compile(ast.Expression(tail.value),'compute','eval'),ns)
            if value is not None: emit(value)
    except Exception as exc:
        failure = exc
        plan.clear()
        policy.clear()
    if 'sense' in payload and getattr(state,'_handoff',''):
        emit('Probe report (already with Coach, not a live controller):',state._handoff)
    if ObservedQueue.pops==1 and not plan and not policy:
        emit('Only one deque pop overall. If no solution, check successors and action format.')
    if 'result' in ns:
        emit(ns['result'])
    if not failure:
        remember_imports(tree.body)
    saved = {}
    for fn in tree.body:
        if not isinstance(fn,ast.FunctionDef) or not callable(ns.get(fn.name)):
            continue
        if fn.name=='control' and 'bindings' in payload:
            continue
        raw_fn = getattr(ns[fn.name], '__wrapped__', ns[fn.name])
        if failure and (ns[fn.name] is restored.get(fn.name) or getattr(raw_fn,'__code__',None) is None
                        or raw_fn.__code__.co_firstlineno != fn.lineno):
            continue
        if fn.name in safe or fn.name in reserved or len(fn.name)>48:
            emit('Not retained: reserved or long name',fn.name)
            continue
        if not standalone(fn,defaults_of(raw_fn)):
            emit('Ran this turn only:',fn.name)
            continue
        used = globals_used(compile(ast.unparse(fn),'fn','exec'))
        prior = defaults_of(restored.get(fn.name))
        for key in sorted((used & (ns.keys() | prior.keys())) - reserved - safe.keys()):
            value = literal(ns[key] if key in ns else prior[key])
            if value is not None and not any(arg.arg==key for arg in ast.walk(fn.args) if isinstance(arg,ast.arg)):
                if key in ns:
                    captured.add(key)
                    if type(ns[key]) in (list,dict,set):
                        continue
                fn.args.kwonlyargs.append(ast.arg(arg=key))
                fn.args.kw_defaults.append(value)
        used.update(n.id for arg in fn.args.defaults+fn.args.kw_defaults+fn.decorator_list if arg for n in ast.walk(arg) if isinstance(n,ast.Name))
        deps = list(dict.fromkeys(node for key,node in imports.items() if key in used))
        saved[fn.name] = ast.unparse(ast.Module(body=deps+[fn],type_ignores=[]))
    if not failure:
        for key in old.keys()-saved.keys():
            if key not in ns:
                del old[key]
            elif ns[key] is not restored[key] and not callable(ns[key]):
                captured.add(key)
    for key in captured & ns.keys():
        if failure and key in old:
            continue
        value = literal(ns[key])
        if value is not None:
            saved[key] = key+' = '+ast.unparse(value)
        elif ns[key] is restored.get(key):
            emit('Keeping prior value of',key)
        else:
            old.pop(key,None)
    library = {**old,**saved}
    while True:
        invalid, links, bindings = {}, {}, {}
        for name,src in library.items():
            code = compile(src,'fn','exec')
            local = {op.argval for op in dis.get_instructions(code) if op.opname=='STORE_NAME'}
            defaults = {op.argval for op in dis.get_instructions(code) if op.opname=='LOAD_NAME'}-local
            bindings[name] = defaults & library.keys()
            required = (globals_used(code)|defaults)-local-safe.keys()-reserved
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
    if any(bindings.values()):
        from graphlib import TopologicalSorter
        library = {k:library[k] for k in TopologicalSorter(bindings).static_order()}
    if sum(map(len,library.values()))>49152:
        keep = set()
        roots = [k for k in library if policy and ns.get(k) is policy[0]]
        for root in roots + list(reversed(saved)) + list(reversed(library)):
            if root in keep or root not in library:
                continue
            group, stack = set(), [root]
            while stack:
                key = stack.pop()
                if key not in keep and key not in group:
                    group.add(key)
                    stack.extend(links[key])
            if sum(len(library[k]) for k in keep|group)<=49152:
                keep.update(group)
        emit('Helper budget (49152 chars), not retained:', ', '.join(k for k in library if k not in keep)[:180])
        library = {k:v for k,v in library.items() if k in keep}
    name = None
    if failure is not None: raise failure
    def scratch_text():
        scratch = memory_text(ns['mem'])
        try:
            if (type(ns['mem']) is not dict or len(scratch.encode())>32768
                    or ast.literal_eval(scratch)!=ns['mem']):
                raise ValueError()
        except (ValueError,TypeError,SyntaxError,RecursionError):
            raise ValueError('mem must be a literal dict <=32 KiB. Previous mem kept. Reduce data and retry.')
        return scratch
    extra = [scratch_text()] if 'scratch' in payload else []
    if policy:
        name = next((n for n in library if ns.get(n) is policy[0]),None)
        if plan or not name or (name in saved and library.get(name)!=saved[name]):
            raise ValueError('repeat needs a retained function and no separate play. '+output[-220:])
        pending, checked = [name], set()
        while pending:
            key = pending.pop()
            if key in checked: continue
            checked.add(key)
            if (library[key]!=saved[key] if key in saved else ns.get(key) is not restored.get(key)):
                raise ValueError(f'repeat: replacement {key} not retained. Prior version not run. '+output[-220:])
            pending.extend(links[key])
        if payload.get('defer'):
            print(json.dumps([output, library, [], name, [extra[0], '{}'], *extra, crops, _look_meta()]))
            sys.exit()
        env = {k:ns[k] for k in reserved}
        for src in library.values():
            exec(compile(src,'retained','exec'),env)
        def snapshot(fn):
            args = {i:v for i,v in enumerate(fn.__defaults__ or ()) if not callable(v)}
            kwargs = {k:v for k,v in (fn.__kwdefaults__ or {}).items() if not callable(v)}
            return args,kwargs,vars(fn)
        if payload.get('memory'):
            data,states = map(ast.literal_eval,payload['memory'])
            env['mem'].update(data)
            for key,stored in states.items():
                if key in captured:
                    env[key] = stored
                    continue
                args,kwargs,attrs = stored
                fn = env[key]
                if args: fn.__defaults__ = tuple(args.get(i,v) for i,v in enumerate(fn.__defaults__))
                if kwargs: fn.__kwdefaults__.update(kwargs)
                vars(fn).update(attrs)
        if 's' in env: env['s'].mem = env['mem']
        class Observation(list):
            __slots__ = ()
            @property
            def mem(self):
                return env['s'].mem
            @mem.setter
            def mem(self, value):
                env['s'].mem = value
            def __getattr__(self, key):
                return _get_public(env['s'], key)
        action = env[name](Observation(row[:] for row in payload['board']) if payload['board'] else env['s'])
        if 's' in env:
            ns['mem'] = env['s'].mem
        if isinstance(action,str) and action.split()[:1] == ['DONE']:
            emit(action)
            action = None
        if action is not None or plan:
            states = {k:v for k in library if hasattr(env[k],'__code__') and any(v:=snapshot(env[k]))}
            states.update((k,env[k]) for k in captured & library.keys() if type(env[k]) in (list,dict,set))
            memory = [scratch_text(), memory_text(states)]
            try:
                if ast.literal_eval(memory[1])!=states: raise ValueError()
            except (SyntaxError,ValueError,TypeError,RecursionError):
                raise ValueError('repeat function state needs acyclic literal data')
        if action is not None:
            play([action])
        if len(plan)>1:
            raise ValueError('repeat permits one move per settled board')
        if not plan:
            extra = [scratch_text()]
            emit('Policy ended; hand back to Coach.')
    size = 0
    for i,item in enumerate(plan):
        size += len(json.dumps(item))+2
        if size>65536:
            if not i: raise ValueError('first prediction exceeds plan byte budget')
            output = 'Not saved or sent: '+str(len(plan)-i)+' trailing moves (byte budget). '+output[:200]
            del plan[i:]
            break
    print(json.dumps([output or 'No output; use print or result.', library, plan, name]+([memory] if name and plan and 'memory' in payload else [])+extra+[crops, _look_meta()]))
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
    saved = globals().get('library') if 'bindings' not in payload and globals().get('failure') is exc else None
    print(json.dumps([detail,saved,[],None,crops,_look_meta()]))
