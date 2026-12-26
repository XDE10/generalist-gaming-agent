class ScreenPoint(tuple):
    pass


class Blob:
    __slots__ = ('x', 'y', 'w', 'h', 'n', 'x0', 'y0', 'x1', 'y1', 'r', 'g', 'b', 'static', 'fill', 'vx', 'vy', 'area')

    def __init__(self, x, y, w, h, n, x0, y0, x1, y1, r=0, g=0, b=0, static=False, fill=None, vx=0.0, vy=0.0, area=None):
        self.x, self.y, self.w, self.h, self.n = x, y, w, h, n
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.r, self.g, self.b = r, g, b
        self.static = static
        self.fill, self.area = fill, area
        self.vx, self.vy = vx, vy

    @property
    def rgb(self):
        return (self.r, self.g, self.b)

    def __repr__(self):
        size = '' if self.area is None else f' n={self.n}px area={self.area:.4g}'
        return f'({self.x},{self.y} {self.w}x{self.h}{size}{" static" if self.static else ""})'

    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in Blob.__slots__ and k != 'rgb':
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k] if isinstance(k,slice) or k>=0 else (self.x,self.y)[k]

    def __iter__(self):
        return iter((self.x, self.y))

    def __len__(self):
        return 2


def memory_text(value):
    if type(value) is ScreenPoint:
        return 'ScreenPoint(' + memory_text(tuple(value)) + ')'
    if type(value) is Blob:
        return 'Blob(' + ', '.join(memory_text(getattr(value,k)) for k in Blob.__slots__) + ')'
    if type(value) is dict:
        return '{' + ', '.join(memory_text(k)+': '+memory_text(v) for k,v in value.items()) + '}'
    if type(value) in (tuple,list,set) and value:
        left,right = {tuple:'()',list:'[]',set:'{}'}[type(value)]
        items = map(memory_text,value)
        return left + ', '.join(sorted(items) if type(value) is set else items) + (',' if left=='(' and len(value)==1 else '') + right
    if type(value).__module__=='numpy' and hasattr(value,'item') and value.ndim==0:
        value = value.item()
    if type(value) not in (int,float,str,bool,type(None),bytes,complex,tuple,list,set):
        raise ValueError('unsupported memory value')
    return repr(value)


def memory_value(text):
    import ast
    tree = ast.parse(text,mode='eval')
    class Restore(ast.NodeTransformer):
        def visit_Call(self,node):
            if isinstance(node.func,ast.Name) and node.func.id in ('ScreenPoint','Blob') and not node.keywords:
                cls = ScreenPoint if node.func.id=='ScreenPoint' else Blob
                return ast.Constant(cls(*(ast.literal_eval(a) for a in node.args)))
            return node
    return ast.literal_eval(Restore().visit(tree))


def screen_action(value):
    if isinstance(value,(ScreenPoint,Blob)):
        return ('click',*value)
    if isinstance(value,(tuple,list)) and value and isinstance(value[0],str):
        return (value[0],*(n for v in value[1:] for n in (v if isinstance(v,(ScreenPoint,Blob)) else (v,))))
    if isinstance(value,dict):
        return {k:tuple(v) if isinstance(v,(ScreenPoint,Blob)) else v for k,v in value.items()}
    return value


def _public(name):
    return (type(name) is str and not name.startswith(('_','gi_','cr_','ag_','tb_','f_'))
            and name not in ('format_map','format','mro','tofile','fromfile','dump','dumps','ctypes','setflags','save','show','getim','im','data','base'))


def _pixel_index(q, size):
    return round(max(0.,min(999.,float(q))) * (size-1) / 999)


def _pixel_box(box, w, h):
    x,y,u,v = box
    left,right = sorted((_pixel_index(x,w),_pixel_index(u,w)))
    top,bottom = sorted((_pixel_index(y,h),_pixel_index(v,h)))
    return left,top,right+1,bottom+1


def _box_args(args):
    if len(args)==1 and isinstance(args[0],(tuple,list)):
        args = args[0]
    if len(args)!=4:
        raise TypeError('Expected (x0, y0, x1, y1) or 4 coordinates in 0..999')
    return tuple(int(round(v)) for v in args)


def _score_bounds(args):
    x,y,u,v = (max(0,min(999,k)) for k in _box_args(args))
    return min(x,u),min(y,v),max(x,u),max(y,v)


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


def numeric_modules(*, controller=False):
    import math, random, collections, itertools, heapq, functools, bisect, statistics, time, cmath, copy, re, string, decimal, fractions, numbers, difflib
    from types import SimpleNamespace
    modules = {}
    order = (math, cmath, random, collections, itertools, heapq, bisect, statistics, re, decimal, fractions, numbers) if controller else (
        math, cmath, itertools, collections, heapq, bisect, statistics, random, fractions, decimal, numbers, re)
    for mod in order:
        names = getattr(mod, '__all__', vars(mod))
        modules[mod.__name__] = SimpleNamespace(**{k:getattr(mod,k) for k in names if _public(k)
                and k not in ('SystemRandom','seed','getstate','setstate')})
    rng = random.Random()
    modules['random'] = SimpleNamespace(**{k:getattr(rng,k) for k in random.__all__ if hasattr(rng,k)},Random=random.Random)
    modules['functools'] = SimpleNamespace(**{k:getattr(functools,k) for k in
                           'cache lru_cache partial reduce cmp_to_key cached_property total_ordering'.split()})
    modules['string'] = SimpleNamespace(**{k:v for k,v in vars(string).items() if _public(k) and isinstance(v,str)})
    modules['copy'] = SimpleNamespace(copy=copy.copy, deepcopy=copy.deepcopy)
    if controller:
        modules['string'] = modules.pop('string')
    modules['difflib'] = SimpleNamespace(SequenceMatcher=difflib.SequenceMatcher, get_close_matches=difflib.get_close_matches)
    modules['time'] = SimpleNamespace(monotonic=time.monotonic,perf_counter=time.perf_counter)
    return modules
