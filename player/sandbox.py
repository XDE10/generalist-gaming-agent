class ScreenPoint(tuple):
    pass


def _public(name):
    return (type(name) is str and not name.startswith(('_','gi_','cr_','ag_','tb_','f_'))
            and name not in ('format_map','format','mro','tofile','fromfile','dump','dumps','ctypes','setflags','save','show','getim','im','data','base'))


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
