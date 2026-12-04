import ast
from pathlib import Path
import zipfile

d=Path(__file__).resolve().parent
p=d.parent
fixture=d/'cpu-shape-130'
fixture.mkdir(exist_ok=True)
with zipfile.ZipFile(p/'g4-base.zip') as z:
    for name in z.namelist():
        if name.startswith(('harness/','official/','upstream/o1/')):
            z.extract(name,fixture)
with zipfile.ZipFile(d/'g4-actor-deadline.zip') as z:
    for label in ('baseline','candidate'):
        out=fixture/f'{label}/agent.py'
        out.parent.mkdir(exist_ok=True)
        raw=z.read(f'{label}/agent.py').decode().replace('/content/gga-public-pair/upstream/o1',
            (fixture/'upstream/o1').as_posix())
        out.write_text(raw,encoding='utf-8')

code=(p/'g4-game.py').read_text(encoding='utf-8')
old="print('RUSH_START',key,arm,frames,flush=True)"
new="""if fixture:
    for name in ('Scene','_small','ctl_view'):
        setattr(m,name,timed(name,getattr(m,name)))
    for name in ('_update_crop','_plan_request','_view'):
        setattr(m.QwenAgent,name,timed(name,getattr(m.QwenAgent,name)))
    m.CtlTracker.update=timed('ctl_track',m.CtlTracker.update)
    m.BACKGROUND_COACH.available=lambda:False
print('RUSH_START',key,arm,frames,flush=True)"""
assert code.count(old)==1
code=code.replace(old,new)
ast.parse(code)
(fixture/'g4-game.py').write_text(code,encoding='utf-8')
