from pathlib import Path
import ast,os,zipfile
d=Path(__file__).resolve().parent
p=d/'g4-game.py'
s=p.read_text(encoding='utf-8')
s=s.replace("root=Path('/content/gga-public-pair')","root=Path(os.environ.get('RUSH_GAME_ROOT','/content/gga-public-pair'))")
s=s.replace("from src.game_forge.lockstep_adapter import ForgeCase,EpisodeResult,_configure_game,load_forge_catalog,_episode_environment","from src.game_forge.lockstep_adapter import ForgeCase,EpisodeResult,_configure_game,load_forge_catalog,_episode_environment,_install_browser_launch")
s=s.replace("if os.environ.get('RUSH_BASELINE_FIXTURE')=='1':\n    m.MANAGER.ready=lambda: True","""fixture=os.environ.get('RUSH_BASELINE_FIXTURE')=='1'
if fixture:
    if not hasattr(os,'getloadavg'):
        def getloadavg():
            raise OSError('load average unavailable')
        os.getloadavg=getloadavg
    m.MANAGER.ready=lambda: True
    def delayed_actor(*args,**kwargs):
        if (args[5] if len(args)>5 else kwargs.get('mode'))=='line':
            time.sleep(.35)
            return 'tap ArrowUp'
        return ''
    m.MANAGER.flash.generate=delayed_actor
elif not m.MANAGER.ready():
    raise RuntimeError('Inference model failed prewarm before game')""")
s=s.replace("fmt=kwargs.get('fmt',args[-1] if args else None)","fmt=kwargs.get('mode',args[5] if len(args)>5 else None)")
s=s.replace("if hasattr(m.MANAGER,'generate'): m.MANAGER.generate=timed('generate',m.MANAGER.generate)\nif hasattr(m.MANAGER,'_converse'): m.MANAGER._converse=timed('coach',m.MANAGER._converse)",
"""m.MANAGER.flash.generate=timed('generate',m.MANAGER.flash.generate)
m.MANAGER.flash._converse=timed('coach',m.MANAGER.flash._converse)""")
s=s.replace("        game=Game(key); viewport=tuple(game.spec.viewport); truth={}","        _install_browser_launch(stack)\n        game=Game(key); viewport=tuple(game.spec.viewport); truth={}")
ast.parse(s);p.write_text(s,encoding='utf-8')
with zipfile.ZipFile(d/'deadline/g4-actor-deadline.zip') as src,zipfile.ZipFile(d/'g4-overlay.next','w',zipfile.ZIP_DEFLATED) as dst:
    for n in src.namelist():dst.writestr(n,src.read(n))
    for n in ('g4-game.py','g4-pair.py'):dst.write(d/n,n)
(d/'g4-overlay.next').replace(d/'g4-overlay.zip')
fixtures=d/'cpu-shape';fixtures.mkdir(exist_ok=True)
with zipfile.ZipFile(d/'g4-base.zip') as z:
    for n in z.namelist():
        if n.startswith(('harness/','official/','upstream/o1/')):z.extract(n,fixtures)
with zipfile.ZipFile(d/'g4-overlay.zip') as z:z.extractall(fixtures)
for arm in ('baseline','candidate'):
    p=fixtures/arm/'agent.py'
    code=p.read_text(encoding='utf-8').replace('/content/gga-public-pair/upstream/o1',(fixtures/'upstream/o1').as_posix())
    p.write_text(code,encoding='utf-8')
