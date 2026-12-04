from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch
import zipfile

here=Path(__file__).resolve().parent
with TemporaryDirectory(dir=here) as folder, zipfile.ZipFile(here/'argon-overlay.zip') as z:
    root=Path(folder)
    z.extractall(root)
    assert z.read('control_eyes_off/agent.py')==z.read('borrowed_eyes/agent.py')
    c={'__name__':'mock_e'}
    exec(compile(z.read('argon-coordinate.py'),'<e>', 'exec'),c)
    c['ROOT']=root
    (root/'prep.json').write_text(json.dumps({
        'phase':'ready','gpu':'RTX PRO 6000',
        'server':{'quantization':'auto-round','model':{'model_type':'qwen4_exp'},'speculative_algorithm':'NEXTN'}}))
    manifest=json.loads((root/'argon-overlay-manifest.json').read_bytes())
    frames=json.loads((root/'coach-quick-frames/manifest.json').read_bytes())
    launched=[]
    archived={}
    fired=[]
    def call(argv,**kwargs):
        if argv[0]=='rclone':
            assert argv[-3]=='copyto'
            archived[argv[-1]]=Path(argv[-2]).read_bytes()
        elif argv[-3].endswith('coach-probe.py'):
            fired.append(True)
            assert kwargs['timeout']==48
            for key,frame in frames.items():
                c['atomic_json'](Path(argv[-1])/f'{key}.json',
                    {'frame_sha256':frame['sha256'],'passed':False,'audit':{'coach_code_status_counts':{'CODE_NONE':1}}})
        else:
            arm,game,duration,output=argv[-4:]
            assert manifest['feature_flags'][arm]==dict(zip(c['FLAGS'],c['BITMAP'][arm]))
            assert all(kwargs['env'][key]==value for key,value in manifest['feature_flags'][arm].items())
            assert kwargs['env']['GGA_UI_BUTTON_FALLBACK']=='1'
            assert fired
            launched.append((game,arm))
            p=Path(output)
            p.with_suffix('.trace.json').write_text('{}')
            c['atomic_json'](p,dict(game=game,arm=arm,seed=42,frames=12000,coach_think=2000,
                agent_sha256=manifest['agents'][arm][1],feature_flags=manifest['feature_flags'][arm],
                eligible_grids=2999,controller_audit_enabled=True,direction_cooldown_effective=arm=='borrowed_eyes',
                coach_code_status_counts={},controller_exceptions_top3=[],coach_last_plan_and_code=[],
                raw_score=1,missed_grids=0,controller_active_grids=1,hud=[]))
    health=[]
    c['require_live_sglang']=lambda:health.append(True)
    with patch.object(subprocess,'run',side_effect=call), patch.object(subprocess,'check_output',side_effect=lambda a,**kw:archived[a[-1]]):
        c['main']('e')
        assert len(launched)==6 and len(health)==1
        assert json.loads((root/'argon-status.json').read_bytes())['phase']=='archived'
        c['main']('e')
        assert len(launched)==6 and len(fired)==1
print('PASS five CODE_NONE diagnostics and healthy server continued all six E arms; exact packaged flags, archive, resume')
