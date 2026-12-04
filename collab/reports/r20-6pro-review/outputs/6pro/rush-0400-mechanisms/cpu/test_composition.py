"""[CPU 功能验证] Execute actual notebook classes for all 8 flag combinations.

Only backend construction/network availability are replaced. No GPU or game source.
"""
import argparse
import ast
import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import types

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from build_candidate import FACTORS, FLAGS

def built(base):
    nb=json.loads(base.read_bytes())
    for name in ('eyes','rtc','modal'):
        directory,filename=FACTORS[name]
        spec=importlib.util.spec_from_file_location('ap_'+name,HERE/directory/filename)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        nb=mod.apply_to_cells(nb)
    return nb

def load(nb):
    calls=[]
    manager=types.SimpleNamespace(ready=lambda:True,
        generate=lambda *a,**kw:(calls.append((a,kw)) or 'tap ArrowUp'))
    coach=types.SimpleNamespace(current=None,rtc_token=None,available=lambda:False)
    n={'os':os,'json':json,'MANAGER':manager,'BACKGROUND_COACH':coach,
       'FLASH_URL':'http://127.0.0.1:1','SERVED_MODEL_NAME':'fixed-test','FLASH_PROC':None,'FLASH_ARGS':None}
    for index in (10,13,19):
        tree=ast.parse(''.join(nb['cells'][index]['source']))
        if index==13:
            tree.body=[x for x in tree.body if not(isinstance(x,ast.Assign) and
                      any(isinstance(t,ast.Name) and t.id=='BACKGROUND_COACH' for t in x.targets))]
        exec(compile(tree,f'<exact-cell-{index}>','exec'),n)
    manager.timing=n['FlashNextBackend'].timing
    return n,calls

def run(base,sdk):
    sys.path.insert(0,str(sdk))
    nb=built(base);rows=[]
    with tempfile.TemporaryDirectory() as temp:
        sys.path.insert(0,temp)
        for i in (15,16,17,18):
            s=''.join(nb['cells'][i]['source']);header,body=s.split('\n',1)
            Path(temp,header.split('/')[-1]).write_text(body)
        from PIL import Image
        from gga.protocol import tools,validate
        image=Image.new('RGB',(640,480),(30,30,30));buf=io.BytesIO();image.save(buf,format='JPEG')
        jpeg=buf.getvalue()
        for flags in itertools.product((0,1),repeat=3):
            for name,value in zip(FLAGS,flags):os.environ[name]=str(value)
            with contextlib.redirect_stdout(io.StringIO()):
                n,calls=load(nb)
                q=n['QwenAgent']()
            assert hasattr(q,'rtc_actor')==bool(flags[0])
            assert hasattr(q,'_be_host')==bool(flags[1])
            assert hasattr(q,'_modal_gate')==bool(flags[2])
            q.last_elapsed=.4;q.desc='synthetic mechanical fixture'
            obs=types.SimpleNamespace(frame=8,elapsed_s=.4,image=jpeg,frames=[(.4,jpeg)],history=[],
                info=dict(width=640,height=480,fps=20,grid_frames=4,description=q.desc,controls='Arrow keys'),
                last_action=dict(ok=True,tool='sequence',received_frame=5,frame=8,dropped=[]),
                program_left_s=.3,program=[dict(start_frame=8,end_frame=30,keys=['ArrowUp'],buttons=[],x=0,y=0)],
                held=dict(keys=['ArrowUp'],buttons=[]))
            q.prev_small=n['_small'](image)
            if any(flags):
                action,pad=q._step(obs,tools(640,480))
                assert action.tool=='skip', (flags,action)
            # A healthy controller's valid action gets priority; no Actor request.
            if hasattr(q,'rtc_actor'):
                q.rtc_actor.invalidate()
                q.rtc_actor.pool.shutdown(wait=True,cancel_futures=True)
                q.rtc_actor=n['RTCActor']()
            if hasattr(q,'_be_host'):q._be_host.invalidate('new synthetic case')
            if hasattr(q,'_modal_evidence'):q._modal_evidence.invalidate('new synthetic case')
            calls.clear();obs.frame=12;obs.elapsed_s=.6;obs.program_left_s=0;obs.program=[];obs.held['keys']=[]
            obs.last_action={'tool':'skip','ok':True,'received_frame':9,'frame':12,'dropped':[]}
            src="def control(s):\n    return 'tap ArrowRight'"
            fn,error=n['ctl_compile'](src);assert fn and not error
            q.ctl=n['Controller'](fn,src,.6)
            action,pad=q._step(obs,tools(640,480))
            validate(action.tool,action.params,640,480)
            assert action.tool=='press_key' and action.params['key']=='ArrowRight',(flags,action)
            assert len(calls)==0,(flags,len(calls))
            if hasattr(q,'rtc_actor'):q.rtc_actor.pool.shutdown(wait=True,cancel_futures=True)
            rows.append(dict(flags=dict(zip(FLAGS,flags)),active_program_preserved=True if any(flags) else None,
                             controller_non_skip=True,actor_calls=0,official_schema_valid=True))
        sys.path.remove(temp)
    return dict(evidence_state='CPU 功能验证',combinations_passed=len(rows),rows=rows,
                caveats='Synthetic frames and model stub; not browser/GPU scoring.',
                built_source_sha256=hashlib.sha256('\n\n'.join(''.join(nb['cells'][i]['source']) for i in(10,13,19)).encode()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('sdk',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();r=run(a.base,a.sdk);a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(r,ensure_ascii=False))
