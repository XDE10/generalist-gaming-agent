"""[提案] Build exact C2 OFF/ON first-Coach requests from CPU snapshot packages."""
from __future__ import annotations
import argparse
import base64
import io
import json
import shutil
from pathlib import Path
from snapshot_common import digest, load_agent


def request(package, directory, ns, model):
    from PIL import Image
    from collections import deque
    q=ns['QwenAgent']()
    observations=package['observations']
    q.frames=deque(((r['elapsed_s'],(directory/'frames'/f'{r["frame"]:05d}.jpg').read_bytes())
                    for r in observations[-48:]),maxlen=48)
    image=Image.open(io.BytesIO(q.frames[-1][1])).convert('RGB')
    last=observations[-1]
    # Reconstruct only real observations and outer StartStep input receipts.
    for row in observations:
        current=Image.open(directory/'frames'/f'{row["frame"]:05d}.jpg').convert('RGB')
        q._update_crop(current,row['info']['width'],row['info']['height'])
    q.prev_small=ns['_small'](image)
    q.log=deque((dict(t=a['observation_frame']/20,cmd=a['tool']+' '+json.dumps(a['params'],sort_keys=True),
                     change=None,active=0.0) for a in package['actions'] if a['tool']!='skip'),maxlen=8)
    q.steps=len(observations)
    q.ctl_vnow=ns['ctl_view'](image,q.fbox)
    # No synthesized action caused this recording: leave causal ledger unknown.
    if hasattr(q,'_be_host'):
        q.ctl_track._be_host=q._be_host
        q._be_host.frame=last['frame']
        q._be_host.buttons=ns['be_ui_candidates'](q.ctl_vnow)
    info={k:v for k,v in last['info'].items() if k not in {'game_id','title','genre','url'}}
    system,images,text,prefill,max_new,mode,budget,convo=q._plan_request(info,last['elapsed_s'],'')
    if ns['COACH_THINK']!=model['coach_think'] or max_new!=model['plan_max_tokens']:
        raise ValueError('model config budget differs from exact notebook')
    content=[{'type':'image_url','image_url':{'url':ns['FlashNextBackend']._data_url(im)}} for im in images]
    content.append({'type':'text','text':text})
    body=dict(model=model['served_model'],messages=[{'role':'system','content':system}]+convo.messages+
              [{'role':'user','content':content}],temperature=.6,top_p=.95,top_k=20,
              max_tokens=ns['COACH_THINK']+max_new,skip_special_tokens=True,
              chat_template_kwargs={'enable_thinking':True,'preserve_thinking':True})
    return body,dict(prefill=prefill,mode=mode,images=len(images),max_new=max_new,
                     prompt_origin='exact QwenAgent._plan_request plus exact _converse body')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture-summary',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args()
    summary=json.loads(a.capture_summary.read_text(encoding='utf-8'))
    model=summary['model_config']
    if model['model_sha256']!=model['baseline_model_sha256'] or model['coach_think']!=model['baseline_coach_think']:
        raise ValueError('model/think changed')
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'cases').mkdir();(a.out/'requests').mkdir()
    namespaces={}
    for arm,flag in [('C2_OFF',False),('C2_ON',True)]:
        _,namespaces[arm]=load_agent(summary['baseline'],summary['sdk'],summary['starter'],summary['impl'],flag)
    cases=[];excluded=[]
    for result in summary['results']:
        if result['status']!='COMPLETE':excluded.append({'case_id':result['case_id'],'status':result['status']});continue
        p=Path(result['package_file'])
        if digest(p)!=result['package_sha256']:raise ValueError('snapshot changed')
        package=json.loads(p.read_text(encoding='utf-8'))
        if not package['family_verified'] or package['sealed_family']:raise ValueError('family gate failed')
        if package['provenance']['agent_sha256']!=digest(summary['baseline']):raise ValueError('baseline changed after capture')
        for name,value in package['provenance'].get('controller_impl_files',{}).items():
            if digest(Path(summary['impl'])/name)!=value:raise ValueError('controller implementation changed after capture')
        newdir=a.out/'cases'/package['case_id'];shutil.copytree(p.parent,newdir)
        item={k:package[k] for k in ['case_id','family_cluster_id','family_verified','sealed_family','mechanism']}
        item.update(snapshot_file=(newdir/'package.json').relative_to(a.out).as_posix(),snapshot_sha256=digest(newdir/'package.json'))
        image_lists=[]
        for arm in ('C2_OFF','C2_ON'):
            body,detail=request(package,newdir,namespaces[arm],model)
            filename=a.out/'requests'/f'{package["case_id"]}-{arm}.json'
            filename.write_text(json.dumps(body,ensure_ascii=False),encoding='utf-8')
            item[arm]=dict(request_file=filename.relative_to(a.out).as_posix(),request_sha256=digest(filename),**detail)
            image_lists.append([c['image_url']['url'] for c in body['messages'][-1]['content'] if c['type']=='image_url'])
        if image_lists[0]!=image_lists[1]:raise ValueError('C2 changed canonical screenshots')
        visuals=newdir/'coach_visuals';visuals.mkdir()
        for index,data_url in enumerate(image_lists[0]):
            (visuals/f'image-{index:02d}.jpg').write_bytes(base64.b64decode(data_url.partition(',')[2]))
        (visuals/'README.txt').write_text('Exact shared images in Coach request order: historical/current RGB, then CHANGES only when exact _plan_request adds it. Consult each request text for timestamps.\n',encoding='utf-8')
        cases.append(item)
    manifest=dict(status='READY_FOR_GPU_SYNTHESIS' if cases else 'NO_COMPLETE_CPU_PACKAGES',evidence_state='[提案]',
        gpu_environment='G4',server_maxreq=2,server_maxreq_asserted=2,
        server_running_slots_measured=False,server_abort_confirmed=False,fixture_only=bool(model.get('fixture_only')),
        model_sha256=model['model_sha256'],baseline_model_sha256=model['baseline_model_sha256'],
        coach_think=model['coach_think'],baseline_coach_think=model['baseline_coach_think'],plan_max_tokens=model['plan_max_tokens'],
        capture_summary_sha256=digest(a.capture_summary),pre_registered_cases=len(summary['results']),
        cpu_incomplete=excluded,cases=cases,deadline_seconds=90,score_claim=False)
    (a.out/'batch-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=manifest['status'],paired_cases=len(cases),cpu_incomplete=len(excluded))))


if __name__=='__main__':main()
