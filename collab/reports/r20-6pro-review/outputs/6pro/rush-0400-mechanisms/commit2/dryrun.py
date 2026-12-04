"""[CPU 功能验证] Check generated controllers on frozen frames, never score them.

Uses actual notebook ctl_compile/Controller/Compiler and official Action validate.
Recorded trajectories are NOT counterfactual responses to newly generated actions.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys
import tempfile
import time
from test_notebook import load


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(root, relative):
    p=(root/relative).resolve()
    if not p.is_relative_to(root.resolve()):raise ValueError('path escapes snapshot package')
    return p


def one(ns, package, package_root, output, validate, tools):
    match=re.search(r'(?im)^[ \t*#]*CODE[ \t*]*:',output)
    if not match:return dict(status='MISSING_CODE_FIELD',abstention=False)
    rest=output[match.end():].strip()
    if rest.lower().startswith(('none','no\n','stop','n/a','-')):
        return dict(status='CODE_NONE',abstention=True)
    if rest.lower().startswith('keep') and 'def control' not in rest:
        return dict(status='KEEP_WITHOUT_CONTROLLER',abstention=False)
    code=ns['ctl_source'](rest)
    fn,error=ns['ctl_compile'](code)
    if fn is None:return dict(status='COMPILE_ERROR',abstention=False,error=error,code=code)
    states=package['s_seq']
    if len(states)!=20:raise ValueError('COMPLETE package must contain exactly 20 states')
    ctl=ns['Controller'](fn,code,states[0]['elapsed_s'])
    tracker=ns['CtlTracker']();previous=None
    host=ns['EvidenceLedger']();tracker._be_host=host
    actions=[];errors=[];handoffs=[]
    for item in states:
        ref=item['image'];image_path=inside(package_root,ref['path'])
        if sha(image_path)!=ref['sha256']:raise ValueError('image SHA mismatch')
        image=ns['Image'].open(io.BytesIO(image_path.read_bytes())).convert('RGB')
        crop=tuple(item['crop_box']) if item.get('crop_box') else None
        view=ns['ctl_view'](image,crop)
        tracker.update(view,float(item['elapsed_s']),None,scene_change=host.epoch!=item['scene_epoch'])
        host.epoch=item['scene_epoch'];host.frame=item['frame'];host.crop=crop
        host.buttons=ns['be_ui_candidates'](view);host.dirs=()
        # Deliberately do not ledger.begin/observe: the new action was never
        # executed and old last_action/background labels cannot authorize it.
        text,error=ctl.call(view,previous,float(item['elapsed_s']),tracker)
        previous=view
        if error:
            errors.append(dict(frame=item['frame'],error=error));continue
        if host.handoff:
            handoffs.append(dict(frame=item['frame'],reason=host.handoff));host.handoff=''
        ops=ns['parse_program'](text)
        if not ops:
            actions.append(dict(frame=item['frame'],tool='skip',command=text));continue
        try:
            width,height=image.size
            table=ns['ToolTable'](tools(width,height))
            action=ns['Compiler'](width,height,table,None,crop).compile(ops,True)
            validate(action.tool,action.params,width,height)
            actions.append(dict(frame=item['frame'],tool=action.tool,command=text,
                                attributable_action_effect='INSUFFICIENT_EVIDENCE'))
        except Exception as exc:
            errors.append(dict(frame=item['frame'],error=type(exc).__name__+': '+str(exc)))
    non_skip=sum(a['tool']!='skip' for a in actions)
    return dict(status='RUNTIME_ERROR' if errors else 'API_COMPATIBLE',abstention=False,
                code_sha256=hashlib.sha256(code.encode()).hexdigest(),frames=20,
                valid_non_skip=non_skip,actions=actions,errors=errors,handoffs=handoffs,
                static_api_compatible=not errors and non_skip>0,
                attributable_action_effect='INSUFFICIENT_EVIDENCE',score_or_progress_delta=None)


def _worker(result_path, baseline, sdk, enabled, package, package_root, output):
    try:
        sys.path.insert(0,str(sdk))
        from gga.protocol import validate,tools
        ns=load(baseline,enabled)[1]
        result=one(ns,package,package_root,output,validate,tools)
    except BaseException as exc:
        result=dict(status='CPU_WORKER_ERROR',abstention=False,
                    error=type(exc).__name__+': '+str(exc)[:200])
    payload=json.dumps(result,ensure_ascii=False).encode('utf-8')
    if len(payload)>262144:
        payload=b'{"status":"CPU_WORKER_ERROR","abstention":false,"error":"result exceeds 256 KiB"}'
    result_path.write_bytes(payload)


def isolated_one(baseline,sdk,enabled,package,package_root,output,wall_seconds=30):
    # Python line guards cannot stop a long native operation. A new process for
    # each controller bounds import, visual preprocessing and all twenty calls.
    ctx=mp.get_context('spawn')
    with tempfile.TemporaryDirectory(prefix='gga-controller-dryrun-') as tmp:
        result_path=Path(tmp)/'result.json'
        proc=ctx.Process(target=_worker,args=(result_path,baseline,sdk,enabled,package,package_root,output),daemon=True)
        started=time.monotonic()
        try:
            proc.start();proc.join(timeout=max(0.,wall_seconds-(time.monotonic()-started)))
            if proc.is_alive():
                return dict(status='CPU_PREPROCESS_OR_CONTROLLER_TIMEOUT',abstention=False,
                            controller_wall_seconds=wall_seconds,static_api_compatible=False)
            if proc.exitcode!=0 or not result_path.is_file() or result_path.stat().st_size>262144:
                return dict(status='CPU_WORKER_ERROR',abstention=False,error='worker exited without bounded result')
            result=json.loads(result_path.read_bytes());result['cpu_wall_elapsed_s']=time.monotonic()-started
            return result
        finally:
            if proc.pid is not None:
                if proc.is_alive():proc.terminate()
                proc.join(timeout=2)
                if proc.is_alive():proc.kill();proc.join(timeout=2)


def run(manifest_path,results_path,baseline,sdk,controller_wall_seconds=30):
    if not 0 < controller_wall_seconds <= 30:raise ValueError('controller deadline must be in (0,30] seconds')
    root=manifest_path.parent
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    cases={c['case_id']:c for c in manifest['cases']}
    records={}
    for line in results_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        row=json.loads(line);key=(row['case_id'],row['arm'])
        if key in records:raise ValueError('duplicate result for one case/arm')
        records[key]=row
    output=[];counts=defaultdict(Counter)
    for case_id,case in cases.items():
        if case.get('family_verified') is not True or case.get('sealed_family') is not False:
            raise ValueError('unverified/sealed family')
        snapshot_path=inside(root,case['snapshot_file'])
        if sha(snapshot_path)!=case['snapshot_sha256']:raise ValueError('snapshot hash mismatch')
        package=json.loads(snapshot_path.read_text(encoding='utf-8'))
        if package['capture']['status']!='COMPLETE' or package.get('sealed_family') is not False:
            raise ValueError('incomplete/sealed package')
        if package['case_id']!=case_id or package['family_cluster_id']!=case['family_cluster_id']:
            raise ValueError('snapshot identity mismatch')
        for arm in ('C2_OFF','C2_ON'):
            record=records.get((case_id,arm),{})
            if record.get('status')!='COMPLETE':
                result=dict(status=record.get('status','NO_RESPONSE'),abstention=False)
            else:
                if record.get('snapshot_sha256')!=case['snapshot_sha256']:
                    raise ValueError('response snapshot hash mismatch')
                result=isolated_one(baseline,sdk,arm=='C2_ON',package,snapshot_path.parent,
                                    record['output'],controller_wall_seconds)
            output.append(dict(case_id=case_id,arm=arm,mechanism=case['mechanism'],
                               evidence_state='[CPU 功能验证]',**result))
            for group in [(arm,'all'),(arm,case['mechanism'])]:
                c=counts[group];c['scheduled']+=1;c[result['status']]+=1
                c['model_complete']+=record.get('status')=='COMPLETE'
                c['abstention']+=bool(result.get('abstention'))
                c['static_api_compatible']+=bool(result.get('static_api_compatible'))
    return dict(evidence_state='[CPU 功能验证]',scope='frozen-frame API compatibility only; no new gameplay',
                manifest_sha256=sha(manifest_path),results_sha256=sha(results_path),baseline_sha256=sha(baseline),
                controller_wall_seconds=controller_wall_seconds,
                controllers=output,summary=[dict(arm=arm,mechanism=mechanism,counts=dict(c),
                    abstention_rate=c['abstention']/c['model_complete'] if c['model_complete'] else None,
                    static_api_compatible_rate=c['static_api_compatible']/c['model_complete'] if c['model_complete'] else None)
                    for (arm,mechanism),c in sorted(counts.items())])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['manifest','results','baseline','sdk','out']:p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--controller-wall-seconds',type=float,default=30)
    a=p.parse_args();result=run(a.manifest,a.results,a.baseline,a.sdk,a.controller_wall_seconds)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result['summary'],ensure_ascii=False))
