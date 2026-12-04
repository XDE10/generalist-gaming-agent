"""Read-only actual dynamic evidence/UI stage diagnostic, not acceptance timing."""
import sys,io,json,time,types,collections,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path('/workspace/scratch/3dadeb32525d/gga-r21/collab/r21-02-6pro-review')
sys.path.insert(0,str(ROOT/'review-fixes'))
sys.path.insert(0,str(ROOT/'review-fixes/tests'))
from runtime_loader import load_notebook,cleanup,new_agent
from benchmark_r21 import generated_raw,perception
from benchmark_full_perception import sample_obs


def stats(vals):return dict(p50_ms=float(np.median(vals))/1e6,p95_ms=sorted(vals)[max(0,int(.95*len(vals))-1)]/1e6)


def main():
    notebook=ROOT/'inspection/r21-ultimate/hotpath-integration-2/entry.ipynb'
    ns=load_notebook(notebook)
    base=Image.fromarray(np.random.default_rng(7).integers(0,256,(1080,1920,3),dtype=np.uint8))
    wrapper,info=new_agent(ns,start=0);info.update(width=1920,height=1080)
    opening=Image.new('RGB',base.size,(4,10,18));draw=ImageDraw.Draw(opening)
    draw.rectangle((192,108,640,216),fill=(230,35,40));draw.rectangle((960,360,1440,540),fill=(20,210,230))
    out=io.BytesIO();opening.save(out,format='JPEG',quality=85);opening_raw=out.getvalue()
    out=io.BytesIO();base.save(out,format='JPEG',quality=85);base_raw=out.getvalue()
    for frame in range(0,29,4):perception(ns,wrapper,sample_obs(opening_raw if frame<8 else base_raw,frame,info),cycles=True)
    timings=collections.defaultdict(list)
    def wrap(name,fn):
        def inner(*a,**kw):
            start=time.perf_counter_ns()
            try:return fn(*a,**kw)
            finally:timings[name].append(time.perf_counter_ns()-start)
        return inner
    for name in ('_evidence_pixels','be_frame_hashes','be_ui_candidates','be_production_ui_candidates','_be_after_view'):
        ns[name]=wrap(name,ns[name])
    for owner,name in (('EvidenceLedger','observe'),('EvidenceLedger','_spatial_observe'),('CtlTracker','me_track')):
        cls=ns[owner];setattr(cls,name,wrap(owner+'.'+name,getattr(cls,name)))
    rows=[]
    for i in range(40):
        raw=generated_raw('worst',3000+i,base)
        row=perception(ns,wrapper,sample_obs(raw,32+4*i,info),cycles=True)
        rows.append(row)
    source=json.loads(notebook.read_text())['cells'][13]['source']
    source=''.join(source).splitlines()
    wanted={'_be_observe','_evidence_pixels','be_frame_hashes','be_ui_candidates','scan','centers',
            'be_production_ui_candidates','_be_after_view','observe','_spatial_observe'}
    previous={};lines=collections.defaultdict(int);calls=collections.Counter()
    def tracer(frame,event,arg):
        if not frame.f_code.co_filename.endswith(':cell13') or frame.f_code.co_name not in wanted:return None
        at=time.perf_counter_ns();key=id(frame)
        if event=='call':calls[frame.f_code.co_name]+=1
        elif event in ('line','return'):
            if key in previous:
                lineno,start=previous[key];lines[(frame.f_code.co_name,lineno)]+=at-start
            if event=='return':previous.pop(key,None)
        if event!='return':previous[key]=(frame.f_lineno,at)
        return tracer
    for i in range(5):
        raw=generated_raw('worst',4000+i,base);obs=sample_obs(raw,192+4*i,info)
        sys.settrace(tracer)
        try:perception(ns,wrapper,obs,cycles=True)
        finally:sys.settrace(None)
    result=dict(candidate_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),decision='DIAGNOSTIC_ONLY',
                input='40 distinct generated worst1080 JPEG frames, quality85, no exact-byte cache reuse',
                functions={name:{**stats(v[:40]),'samples':len(v[:40]),'raw_ns':v[:40]} for name,v in timings.items()},
                evidence_ui=stats([r['stage_ns']['evidence_ui'] for r in rows]),
                state_cycles=stats([r['stage_ns']['state_and_cycles'] for r in rows]),
                crop_values=list({str(r['crop']) for r in rows}),
                line_profile=[dict(function=name,line=line,ms_per_call=elapsed/1e6/max(1,calls[name]),source=source[line-1])
                              for (name,line),elapsed in sorted(lines.items(),key=lambda item:item[1],reverse=True)],
                line_profile_warning='inclusive tracing overhead, five actual pipeline observations; not latency')
    target=Path('/workspace/scratch/3dadeb32525d/ui_profile_probe.json');target.write_text(json.dumps(result,indent=2))
    print(json.dumps({**result,'functions':{name:{k:v for k,v in d.items() if k!='raw_ns'} for name,d in result['functions'].items()},'line_profile':result['line_profile'][:30]},indent=2))
    cleanup(ns)

if __name__=='__main__':main()
