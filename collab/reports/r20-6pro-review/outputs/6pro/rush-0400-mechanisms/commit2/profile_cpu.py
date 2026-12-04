"""One diagnostic profile; includes the ledger, no GPU/model/game source."""
import hashlib
import io
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
from PIL import Image, ImageDraw
from evidence import EvidenceLedger, be_ui_candidates, be_frame_hashes


def stats(values):
    return dict(p50=statistics.median(values),p95=sorted(values)[int(.95*len(values))-1],
                maximum=max(values),samples=len(values))


def obs(frame,raw,tool='skip',left=0):
    return S(frame=frame,info={'fps':20,'grid_frames':4},image=raw,
             frames=[((frame-i)/20,raw) for i in (3,2,1,0)],history=[],held={},program_left_s=left,
             last_action=dict(frame=frame,received_frame=frame-1,tool=tool,ok=True,dropped=[]))


def run():
    button=Image.new('RGB',(640,480),(35,35,35))
    ImageDraw.Draw(button).rectangle((220,185,420,295),fill=(200,205,220),outline=(250,250,250),width=4)
    noise=Image.fromarray(np.random.default_rng(42).integers(0,256,(480,640,3),dtype=np.uint8))
    results={}
    for name,image in [('button',button),('dense',noise)]:
        buf=io.BytesIO();image.save(buf,'JPEG',quality=85);raw=buf.getvalue()
        cur=np.asarray(image.resize((256,192)),dtype=np.int16)
        fixed=np.asarray(image.reduce(6).resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
        for mode in ['idle','completed_action']:
            parts={k:[] for k in ['extract','ui','hash','ledger','total']}
            for i in range(45):
                h=EvidenceLedger()
                for f in range(0,29,4):
                    o=obs(f,raw);h.observe(o,fixed,(0,0,640,480),frame_hashes=be_frame_hashes(o))
                if mode=='completed_action':
                    h.begin(obs(28,raw),S(tool='click'),[{'op':'click','xy':[500,500]}],'click 500 500')
                    o=obs(32,raw,'click',.1)
                    h.observe(o,fixed,(0,0,640,480),frame_hashes=be_frame_hashes(o))
                    o=obs(36,raw)
                else:
                    o=obs(32,raw)
                t0=time.perf_counter_ns()
                pixels=np.asarray(image.reduce(6).resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
                t1=time.perf_counter_ns();candidates=be_ui_candidates(cur)
                t2=time.perf_counter_ns();hashes=be_frame_hashes(o)
                t3=time.perf_counter_ns();h.observe(o,pixels,(0,0,640,480),buttons=candidates,frame_hashes=hashes)
                t4=time.perf_counter_ns()
                if i>=5:
                    for key,value in zip(parts,[(t1-t0),(t2-t1),(t3-t2),(t4-t3),(t4-t0)]):
                        parts[key].append(value/1e6)
            results[name+'/'+mode]={k:stats(v) for k,v in parts.items()}
    return dict(evidence_state='CPU 功能验证',profile=results,
                scope='added extraction/UI/hashes/ledger only; existing decode/tracker excluded',
                all_p95_under_2ms=all(v['total']['p95']<2 for v in results.values()),
                source_hashes={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                               for n in ['evidence.py','profile_cpu.py']})


if __name__=='__main__':
    result=run();text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    Path(sys.argv[1]).write_text(text,encoding='utf-8');print(text)
