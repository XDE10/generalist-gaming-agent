import hashlib
import json
from pathlib import Path
import statistics

here=Path(__file__).resolve().parent
fixture=here/'cpu-shape-130'
out={}
for arm,prefix in (('baseline',fixture/'baseline-run'),('candidate',fixture)):
    path=prefix/f'{arm}.json'
    q=json.loads(path.read_bytes())
    trace=path.with_suffix('.trace.json')
    raw=trace.read_bytes()
    items=json.loads(raw)
    stats={}
    for key,rows in items['events'].items():
        ms=[1000*(entry[1]-entry[0]) for entry in rows]
        stats[key]=dict(n=len(ms), median_ms=round(statistics.median(ms),2), max_ms=round(max(ms),2))
    for key in ['observe','agent','apply']:
        ms=[1000*(row[key][1]-row[key][0]) for row in items['timings']]
        stats[key]=dict(n=len(ms), median_ms=round(statistics.median(ms),2), max_ms=round(max(ms),2))
    out[arm]=dict(summary=q, events=stats, trace_sha256=hashlib.sha256(raw).hexdigest(),
               first_non_menu_grid=next((row['frame'] for row in items['timings'] if row['frame']>=36),None))
assert (out['baseline']['summary']['frames'],out['candidate']['summary']['frames'])==(240,240)
assert all(row['summary']['score_source']=='missing_sdk_reader' for row in out.values())
out['scope']='Windows CPU mock backend using SDK Chromium CaveBots, disabled Coach, deterministic 350 ms Actor delay; not Colab or gameplay-score evidence.'
dest=here/'cpu-cavebots-130-summary.json'
dest.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print([(arm,row['summary']['missed_grids'],row['summary']['eligible_grids']) for arm,row in out.items() if arm!='scope'])
