import hashlib
import json
from pathlib import Path
import runpy
import sys

corpus=Path(sys.argv[1])
dest=Path(sys.argv[2])
original=corpus/'verify_official_receipt_sample.py'
code=original.read_text(encoding='utf-8')
code=code.replace('obs.frame in (initial,24,32,40)','obs.frame in (initial,20,24,28)')
namespace={'__file__':str(original),'__name__':'targeted_calibration'}
exec(compile(code,str(original),'exec'),namespace)
existing=json.loads((corpus/'official-receipt-calibration/paired.jsonl').read_text(encoding='utf-8').splitlines()[0])
manifest=json.loads((corpus/'collection-manifest.json').read_bytes())
approved={row['canonical_id']:row['sha256'] for row in json.loads((corpus/'cloud-source-audit.json').read_bytes())['selected']}
assert not manifest['heldout_touched']
item=next(row for row in manifest['games'] if row['id']==existing['game'])
assert approved[item['id']]==item['source_sha256']
actions=(('skip',{}),('click',{'x':320,'y':275,'button':'left'}),('press_key',{'key':'ArrowRight'}))
output={'anchor':'official_lockstep_bootstrap_probe','anchor_frame':16,'seed':104,'game':item['id'],
        'source_sha256':item['source_sha256'],'horizons_frames':[4,8,12],'branches':[]}
baseline=None
for tool, params in actions:
    try:
        first,r1=namespace['run'](item,(tool,params))
        second,r2=namespace['run'](item,(tool,params))
        if baseline is None:
            if first!=second:
                raise RuntimeError('No-input branches diverged')
            baseline=first
        if first!=second or first.get(16)!=baseline.get(16):
            raise RuntimeError('Replay or initial frame mismatch')
        frames={frame:hashlib.sha256(data).hexdigest() for frame,data in first.items()}
        output['branches'].append(dict(tool=tool,params=params,receipt=r1,repeated_receipt=r2,frame_sha256=frames,
            different_from_no_input=[frame for frame in (20,24,28) if first[frame]!=baseline[frame]],
            relation_to_game_progress='unadjudicated'))
    except Exception as e:
        output['branches'].append(dict(tool=tool,params=params,label='unknown',reason=str(e)))
        if baseline is None:
            break
    (dest/'official-targeted-probe.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
print(json.dumps(output))
