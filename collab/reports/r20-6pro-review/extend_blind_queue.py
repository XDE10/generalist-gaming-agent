from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import importlib.util
import json
import sys
from zipfile import ZIP_DEFLATED, ZipFile

evidence=Path(sys.argv[1])
stage=Path(sys.argv[2])
dest=Path(sys.argv[3])
packets=dest/'queue-frames'
packets.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('renderer',evidence/'build_calibration.py')
renderer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
prior=json.loads((evidence/'review-key.json').read_bytes())
by_window={row['window_id']:row for row in prior}
rows=renderer.rows(stage/'paired-windows.jsonl')
assert len(rows)==len({row['window_id'] for row in rows})==588
assert set(by_window).issubset({row['window_id'] for row in rows})
extras=[]
key=[]
for row in sorted(rows,key=lambda row:row['window_id']):
    if row['window_id'] in by_window:
        key.append(dict(by_window[row['window_id']],split=row['split'],priority='initial'))
        continue
    review_id=f'ext-{len(extras)+1:03d}'
    sent_first=row['window_id'][0] in '01234567'
    action,noop=row['action_after'],row['no_input_after']
    stack=action+noop if sent_first else noop+action
    extras.append(dict(review_id=review_id,pre=row['pre'],stacks=stack,tool=row['receipt']['tool'],
                       params=row['receipt']['params'],horizons_ms=row['horizons_ms']))
    key.append(dict(review_id=review_id,window_id=row['window_id'],game=row['game'],group=row['source_family'],
                    split=row['split'],stratum_proxy=renderer.classify(row),action_arm='X' if sent_first else 'Y',
                    effect_score=max(row['rgb_delta_vs_no_input']),priority='extended'))
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(lambda row:renderer.render(row,stage,packets),extras))
with ZipFile(dest/'blind-extension.zip','w',ZIP_DEFLATED) as z:
    for row in extras:
        path=packets/f"{row['review_id']}.png"
        z.write(path,path.name)
key.sort(key=lambda row:row['review_id'])
(dest/'full-review-key.json').write_text(json.dumps(key,indent=2),encoding='utf-8')
(dest/'full-labels-to-complete.jsonl').write_text(''.join(json.dumps(dict(review_id=row['review_id'],
    reviewer=None,label=None,action_arm_guess=None,evidence=None))+'\n' for row in key),encoding='utf-8')
print(json.dumps(dict(total=len(key),initial=len(prior),extension=len(extras))))
