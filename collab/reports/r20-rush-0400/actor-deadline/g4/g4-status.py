from pathlib import Path
import json,re
root=Path('/content/gga-public-pair')
def tail(p,limit):
    if not p.exists(): return ''
    with p.open('rb') as f:
        f.seek(max(p.stat().st_size-limit,0))
        return f.read().decode(errors='replace')
print('PREP',tail(root/'prep.json',350))
parts=tail(root/'serve.log',9000).splitlines()
print('SERVE',next((l for l in reversed(parts) if 'Completed |' in l or 'ERROR' in l),'')[-180:])
print(tail(root/'rush-job.log',1300))

