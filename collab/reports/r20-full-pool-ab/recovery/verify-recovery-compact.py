from pathlib import Path
import json,re,os
root=Path('/content/gga-public-pair')
def tail(path,n=24000):
    if not path.is_file():return ''
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-n))
        return f.read().decode(errors='replace')
data=json.loads((root/'prep.json').read_bytes())
s=tail(root/'serve.log')
progress=re.findall(r'Loading safetensors checkpoint shards:[^\r\n]*',s)
error=[x[-300:] for x in s.splitlines() if 'Traceback' in x or 'CUDA out of memory' in x or 'ERROR' in x][-4:]
print(json.dumps({'stage':data['phase'],'progress':progress[-1:] ,'error':error,
'jobs':{p.parent.name:{'phase':json.loads(p.read_bytes()).get('phase'),'last':tail(p.with_name('job.log'),600).splitlines()[-2:]} for p in (root/'jobs').glob('*/state.json')}}))
