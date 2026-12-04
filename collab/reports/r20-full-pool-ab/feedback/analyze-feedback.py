from pathlib import Path
import concurrent.futures,gzip,hashlib,json,statistics,subprocess
base=Path(__file__).resolve().parent

def trace(arm):
    spec=arm.get('decision_trace')
    if not spec or not spec.get('drive'):
        return None
    p=subprocess.run(['wsl.exe','-e','bash','-lc','source ~/.proxy_env.sh; exec "$@"','rclone','rclone','cat',
        spec['drive'],'--contimeout','8s','--timeout','20s'],capture_output=True,check=True,timeout=35)
    assert hashlib.sha256(p.stdout).hexdigest()==spec['sha256']
    data=json.loads(gzip.decompress(p.stdout))
    assert len(data['decisions'])==spec['decisions']
    rows=data['decisions']
    cp=data['score_checkpoints']
    return dict(grids=len(rows),p50_step_ms=round(statistics.median(r['actor_step_ms'] for r in rows),2),
        first_nonzero=next((c for c in cp if c['best_score'] is not None and c['best_score']>0),None),
        fallback_increases=[r['frame'] for i,r in enumerate(rows) if r['coach_counters']['fallbacks']>
            (rows[i-1]['coach_counters']['fallbacks'] if i else 0)],
        first_action=next((dict(frame=r['frame'],tool=r['tool'],params=r['params']) for r in rows if r['tool']!='skip'),None))

def analyze(path):
    result=json.loads(path.read_bytes())
    arms=result['arms']
    row=dict(game=result['case']['game'],arms={})
    for name,a in arms.items():
        stats=a['coach_stats']
        row['arms'][name]=dict(raw=a['raw_score'],normalized=a['normalized_score'],coach_calls=stats['calls'],
                  fallbacks=stats['fallbacks'],trace=trace(a))
    row['normalized_delta']=result['normalized_delta']
    return row

if __name__=='__main__':
    paths=sorted((base/'fast-results').glob('*.json'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        fs={pool.submit(analyze,path):path.stem for path in paths}
        results=[]
        for future in concurrent.futures.as_completed(fs):
            try:
                results.append(future.result())
            except Exception as error:
                print(fs[future],str(error)[:250],flush=True)
    results.sort(key=lambda item:item['game'])
    out=base/'feedback-evidence.json'
    out.write_text(json.dumps(dict(scope='180-second paired development screen',games=results,
        limits='Temporal alignment locates candidate intervals. Score changes and receipts alone do not identify causality.'),
        indent=2,allow_nan=False),encoding='utf-8')
    print([(r['game'],r['normalized_delta']) for r in results],flush=True)
