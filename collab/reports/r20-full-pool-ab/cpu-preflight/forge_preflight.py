import concurrent.futures
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parent
project=Path(r'D:\Projects\generalist-gaming-agent')
sys.path[:0]=[str(project),str(project/'data')]

def run(case):
    from src.game_forge.lockstep_adapter import ForgeCase,run_episode
    result=run_episode(ForgeCase(case['game'],seed=42,episode_frames=40,
                                 mode='idle',holdout=case['split']))
    return dict(case=case,ok=result.ok,frames=result.frames_run,raw=result.raw_best,
                viewport=result.viewport_actual,errors=result.errors)

if __name__=='__main__':
    cases=json.loads((root/'cases.json').read_bytes())
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(run,case):case for case in cases}
        for job in concurrent.futures.as_completed(futures):
            try:
                row=job.result()
            except Exception as exc:
                row=dict(case=futures[job],ok=False,errors=[str(exc)])
            results.append(row)
            print(row['case']['game'],row['ok'],row.get('raw'),row['errors'][:1],flush=True)
    path=root/'cpu'/'forge-preflight.json'
    path.write_text(json.dumps(sorted(results,key=lambda r:r['case']['game']),indent=2),encoding='utf-8')
    print('complete',len(results),'pass',sum(r['ok'] for r in results),flush=True)
