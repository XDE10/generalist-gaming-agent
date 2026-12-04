import csv,datetime,io,json,subprocess
from pathlib import Path
out=Path(__file__).with_name('official-live-query.json')
record={'queried_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':'kaggle competitions submissions -c generalist-gaming-agent --csv','requested_ids':['59335053','59335054'],'evidence_state':'正在跑的实验','rows':[]}
try:
 r=subprocess.run(['D:/DevTools/Anaconda3/Scripts/kaggle.EXE','competitions','submissions','-c','generalist-gaming-agent','--csv'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
 record['returncode']=r.returncode
 lines=r.stdout.splitlines()
 start=next((i for i,line in enumerate(lines) if line.startswith('ref,')),None)
 if r.returncode==0 and start is not None:
  record['rows']=[row for row in csv.DictReader(io.StringIO('\n'.join(lines[start:]))) if row.get('ref') in record['requested_ids']]
  record['query_status']='SUCCESS'
 else:
  record['query_status']='CLI_FAILED_OR_UNPARSEABLE'
  record['stderr_nonempty']=bool(r.stderr.strip())
  record['stdout_nonempty']=bool(r.stdout.strip())
except subprocess.TimeoutExpired:
 record['query_status']='TIMEOUT_60S'
except Exception as e:
 record['query_status']='QUERY_ERROR'
 record['error_type']=type(e).__name__
record['finished_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
out.write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(record,indent=2))
