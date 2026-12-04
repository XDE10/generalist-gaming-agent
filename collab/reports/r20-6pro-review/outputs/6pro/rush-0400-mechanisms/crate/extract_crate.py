import subprocess,json,gzip,hashlib,csv,collections
from pathlib import Path
ROOT=Path('D:/Projects/generalist-gaming-agent')
OUT=Path(__file__).resolve().parent
REF='30678465a61a950d8c853359e4779b0ce3e95bfe'
PREFIX='collab/reports/r20-rush-0400/crate-diagnosis/'
def blob(name):
 return subprocess.check_output(['git','-C',str(ROOT),'show',REF+':'+PREFIX+name])
records={}
for arm in ('pr18','without_receipt_text'):
 raw=blob(arm+'.trace.json.gz')
 (OUT/(arm+'.trace.json.gz')).write_bytes(raw)
 tr=json.loads(gzip.decompress(raw))
 print(arm,'keys',list(tr),'n_decisions',len(tr['decisions']))
 print('first',json.dumps(tr['decisions'][:1]))
 print('score',json.dumps(tr['score_checkpoints'][:4]))
 print('other',json.dumps({k:v for k,v in tr.items() if k not in ('decisions','score_checkpoints')})[:2500])
 records[arm]={'sha256':hashlib.sha256(raw).hexdigest(),'trace':tr}
rep=json.loads(blob('crate-stall-15-135.json'))
(OUT/'original-replay-summary.json').write_text(json.dumps({k:v for k,v in rep.items() if k!='arms'}),encoding='utf-8')
print('replaykeys',list(rep), list(rep['arms']['pr18']))
print('event',json.dumps(rep['arms']['pr18']['events_timeline'][:1]))
(OUT/'archive-evidence.json').write_bytes(blob('evidence.json'))
(OUT/'extract_inputs.json').write_text(json.dumps({k:dict(sha256=v['sha256'],keys=list(v['trace'])) for k,v in records.items()},indent=2),encoding='utf-8')

summary={'evidence_state':'开发对照','source_ref':REF,'window':'source observation frames 240 <= f <= 1200; 20 FPS; 12 through 60 s inclusive','arms':{}}
for arm,record in records.items():
 tr=record['trace']
 indexed={r['frame']:r for r in tr['decisions']}
 rows=[]
 for frame in range(240,1201,4):
  r=indexed.get(frame)
  row={'evidence_state':'开发对照','arm':arm,'frame':frame,'seconds':frame/20,'decision_recorded':r is not None,'tool':r['tool'] if r else None,'params':r['params'] if r else None,'obs_last_action':r['last_receipt'] if r else None,'resulting_receipt':r['receipt'] if r else None,'action_note':r['action_note'] if r else None,'actor_step_ms':r['actor_step_ms'] if r else None,'coach_counters':r['coach_counters'] if r else None,'coach_pending':r['coach_pending'] if r else None,'visual_response':None,'net_pixel_delta':None,'scene_epoch':None,'crop_box':None,'noop_background_baseline':None,'attributable_action_effect':'INSUFFICIENT_EVIDENCE','coach_PLAN_raw':None,'coach_ACT_raw':None,'coach_NEXT_raw':None,'coach_CODE_raw':None,'controller_lifecycle':None,'missing_reason':'trace did not collect pixels/noop calibration/scene-crop identity/Coach response bodies/controller lifecycle; NEXT is not a contract field'}
  cp=[c for c in tr['score_checkpoints'] if c['frame']<=frame]
  row['latest_prior_score_checkpoint']=cp[-1] if cp else None
  rows.append(row)
 (OUT/(arm+'-12-60-ticks.json')).write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
 keys=list(rows[0])
 with (OUT/(arm+'-12-60-ticks.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
  for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
 actual=[r for r in tr['decisions'] if 240<=r['frame']<=1200]
 replay_rows=[r for r in rep['arms'][arm]['events_timeline'] if 301<=r['frame']<=1200]
 (OUT/(arm+'-15-60-archived-replay-events.json')).write_text(json.dumps({'evidence_state':'CPU 功能验证','note':'Archived deterministic replay, NOT original GPU pixel evidence. Replay was not rerun in this audit; no game source read. Does not establish production NO_EFFECT.','rows':replay_rows},indent=2,ensure_ascii=False),encoding='utf-8')
 summary['arms'][arm]={'trace_sha256':record['sha256'],'frames_total':tr['frames'],'tick_rows_12_60':len(rows),'decision_rows':len(actual),'unrecorded_grids':len(rows)-len(actual),'tool_counts':dict(collections.Counter(r['tool'] for r in actual)),'resulting_receipt_ok':sum(r['receipt'].get('ok') is True for r in actual),'reported_drop_events':sum(bool(r['receipt'].get('dropped')) for r in actual),'omitted_dropped_field_count':sum('dropped' not in r['receipt'] for r in actual),'actor_step_ms_mean':sum(r['actor_step_ms'] for r in actual)/len(actual),'replay_15_60_effect_counts':dict(collections.Counter(r['effect'] for r in replay_rows)),'score_checkpoints_12_60':[c for c in tr['score_checkpoints'] if 240<=c['frame']<=1200],'coach_counters_first':actual[0]['coach_counters'],'coach_counters_last':actual[-1]['coach_counters'],'stall_15_135':{k:v for k,v in rep['arms'][arm].items() if k not in ('events_timeline','decision_timeline','action_notes','key_effect_counts')}}
(OUT/'window-summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({k:{a:b for a,b in v.items() if a not in ('score_checkpoints_12_60','stall_15_135')} for k,v in summary['arms'].items()},indent=2))
