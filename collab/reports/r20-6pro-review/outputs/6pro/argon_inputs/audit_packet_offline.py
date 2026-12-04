"""Offline, read-only audit of the fixed R20 calibration packet. No model calls."""
import ast, hashlib, json, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PACK=ROOT/'collab/reports/r20-6pro-review'
def readj(name): return json.loads((PACK/name).read_text())
def readjl(name): return [json.loads(x) for x in (PACK/name).read_text().splitlines() if x.strip()]
key=readj('review-key.json')
rows=readjl('paired-index.jsonl')
labels=[json.loads(x) for x in (ROOT/'model-assisted-blind-labels.jsonl').read_text().splitlines()]
freeze=json.loads((ROOT/'blind-freeze-receipt.json').read_text())
assert hashlib.sha256((ROOT/'model-assisted-blind-labels.jsonl').read_bytes()).hexdigest()==freeze['labels_sha256']
groups=defaultdict(list)
for row in rows:
    groups[(row['game'],row['seed'],row['anchor_ms'],row['pre'])].append(row)
ast_source=ast.parse((PACK/'build_calibration.py').read_text())
fn=next(n for n in ast_source.body if isinstance(n,ast.FunctionDef) and n.name=='checkpoint')
ns={'defaultdict':defaultdict}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'fixed_checkpoint_function','exec'),ns)
checkpoint=ns['checkpoint']
irregular=[{'frame':n} for n in [0,400,401,402,403,404]]+[{'frame':405,'verified_effect':True}]
duplicate=[{'frame':4,'verified_prime':True},{'frame':8,'handoff':'POLICY_ACCEPTED','effect':'NO_EFFECT'}]
nonstall=[{'frame':4,'run_observed_to_frame':500,'effect':'UNKNOWN'}]
same_action=[{'frame':(i+1)*4,'action_key':a,'effect':'NO_EFFECT'}for i,a in enumerate(['a','b','a','b'])]
result={
 'source_commit':'790406ce6d575fc3e254566ea96fcb72f2476a43',
 'offline':True,'gpu_calls':0,'model_calls':0,'human_labels':0,
 'frozen_labels_sha256':freeze['labels_sha256'],
 'windows':len(rows),'unique_window_ids':len({r['window_id']for r in rows}),
 'source_groups':len({r['game']for r in rows}),
 'splits':dict(Counter(r['split']for r in rows)),
 'horizons_ms':dict(Counter(str(r['horizons_ms'])for r in rows)),
 'anchor_ms':dict(Counter(r['anchor_ms']for r in rows)),
 'tools':dict(Counter(r['receipt']['tool']for r in rows)),
 'candidate_repeat_fields_present':sum(any('repeat' in k for k in r['receipt'])for r in rows),
 'noop_repeat_true':sum(r['no_input_receipt']['repeat_identical']for r in rows),
 'states_by_game_seed_anchor_pre':len(groups),
 'states_with_over_four_candidate_rows':sum(len(g)>4 for g in groups.values()),
 'max_candidates_in_state':max(map(len,groups.values())),
 'source_sha_overlap_train_validation':sorted({r['source_sha256']for r in rows if r['split']=='train'}&{r['source_sha256']for r in rows if r['split']=='development_validation'}),
 'pre_hash_overlap_train_validation':len({r['pre']for r in rows if r['split']=='train'}&{r['pre']for r in rows if r['split']=='development_validation'}),
 'blind_arm_counts':dict(Counter(r['action_arm']for r in key)),
 'blind_Y_ids':[r['review_id']for r in key if r['action_arm']=='Y'],
 'delayed_proxy_game_counts':dict(Counter(r['game']for r in key if r['stratum_proxy']=='delayed_candidate')),
 'background_proxy_score_values':sorted({r['effect_score']for r in key if r['stratum_proxy']=='moving_no_input_control'}),
 'selector_counterexamples': {
    'event_index_not_grid':{'input':irregular,'actual':checkpoint(irregular),'expected':'No anchor is 3-5 four-frame grids before frame 405'},
    'duplicate_frame_across_types':{'input':duplicate,'actual':checkpoint(duplicate),'expected':'Deduplicate by actual checkpoint identity and retain multi-tags'},
    'early_event_with_no_verified_effect':{'input':nonstall,'actual':checkpoint(nonstall),'expected':'A frame-4 event alone does not establish 25-second stall'},
    'alternating_no_effect':{'input':same_action,'actual':checkpoint(same_action),'expected':'ABAB is not detected although the Argon proposal includes alternating actions'}
 }
}
raw=subprocess.check_output([sys.executable,str(PACK/'score_annotations.py'),str(PACK/'review-key.json'),str(ROOT/'model-assisted-blind-labels.jsonl'),'--pilot'],text=True)
(ROOT/'existing-scorer-pilot-output.jsons').write_text(raw)
decoder=json.JSONDecoder()
values=[]
while raw.strip():
    raw=raw.lstrip(); obj,pos=decoder.raw_decode(raw);values.append(obj);raw=raw[pos:]
result['model_assisted_summary']=values[0]
result['existing_scorer_folds']=values[1]
(ROOT/'calibration-audit-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))

