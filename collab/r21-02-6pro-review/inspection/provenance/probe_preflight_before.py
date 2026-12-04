"""Entirely synthetic schema negatives; this does not create release evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'review-fixes'))
spec=importlib.util.spec_from_file_location('preflight_initial',Path(__file__).parent/'preflight_initial.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
SHA='a'*64

def packet():
    profiles={}
    for name in ('small','worst'):
        profiles[name]={'registered_sample_count':270,'registered_warm_count':260,'registered_workload_sha256':'c'*64,
            'raw_samples':[{'sample_id':i,'workload_sha256':'c'*64,'both_branches_executed':True,
                            'temperature':'cold' if i<10 else 'warm','total_ms':1.0} for i in range(270)]}
    frames=list(range(4,240,4))
    asset_ids=[f'synthetic-{i:03}' for i in range(68)]
    return {'candidate_sha256':SHA,'candidate_origin':'independent_R21_review_build','commit':'b'*40,
        'environment':m.REQUIRED_ENV.copy(),'coach_think':2000,'c3':0,'runner_sha256':'c'*64,'registered_runner_sha256':'c'*64,
        'registered_paired_fixture_sha256':'d'*64,'registered_rtc_fixture_sha256':'e'*64,'registered_development_manifest_sha256':'f'*64,
        'behavior14':[{'id':i,'candidate_sha256':SHA,'passed':True,'real_entry':True,'assertion_count':1} for i in range(1,15)],
        'paired_path':{'measurement_scope':'complete_perception_paired_path','candidate_sha256':SHA,'fixture_sha256':'d'*64,'profiles':profiles},
        'rtc59':{'candidate_sha256':SHA,'fixture_sha256':'e'*64,'injected_actor_latency_ms':350,'registered_nonterminal_grid_frames':frames,
                 'rows':[{'frame':i,'state':'called','active_program_coverage':False,'agent_step_ms':5,'action_tool':'skip'} for i in frames]},
        'snapshots68':{'candidate_sha256':SHA,'manifest_sha256':'f'*64,'approved_asset_ids':asset_ids,
            'rows':[{'asset_id':a,'source':'synthetic_batch2:S37_prism_match3','resolved_path':'/synthetic/'+a+'.png',
                     'sha256':'a'*64,'admission_verified':True,'candidate_count':1} for a in asset_ids]},
        'no_route_and_admission':{k:{'independently_reviewed':True,'passed':True,'evidence_sha256':'a'*64}
                 for k in ('candidate','runner','dependency_closure','archive','development_admission','b_plan')}}

if __name__=='__main__':
    cases=[]
    def case(name,edit):
        p=packet();edit(p);r=m.validate(p,SHA)
        cases.append({'case':name,'expected':'BLOCK','observed':r['decision']})
    case('no_independent_registration',lambda p:None)
    case('nonhex_commit',lambda p:p.update(commit='z'*40))
    def shrink(p):
        for v in p['paired_path']['profiles'].values():
            v.update(registered_sample_count=1,registered_warm_count=1,
                     raw_samples=[dict(v['raw_samples'][10],sample_id=0)])
    case('one_sample_self_registration',shrink)
    def shifted(p):
        p['rtc59']['registered_nonterminal_grid_frames']=[x+1 for x in p['rtc59']['registered_nonterminal_grid_frames']]
        for row in p['rtc59']['rows']:row['frame']+=1
    case('wrong_59_grid_schedule',shifted)
    def cold_swap(p):
        samples=p['paired_path']['profiles']['worst']['raw_samples']
        for i in range(10):samples[i]['temperature']='warm'
        for i in range(260,270):samples[i].update(temperature='cold',total_ms=1000)
    case('reclassified_slow_samples_as_cold',cold_swap)
    result={'scope':'synthetic schema-negative unit probes only; not candidate measurements','cases':cases}
    (Path(__file__).parent/'preflight_before.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
