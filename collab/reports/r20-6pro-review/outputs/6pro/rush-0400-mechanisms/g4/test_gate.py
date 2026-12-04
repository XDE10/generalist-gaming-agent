"""[CPU 功能验证] Synthetic schema tests; generated scores are not experiment results."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from common import GAMES,SCORE_GAMES,SEEDS,canonical_sha,descriptor,flags,normalized,write_json
from evaluate_gate import evaluate
from run_pair import jobs


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.h='a'*64
        common=self.root/'cpu-fixture.json';write_json(common,{'scope':'synthetic schema fixture, no actual performance claims'})
        self.cpu=dict(candidate_notebook_sha256='c'*64,factor_flags=flags(['eyes']),
                      all_independence_tests_passed=True,unknown_never_penalized=True,no_midprogram_cut=True,
                      stale_reply_rejected=True,eyes_full_p95_ms=1.1,eyes_profile_scope='full_incremental_host_path',
                      evidence={k:descriptor(common,self.root) for k in ('common','independence','eyes')})
        score_values={'survivor_draft':(2050,2100,1800),'crate_vault':(500,600,900),
                      'sigil_deck':(12,28,700),'blarglike':(4,6,20),'asteroid':(1050,1300,2000),
                      'cavebots':(None,None,None)}
        self.rows=[]
        for job in jobs():
            arm,game=job['arm'],job['game'];source='b' if arm=='baseline' else 'c'
            raw=score_values[game][arm!='baseline'];ref=score_values[game][2]
            spec={'method':'clipped_linear','floor':0,'reference':ref,'direction':'maximize'} if ref else None
            row=dict(evidence_state='开发对照',**job,run_id=job['pair_id']+'/'+arm,source_sha=source*40,
                     notebook_sha256=source*64,agent_sha256=source*64,source_dirty=False,
                     factor_flags=flags(['eyes'],arm=='baseline'),model_manifest_sha256=self.h,
                     wheel_manifest_sha256=self.h,harness_sha='d'*40,gpu_uuid='GPU-synthetic',gpu_name='synthetic GPU fixture',
                     coach_think=2000,coach_output_tokens=1000,coach_max_tokens=3000,sampling_config_sha256=self.h,
                     model_settings={'family':'Qwen3.8-Flash-Next','weights':'W4A16','drafting':'NEXTN'},
                     trace_config_sha256=self.h,sample_routing=False,frames=12000,actual_frames=12000,fps=20,cadence=4,
                     eligible_grids=2999,missed_grids=100,steps=2899,completed=True,errors=0,missing_evidence=[],
                     raw_best=raw,normalized=normalized(raw,spec),score_metric='score',score_unit='synthetic-points',
                     score_source='audited_evaluator',normalization_spec=spec,normalization_spec_sha256=canonical_sha(spec),
                     normalized_games=list(SCORE_GAMES),game_source_sha256=self.h,max_running_requests=2,concurrent_games=1,
                     cache_policy='persistent_server_counterbalanced',unknown_penalties=0,midprogram_cuts=0,
                     stale_reply_attaches=0,modal_false_positives=0,confirmed_defeat_opportunities=0,recovered_confirmed_defeats=0)
            directory=self.root/job['pair_id']/arm;directory.mkdir(parents=True)
            write_json(directory/'manifest.json',{'run_id':row['run_id']})
            write_json(directory/'trace.json',{'run_id':row['run_id'],'synthetic':True})
            write_json(directory/'score.json',dict(run_id=row['run_id'],status='VERIFIED' if ref else 'EXCLUDED_BY_PREREGISTERED_CONTRACT',
                        **{k:row[k] for k in ('raw_best','score_metric','score_unit','score_source')}))
            write_json(directory/'safety.json',dict(run_id=row['run_id'],status='VERIFIED',
                        **{k:row[k] for k in ('unknown_penalties','midprogram_cuts','stale_reply_attaches','modal_false_positives',
                                           'confirmed_defeat_opportunities','recovered_confirmed_defeats')}))
            row['artifacts']={name:descriptor(directory/file,self.root) for name,file in
                 (('manifest','manifest.json'),('timing_trace','trace.json'),('causal_trace','trace.json'),
                  ('score_audit','score.json'),('safety_audit','safety.json'))}
            self.rows.append(row)
    def gate(self,rows=None,cpu=None):
        return evaluate(self.rows if rows is None else rows,self.cpu if cpu is None else cpu,['eyes'],'combined',self.root)
    def test_valid_synthetic_contract_and_explicit_five_game_denominator(self):
        result=self.gate()
        self.assertTrue(result['eligible_for_official_packaging'],result['errors'])
        self.assertEqual(result['expected_score_pairs'],10)
        self.assertFalse(result['cavebots_score_included'])
    def test_nan_score_rejected(self):
        rows=copy.deepcopy(self.rows);rows[1]['raw_best']=float('nan')
        self.assertFalse(self.gate(rows)['eligible_for_official_packaging'])
    def test_nan_cpu_profile_rejected(self):
        cpu=copy.deepcopy(self.cpu);cpu['eyes_full_p95_ms']=float('nan')
        self.assertFalse(self.gate(cpu=cpu)['eligible_for_official_packaging'])
    def test_rolling_source_rejected(self):
        rows=copy.deepcopy(self.rows);rows[1]['source_sha']='e'*40
        self.assertIn('rolling source/config within arm: combined',self.gate(rows)['errors'])
    def test_hash_tampering_rejected(self):
        entry=self.rows[0]['artifacts']['causal_trace'];(self.root/entry['path']).write_text('tampered')
        self.assertFalse(self.gate()['eligible_for_official_packaging'])
    def test_pair_gpu_mismatch_rejected(self):
        rows=copy.deepcopy(self.rows);rows[1]['gpu_uuid']='GPU-different'
        self.assertTrue(any('confounded gpu_uuid' in s for s in self.gate(rows)['errors']))
    def test_h100_rejected(self):
        rows=copy.deepcopy(self.rows);rows[1]['gpu_name']='NVIDIA H100'
        self.assertFalse(self.gate(rows)['eligible_for_official_packaging'])
    def test_coach_total_budget_is_3000_not_2000(self):
        rows=copy.deepcopy(self.rows)
        for row in rows: row['coach_max_tokens']=2000
        self.assertFalse(self.gate(rows)['eligible_for_official_packaging'])
    def test_missing_cave_episode_still_rejected(self):
        rows=[r for r in self.rows if not (r['game']=='cavebots' and r['arm']=='combined' and r['seed']==42)]
        self.assertFalse(self.gate(rows)['eligible_for_official_packaging'])
    def test_single_eyes_factor_does_not_need_rtc_performance_pass(self):
        cpu=copy.deepcopy(self.cpu);cpu.update(rtc_missed=27,rtc_non_skip=14,server_slot_reclaimed=False)
        self.assertTrue(self.gate(cpu=cpu)['eligible_for_official_packaging'])
    def test_declared_denominator_cannot_change_per_row(self):
        rows=copy.deepcopy(self.rows);rows[1]['normalized_games']=list(GAMES)
        self.assertFalse(self.gate(rows)['eligible_for_official_packaging'])
    def test_boolean_score_not_numeric(self):
        rows=copy.deepcopy(self.rows);rows[1]['raw_best']=True
        self.assertFalse(self.gate(rows)['eligible_for_official_packaging'])
    def test_wrong_cpu_artifact_rejected(self):
        cpu=copy.deepcopy(self.cpu);cpu['candidate_notebook_sha256']='e'*64
        self.assertFalse(self.gate(cpu=cpu)['eligible_for_official_packaging'])
    def test_schedule_is_24_counterbalanced_episodes(self):
        schedule=jobs();self.assertEqual(len(schedule),24)
        for game in GAMES:
            a=next(r for r in schedule if r['game']==game and r['seed']==42)
            b=next(r for r in schedule if r['game']==game and r['seed']==314159)
            self.assertEqual(a['pair_order'],list(reversed(b['pair_order'])))


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(GateTests))
    write_json(Path(__file__).with_name('gate-tests.json'),{'evidence_state':'CPU 功能验证','scope':'synthetic schema/NaN/hash/identity/denominator rejection; no GPU/browser execution',
                 'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'passed':result.wasSuccessful()})
    raise SystemExit(0 if result.wasSuccessful() else 1)
