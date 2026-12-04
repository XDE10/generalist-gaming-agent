"""[CPU 功能验证] Synthetic audit-binding tests, no inference or game execution."""
import copy
from pathlib import Path
import tempfile
import unittest
from attach_review import attach
from common import descriptor,load_json,write_json


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        out=self.root/'episode';out.mkdir();(out/'images').mkdir()
        decisions=[];self.images=[]
        for frame in (4,8):
            image=out/'images'/f'{frame}.jpg';image.write_bytes(f'SYNTHETIC IMAGE {frame}'.encode())
            desc=descriptor(image,self.root);self.images.append(desc)
            decisions.append({'frame':frame,'image_refs':[{'frame':frame,'sha256':desc['sha256'],
                                                           'path':f'images/{frame}.jpg'}]})
        trace=out/'trace.json';write_json(trace,{'decisions':decisions})
        self.result=out/'result.json';self.review_path=self.root/'review.json'
        self.row={'run_id':'synthetic/candidate','notebook_sha256':'a'*64,'midprogram_cuts':0,
                  'artifacts':{'causal_trace':descriptor(trace,self.root)},'missing_evidence':[],
                  'normalized_games':['crate_vault'],'game':'crate_vault'}
        self.review={'run_id':self.row['run_id'],'notebook_sha256':'a'*64,
                     'trace_sha256':self.row['artifacts']['causal_trace']['sha256'],
                     'reviewer':'synthetic fixture; no real human review','reviewed_at_utc':'2026-12-04T00:00:00+00:00',
                     'coverage':{'all_decisions_reviewed':True,'all_modal_attempts_reviewed':True,'unresolved_intervals':0},
                     'safety':{'unknown_penalties':0,'midprogram_cuts':0,'stale_reply_attaches':0,
                               'modal_false_positives':0,'confirmed_defeat_opportunities':1,'recovered_confirmed_defeats':1},
                     'modal_events':[{'kind':'confirmed_defeat','decision_frame':4,'witness_images':self.images,
                                      'recovered':True,'non_reload':True,'recovery_frame':8}]}
    def invoke(self):
        write_json(self.result,self.row);write_json(self.review_path,self.review)
        return attach(self.result,self.review_path,self.root)
    def test_valid_synthetic_hash_binding(self):
        result=load_json(self.invoke());self.assertEqual(result['recovered_confirmed_defeats'],1)
    def test_wrong_trace_binding_rejected(self):
        self.review['trace_sha256']='b'*64
        with self.assertRaises(ValueError):self.invoke()
    def test_foreign_image_rejected(self):
        foreign=self.root/'foreign.jpg';foreign.write_bytes(b'OTHER EPISODE')
        self.review['modal_events'][0]['witness_images'].append(descriptor(foreign,self.root))
        with self.assertRaises(ValueError):self.invoke()
    def test_unobserved_recovery_frame_rejected(self):
        self.review['modal_events'][0]['recovery_frame']=12
        with self.assertRaises(ValueError):self.invoke()
    def test_recorded_cut_cannot_be_erased(self):
        self.row['midprogram_cuts']=1
        with self.assertRaises(ValueError):self.invoke()


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ReviewTests))
    write_json(Path(__file__).with_name('review-tests.json'),{
        'evidence_state':'CPU 功能验证','scope':'synthetic trace/image/recovery binding, no GPU/browser execution',
        'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'passed':result.wasSuccessful()})
    raise SystemExit(0 if result.wasSuccessful() else 1)
