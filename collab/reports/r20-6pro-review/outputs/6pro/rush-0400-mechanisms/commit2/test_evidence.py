import json
import hashlib
import time
import unittest
from types import SimpleNamespace as S
import numpy as np
from evidence import EvidenceLedger, be_frame_hashes


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.h = EvidenceLedger()
        self.im = np.zeros((80,112,3), dtype=np.int16)
        self.crop = (0,0,640,480)
        original = self.h.observe
        def with_exact_frames(obs, pixels, crop, *args, **kwargs):
            # A CPU fixture explicitly supplies every synthetic frame; production
            # supplies SDK obs.frames/history hashes and never fills missing ones.
            if 'frame_hashes' not in kwargs:
                digest=hashlib.sha256(pixels.tobytes()).hexdigest()
                kwargs['frame_hashes']={f:digest for f in range(max(0,obs.frame-3),obs.frame+1)}
            kwargs.setdefault('buttons',((500,500,450,450,550,550),))
            return original(obs,pixels,crop,*args,**kwargs)
        self.h.observe = with_exact_frames
        for f in range(0,29,4):
            self.h.observe(self.obs(f), self.im, self.crop)

    def obs(self, frame, tool='skip', left=0., **kw):
        receipt = dict(frame=frame, received_frame=frame-1, tool=tool, ok=True, dropped=[])
        receipt.update(kw.pop('receipt', {}))
        return S(frame=frame, info=kw.pop('info',{'grid_frames':4}), last_action=receipt,
                 program_left_s=left, held=kw.pop('held',{}), **kw)

    def begin(self, frame=28, cmd='click 500 500', op=None, tool='click'):
        op = op or {'op':'click','xy':[500,500]}
        self.h.begin(self.obs(frame),S(tool=tool),[op],cmd)

    def trial(self, sent=28, after=None):
        self.begin(sent)
        self.h.observe(self.obs(sent+4,'click',.1),self.im,self.crop)
        return self.h.observe(self.obs(sent+8),self.im if after is None else after,self.crop)

    def test_two_noeffect_cooldown_and_expiry(self):
        a = self.trial()
        self.assertEqual(a['attributable_action_effect'],'NO_EFFECT')
        self.assertFalse(self.h.cooling)
        b = self.trial(36)
        self.assertTrue(self.h.blocked('click 500 500'))
        self.assertEqual(list(self.h.cooling.values()),[84])
        self.assertEqual(self.h.buttons,())  # hidden on the SAME classified observation
        for f in range(48,85,4): self.h.observe(self.obs(f),self.im,self.crop)
        self.assertFalse(self.h.cooling)

    def test_global_release_at_thirty_grids(self):
        self.h.cooling[(1,1)] = 1000
        self.h.bad['x'] = 2
        for f in range(32,121,4): self.h.observe(self.obs(f),self.im,self.crop)
        self.assertEqual(self.h.cooling,{})
        self.assertEqual(self.h.bad,{})

    def test_missing_receipt_is_unknown(self):
        self.begin()
        r=self.h.observe(self.obs(32,'click',receipt={'received_frame':None}),self.im,self.crop)
        self.assertEqual(r['attributable_action_effect'],'INSUFFICIENT_EVIDENCE')
        self.assertFalse(self.h.bad)

    def test_dropped_does_not_count(self):
        self.begin(); self.h.observe(self.obs(32,'click',.1),self.im,self.crop)
        r=self.h.observe(self.obs(36,receipt={'dropped':[{'code':'relaunch'}]}),self.im,self.crop)
        self.assertFalse(r['completed']); self.assertFalse(self.h.cooling)

    def test_active_program_is_not_completed(self):
        self.begin(); self.h.observe(self.obs(32,'click',.2),self.im,self.crop)
        self.h.observe(self.obs(36,left=.1),self.im,self.crop)
        self.assertIsNotNone(self.h.pending)
        self.assertIsNone(self.h.result)

    def test_crop_and_epoch_boundaries_are_unknown(self):
        for boundary in ['crop','epoch']:
            self.setUp(); self.begin(); self.h.observe(self.obs(32,'click',.1),self.im,self.crop)
            r=self.h.observe(self.obs(36,info={'grid_frames':4,'scene_epoch':1} if boundary=='epoch' else {'grid_frames':4}),
                             self.im,(0,0,320,240) if boundary=='crop' else self.crop)
            self.assertEqual(r['attributable_action_effect'],'INSUFFICIENT_EVIDENCE')
            self.assertFalse(self.h.baselines)

    def test_unrelated_pixel_response_is_not_effect(self):
        moved=self.im.copy(); moved[10:20,30:40]=255
        r=self.trial(after=moved)
        self.assertGreater(r['visual_response'],0)
        self.assertEqual(r['attributable_action_effect'],'INSUFFICIENT_EVIDENCE')

    def test_missing_intermediate_frames_is_unknown(self):
        self.begin();self.h.observe(self.obs(32,'click',.1),self.im,self.crop)
        r=self.h.observe(self.obs(36),self.im,self.crop,frame_hashes={36:'end-only'})
        self.assertEqual(r['attributable_action_effect'],'INSUFFICIENT_EVIDENCE')
        self.assertFalse(self.h.bad)
        self.assertFalse(r['frame_coverage']['full'])

    def test_conflicting_sdk_frames_are_missing(self):
        obs=S(info={'fps':20},frame=8,image=b'frame8',history=[(.2,b'frame4')],
              frames=[(.2,b'conflicting4'),(.25,b'frame5'),(.3,b'frame6'),(.35,b'frame7'),(.4,b'frame8')])
        hashes=be_frame_hashes(obs)
        self.assertIsNone(hashes[4])
        self.assertEqual({k for k,v in hashes.items() if v},{5,6,7,8})

    def test_cross_observation_hash_conflict_cannot_resurrect(self):
        self.begin();self.h.observe(self.obs(32,'click',.1),self.im,self.crop)
        digest=hashlib.sha256(self.im.tobytes()).hexdigest()
        r=self.h.observe(self.obs(36),self.im,self.crop,
                         frame_hashes={32:'contradiction',33:digest,34:digest,35:digest,36:digest})
        self.assertEqual(r['attributable_action_effect'],'INSUFFICIENT_EVIDENCE')
        self.assertNotIn(32,self.h._hashes)
        self.h.observe(self.obs(40),self.im,self.crop,frame_hashes={32:digest,37:digest,38:digest,39:digest,40:digest})
        self.assertNotIn(32,self.h._hashes)

    def test_transient_return_to_same_endpoint_is_unknown(self):
        self.begin();self.h.observe(self.obs(32,'click',.1),self.im,self.crop)
        digest=hashlib.sha256(self.im.tobytes()).hexdigest()
        r=self.h.observe(self.obs(36),self.im,self.crop,
                         frame_hashes={33:digest,34:'visible-transient',35:digest,36:digest})
        self.assertEqual(r['attributable_action_effect'],'INSUFFICIENT_EVIDENCE')
        self.assertFalse(self.h.bad)

    def test_dynamic_background_does_not_mask_stronger_same_roi_action(self):
        dim=self.im.copy();dim[4:8,4:8]=30
        bright=self.im.copy();bright[4:8,4:8]=255
        self.h.baselines.clear()
        # Reproduce the old mask-union failure: same 4x4 ROI, unlike amplitude.
        self.h.baselines.extend([(12,16,self.im,dim,self.h.epoch,self.crop,False),
                                 (20,24,self.im,dim,self.h.epoch,self.crop,False)])
        r=self.trial(after=bright)
        self.assertEqual(r['attributable_action_effect'],'INSUFFICIENT_EVIDENCE')
        self.assertFalse(self.h.bad)

    def test_direction_requires_background(self):
        self.h.baselines.clear()
        self.begin(cmd='tap ArrowRight',op={'op':'tap','key':'ArrowRight','n':1},tool='press_key')
        self.h.observe(self.obs(32,'press_key',.1),self.im,self.crop,(10,10,1))
        moved=self.im.copy(); moved[10:15,20:25]=255
        r=self.h.observe(self.obs(36),moved,self.crop,(20,10,1))
        self.assertEqual(r['attributable_action_effect'],'INSUFFICIENT_EVIDENCE')
        self.assertEqual(self.h.dirs,())

    def test_direction_with_calibrated_witness(self):
        self.begin(cmd='tap ArrowRight',op={'op':'tap','key':'ArrowRight','n':1},tool='press_key')
        self.h.observe(self.obs(32,'press_key',.1),self.im,self.crop,(10,10,1))
        moved=self.im.copy(); moved[10:15,20:25]=255
        r=self.h.observe(self.obs(36),moved,self.crop,(20,10,1))
        self.assertEqual(r['attributable_action_effect'],'EFFECT')
        self.assertEqual(self.h.dirs,('ArrowRight',))

    def test_stale_background_evicted(self):
        self.h.frame = 1000
        self.h.observe(self.obs(1000),self.im,self.crop)
        self.assertFalse(self.h.baselines)

    def test_macro_ack_cursor_and_stop(self):
        self.h.macro=dict(commands=['click 500 500']*3,index=0,seq=None,until=200)
        self.begin(); self.h.observe(self.obs(32,'click',.1),self.im,self.crop)
        self.assertEqual(self.h.macro['index'],0)
        r=self.h.observe(self.obs(36),self.im,self.crop)
        self.assertEqual(r['attributable_action_effect'],'NO_EFFECT')
        self.assertIsNone(self.h.macro); self.assertIn('blocked',self.h.handoff)

    def test_missing_baseline_keeps_completed_macro_cursor(self):
        self.h.baselines.clear()
        self.h.macro=dict(commands=['click 500 500']*3,index=0,seq=None,until=200)
        self.trial()
        self.assertEqual(self.h.macro['index'],1)
        self.assertFalse(self.h.handoff)
        self.assertFalse(self.h.bad)


if __name__ == '__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(EvidenceTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({'evidence_state':'CPU 功能验证','tests':result.testsRun,
                      'failures':len(result.failures),'errors':len(result.errors)}))
    raise SystemExit(not result.wasSuccessful())
