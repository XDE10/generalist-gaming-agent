"""[CPU 功能验证] Synthetic negative controls for the modal transition gate."""
import os
import io
import re
import types
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

n={'os':os,'re':re,'io':io,'np':np,'Image':Image}
exec((Path(__file__).parent/'evidence.py').read_text(),n)
exec((Path(__file__).parent/'modal_runtime.py').read_text(),n)
Gate=n['ModalGate'];Ledger=n['EvidenceLedger']

class ModalTests(unittest.TestCase):
    def setUp(self):
        self.h=Ledger(1);self.h.frame=40
        self.g=Gate();self.a=np.zeros((80,112,3),np.int16)
        self.crop=(0,0,112,80)
        self.g.previous=(self.a.copy(),self.crop)
        self.g.armed_epoch=1;self.g.armed_frame=4
        self.g.count=6
        self.g.capture_request(self.h,2.0)
        self.g.advice('SCREEN_STATE: DEFEAT',self.h,2.0)
        self.obs=types.SimpleNamespace(frame=44,program_left_s=0,held={'keys':[],'buttons':[]},
                                       last_action={'ok':True,'dropped':[],'tool':'skip'},info={})

    def test_all_conditions_accept_at_completed_boundary(self):
        self.assertTrue(self.g.eligible(self.h,self.obs))

    def test_no_hint_unknown_or_playing_never_restarts(self):
        for text in ('SCREEN_STATE: UNKNOWN','SCREEN_STATE: PLAYING','SCREEN: game over'):
            self.g.advice(text,self.h,2.0)
            self.assertFalse(self.g.eligible(self.h,self.obs))

    def test_program_not_interrupted(self):
        self.obs.program_left_s=.01
        self.assertFalse(self.g.eligible(self.h,self.obs))

    def test_pending_window_not_interrupted(self):
        self.h.pending={'seq':1}
        self.assertFalse(self.g.eligible(self.h,self.obs))

    def test_staleness_is_from_request_not_reply(self):
        self.h.frame=130
        self.g.advice('SCREEN_STATE: DEFEAT',self.h,2.0)
        self.obs.frame=144
        self.assertFalse(self.g.eligible(self.h,self.obs))

    def test_small_modal_disappearance_invalidates_hint(self):
        changed=self.a.copy();changed[:30,:30]=255
        self.g.previous=changed,self.crop  # <45% jump still cannot reuse old hint
        self.assertFalse(self.g.eligible(self.h,self.obs))

    def test_wrong_request_or_crop_or_epoch_rejected(self):
        self.g.advice('SCREEN_STATE: DEFEAT',self.h,3.0)
        self.assertFalse(self.g.eligible(self.h,self.obs))
        self.g.advice('SCREEN_STATE: DEFEAT',self.h,2.0)
        self.h.epoch=2
        self.assertFalse(self.g.eligible(self.h,self.obs))

    def test_insufficient_evidence_resets_completed_streak(self):
        self.h.result=dict(seq=1,scene_epoch=1,completed=True,input_accepted=True,
                           attributable_action_effect='INSUFFICIENT_EVIDENCE')
        self.g.observe(self.h,self.obs,self.a,self.crop)
        self.assertEqual(self.g.count,0)

    def test_release_requires_exact_receipt_and_no_held_inputs(self):
        self.g.release_sent=(40,'wait')
        self.obs.last_action={'tool':'wait','ok':True,'received_frame':41,'frame':44}
        self.assertTrue(self.g.released(self.obs))
        self.obs.held['keys']=['ArrowUp']
        self.assertFalse(self.g.released(self.obs))
        self.assertIsNone(self.g.release_sent)

    def test_leaving_modal_stops_followup_probes(self):
        self.g.release_view=self.a.copy(),self.crop
        def picture(array):
            buf=io.BytesIO();Image.fromarray(array.astype(np.uint8)).save(buf,format='JPEG')
            return types.SimpleNamespace(image=buf.getvalue())
        self.assertTrue(n['_md_same_release_view'](self.g,picture(self.a)))
        playing=self.a.copy();playing[10:60,10:60]=255
        self.assertFalse(n['_md_same_release_view'](self.g,picture(playing)))

if __name__=='__main__': unittest.main(verbosity=2)
