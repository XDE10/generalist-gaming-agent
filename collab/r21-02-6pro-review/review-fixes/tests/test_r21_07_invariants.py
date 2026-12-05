"""Seeded R21-07 consumer/evidence properties; no model, game or asset reads.

Each property runs at least 200 independently generated trials. Explicit checks
survive python -O. Synthetic cycle settlements exercise the consumer state
machines; they do not claim real-game causal evidence or an M1/G4 acceptance.
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import traceback
from types import SimpleNamespace as S

import numpy as np
from PIL import Image

from runtime_loader import Action, Observation, TOOLS, cleanup, load_notebook, new_agent
from test_g23 import coach_ui_contract, coach_ui_negative_mutations


SEED = 210707
INFO = dict(fps=20, grid_frames=4, scene_epoch=0, reset_epoch=0, width=112, height=80)
CROP = (0, 0, 112, 80)
C2_DELIVERY_FIELDS = frozenset({
    '_r21_evidence_history', '_r21_coach_acked', '_r21_coach_convo',
    '_r21_evidence_evicted', '_r21_evidence_evicted_before_ack',
})
# Production bytes are frozen for this test-only migration.  Select the
# extension contract by that independent identity, never by whatever extra
# attributes a candidate happens to expose.
LEDGER_CONTRACT_BY_NOTEBOOK_SHA256 = {
    '5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64': False,  # A
    '06b37a8602f81280dc34e19ed476578d5827edf16321ddd3ed5c72e224de047d': False,  # B0
    'a1637e78589c4f8b07b5f520c717a5bf9cef0303099cefcb671740bb75136c71': False,  # C1
    'ced37260d8700b8fb95ea171a3a81c81d1b3a2b4bd4fff9060ca7b45cd260bdd': True,  # C2
}
DELIVERY_ROW_FIELDS = frozenset({
    'scene_epoch', 'seq', 'crop_box', 'sent_frame', 'effective_frame', 'end_frame',
    'input_accepted', 'visual_response', 'attributable_action_effect',
    'score_or_progress_delta', 'completed', 'command', 'reason',
    'frame_coverage', 'calibration',
})


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def png(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(stream, format='PNG')
    return stream.getvalue()


def state(ns, host, buttons=None):
    cur = np.zeros((80, 112, 3), np.int16)
    tracker = S(view=cur, shift=(0, 0, 0), _be_host=host, static_mask=lambda: None)
    obj = ns['CtlState'](cur, None, {}, 0, 0, '', tracker)
    if buttons is not None:
        obj.ui_buttons = tuple(buttons)
    return obj


def emit(ns, host, command):
    ops = ns['parse_program'](command)
    compiler = ns['Compiler'](112, 80, ns['ToolTable'](TOOLS), None, CROP)
    action = compiler.compile(ops, True)
    check(action.tool != 'skip' and ops, ('not emitted', command))
    host.begin(S(frame=host.frame, info=INFO), action, ops, ns['fmt_program'](ops))
    return ops


def settle(host, effect):
    pending = host.pending
    check(pending is not None, 'settlement has no actual host send')
    host.frame += 8
    pending['start'] = host.frame - 4
    pending['representation_complete'] = True
    host._hashes = {f: 'explicit-synthetic-settlement' for f in range(host.frame-4, host.frame+1)}
    return host.finish(effect, 'synthetic consumer settlement', True)


def canonical(value):
    if isinstance(value, np.ndarray):
        return (str(value.dtype), value.shape, value.tobytes())
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)) or type(value).__name__ == 'deque':
        return tuple(canonical(v) for v in value)
    return value


def decision_context_contract(ns):
    digest = hashlib.sha256(Path(ns['_fixture_source']).read_bytes()).hexdigest()
    check(digest in LEDGER_CONTRACT_BY_NOTEBOOK_SHA256,
          ('unregistered notebook identity for ledger migration', digest))
    enabled = LEDGER_CONTRACT_BY_NOTEBOOK_SHA256[digest]
    helpers = {'_r21_remember_evidence', '_r21_coach_evidence_context',
               '_r21_coach_evidence_ticket', '_r21_ack_coach_evidence'}
    check(helpers.intersection(ns) == (helpers if enabled else set()),
          ('delivery helpers disagree with frozen notebook identity', digest))
    if enabled:
        check(all(callable(ns[name]) for name in helpers)
              and ns['_R21_CONTEXT_HISTORY_LIMIT'] == 12
              and ns['_R21_CONTEXT_BATCH_LIMIT'] == 4,
              'C2 delivery interface or fixed bounds changed')
    return enabled


def ledger_fields_equal(old, new, *, decision_context, where):
    before, after = vars(old), vars(new)
    old_keys, new_keys = set(before), set(after)
    check(not old_keys.intersection(C2_DELIVERY_FIELDS),
          ('baseline unexpectedly contains delivery fields', where))
    check(old_keys <= new_keys, ('original ledger field missing', where, old_keys-new_keys))
    extra = new_keys-old_keys
    check(extra == (C2_DELIVERY_FIELDS if decision_context else set()),
          ('undeclared ledger extension fields', where, sorted(extra)))
    for key in before:
        check(canonical(before[key]) == canonical(after[key]),
              ('original ledger field value drift', where, key))
    if not decision_context:
        check(canonical(before) == canonical(after), ('full ledger value drift', where))
    else:
        history = new._r21_evidence_history
        check(isinstance(history, deque) and history.maxlen == 12 and len(history) <= 12,
              ('delivery history bound', where))
        check(type(new._r21_coach_acked) is set and not new._r21_coach_acked
              and new._r21_coach_convo is None,
              ('pure ledger fixture acquired a Coach owner or acknowledgement', where))
        check(type(new._r21_evidence_evicted) is int
              and type(new._r21_evidence_evicted_before_ack) is int
              and new._r21_evidence_evicted == new._r21_evidence_evicted_before_ack == 0,
              ('short pure-ledger fixture unexpectedly evicted delivery history', where))


def finish_delivery_fixture(host, state='EFFECT', *, accepted=True, completed=True):
    """Exercise actual finish(); this fabricated settlement is not a game score."""
    host.seq += 1
    host.frame += 8
    start = host.frame-4 if accepted else None
    host.pending = dict(seq=host.seq, epoch=host.epoch, crop=host.crop,
        sent=host.frame-8, start=start, command='tap Space',
        ops=[dict(op='tap', key='Space', n=1)], neutral=False,
        calibration=False, representation_complete=True, action_identity=None)
    host._hashes = ({f: 'synthetic-delivery-only' for f in range(start, host.frame+1)}
                    if start is not None else {})
    return host.finish(state, 'synthetic delivery ownership fixture', completed, visual=9, net=3)


def delivery_ownership(ns, trials):
    """Independent, bounded extensions; the original snapshot sequence is untouched."""
    copies = duplicates = rejected_owners = counter_checks = 0
    for trial in range(trials):
        probe, isolated = ns['EvidenceLedger'](trial), ns['EvidenceLedger'](trial)
        probe.crop, probe.frame = list(CROP), 400
        check(probe._r21_evidence_history is not isolated._r21_evidence_history
              and probe._r21_coach_acked is not isolated._r21_coach_acked,
              ('delivery containers shared between ledgers', trial))
        result = finish_delivery_fixture(probe)
        row = probe._r21_evidence_history[0]
        check(set(row) == DELIVERY_ROW_FIELDS, ('delivery row field contract', trial))
        expected = {key: copy.deepcopy(result[key]) for key in DELIVERY_ROW_FIELDS}
        check(canonical(row) == canonical(expected), ('finish projection value drift', trial))
        check(row is not result and row['frame_coverage'] is not result['frame_coverage']
              and row['crop_box'] is not result['crop_box'], ('delivery row aliases result', trial))
        result['command'] = 'caller changed command'
        result['frame_coverage']['full'] = False
        result['frame_coverage']['nested'] = {'values': [trial]}
        result['crop_box'][0] += 7
        check(canonical(row) == canonical(expected), ('result mutation entered history', trial))
        retained_result = copy.deepcopy(result)
        row['command'] = 'history changed command'
        row['frame_coverage']['present'] = -1
        row['crop_box'][1] += 9
        check(canonical(result) == canonical(retained_result)
              and not isolated._r21_evidence_history and not isolated._r21_coach_acked,
              ('history mutation entered result or another ledger', trial))
        before = canonical(list(probe._r21_evidence_history))
        ns['_r21_remember_evidence'](probe)
        check(canonical(list(probe._r21_evidence_history)) == before
              and probe._r21_evidence_evicted == probe._r21_evidence_evicted_before_ack == 0,
              ('duplicate result changed history or counters', trial))
        copies += 1; duplicates += 1

        # A fresh host keeps the deliberately mutated copy-isolation probe out
        # of acknowledgement, capacity and eviction assertions.
        host = ns['EvidenceLedger'](trial)
        host.crop, host.frame = CROP, 400
        agent = S(_be_host=host, convo=object())
        for seq in range(1, 13):
            raw = ('EFFECT', 'NO_EFFECT', 'INSUFFICIENT_EVIDENCE', 'UNKNOWN')[(seq-1) % 4]
            outcome = finish_delivery_fixture(host, raw)
            check(host._r21_evidence_history[-1]['attributable_action_effect'] == raw
                  and outcome['attributable_action_effect'] == raw
                  and host._r21_evidence_history[-1]['score_or_progress_delta'] is None,
                  ('raw effect or unknown score changed', trial, seq))
        check(host._r21_evidence_history.maxlen == 12
              and [r['seq'] for r in host._r21_evidence_history] == list(range(1, 13))
              and host._r21_evidence_evicted == host._r21_evidence_evicted_before_ack == 0,
              ('history exact-capacity boundary', trial))
        ns['_r21_remember_evidence'](host)
        check([r['seq'] for r in host._r21_evidence_history] == list(range(1, 13))
              and host._r21_evidence_evicted == host._r21_evidence_evicted_before_ack == 0,
              ('duplicate at full capacity caused an eviction', trial))
        duplicates += 1
        ns['_r21_coach_evidence_context'](agent)
        ticket = ns['_r21_coach_evidence_ticket'](agent)
        check(ticket[0] is host and ticket[2] is agent.convo
              and ticket[1] == tuple((trial, n) for n in range(1, 5))
              and host._r21_coach_convo is agent.convo and not host._r21_coach_acked,
              ('rendering consumed or misbound Coach evidence', trial))
        finish_delivery_fixture(host)  # Evict unacknowledged event 1.
        check(ns['_r21_ack_coach_evidence'](agent, ticket) is True
              and host._r21_coach_acked == {(trial, n) for n in (2, 3, 4)},
              ('ack included an evicted or not-rendered event', trial))
        check(host._r21_evidence_evicted == host._r21_evidence_evicted_before_ack == 1,
              ('first unacknowledged eviction counters', trial))
        for seq, expected_acked, expected_unacked in (
                (14, {3, 4}, 1), (15, {4}, 1), (16, set(), 1), (17, set(), 2)):
            finish_delivery_fixture(host)
            check([r['seq'] for r in host._r21_evidence_history] == list(range(seq-11, seq+1))
                  and host._r21_evidence_history.maxlen == 12
                  and host._r21_coach_acked == {(trial, n) for n in expected_acked}
                  and host._r21_evidence_evicted == seq-12
                  and host._r21_evidence_evicted_before_ack == expected_unacked,
                  ('eviction ordering, ack pruning or precise counters', trial, seq))
            counter_checks += 1
        ns['_r21_ack_coach_evidence'](agent, ticket)
        check(not host._r21_coach_acked, ('replayed ticket revived expired IDs', trial))
        ns['_r21_coach_evidence_context'](agent)
        current = ns['_r21_coach_evidence_ticket'](agent)
        check(current[1] == tuple((trial, n) for n in range(6, 10)),
              ('new request did not expose oldest unacknowledged retained events', trial))
        check(ns['_r21_ack_coach_evidence'](agent, current) is True
              and host._r21_coach_acked == {(trial, n) for n in range(6, 10)},
              ('current request acknowledgement identity', trial))
        replacement = ns['EvidenceLedger'](trial)
        replacement.crop, replacement.frame = CROP, 400
        for _ in range(12):
            finish_delivery_fixture(replacement)
        agent._be_host = replacement  # Same epoch/sequence values, different owner.
        check(ns['_r21_coach_evidence_ticket'](agent) is None
              and ns['_r21_ack_coach_evidence'](agent, current) is False
              and not replacement._r21_coach_acked
              and host._r21_coach_acked == {(trial, n) for n in range(6, 10)},
              ('old host acknowledged replacement ledger', trial))
        agent._be_host = host
        agent.convo = object()
        check(ns['_r21_coach_evidence_ticket'](agent) is None
              and ns['_r21_ack_coach_evidence'](agent, current) is False
              and host._r21_coach_acked == {(trial, n) for n in range(6, 10)},
              ('old conversation acknowledged current owner', trial))
        ns['_r21_coach_evidence_context'](agent)
        renewed = ns['_r21_coach_evidence_ticket'](agent)
        check(host._r21_coach_convo is agent.convo and not host._r21_coach_acked
              and renewed[1] == current[1] and renewed[2] is agent.convo,
              ('conversation reset failed to replay retained evidence', trial))
        check(ns['_r21_ack_coach_evidence'](agent, renewed) is True
              and host._r21_coach_acked == {(trial, n) for n in range(6, 10)}
              and ns['_r21_ack_coach_evidence'](agent, current) is False,
              ('new owner acknowledgement or old owner rejection', trial))
        rejected_owners += 3
        unknown = finish_delivery_fixture(isolated, 'NO_EFFECT', accepted=False, completed=False)
        check(unknown['attributable_action_effect'] == 'INSUFFICIENT_EVIDENCE'
              and isolated._r21_evidence_history[-1]['attributable_action_effect']
                  == 'INSUFFICIENT_EVIDENCE'
              and isolated._r21_evidence_history[-1]['input_accepted'] is False
              and isolated._r21_evidence_history[-1]['completed'] is False,
              ('unsupported negative was promoted during delivery', trial))
    return dict(trials=trials, result_history_deepcopy_cases=copies,
                exact_duplicate_checks=duplicates, rejected_owner_checks=rejected_owners,
                exact_eviction_counter_checks=counter_checks, history_maxlen=12,
                declaration=list(sorted(C2_DELIVERY_FIELDS)),
                scope='synthetic delivery ownership only; original evidence classification unchanged')


def evidence_exact(old, new, trials):
    rng = np.random.default_rng(SEED)
    threshold_checks = resize_checks = mask_ownership_checks = full_resize_checks = fused_resize_checks = 0
    for i in range(trials):
        shape = (int(rng.integers(1, 91)), int(rng.integers(1, 121)), 3)
        for dtype in (np.uint8, np.int16, np.float32):
            a = rng.integers(0, 256, shape).astype(dtype)
            b = a.copy()
            for delta in (15, 16, 17):
                b[0, 0] = np.asarray((64+delta, 64, 64), dtype=dtype)
                a[0, 0] = 64
                expected = old['EvidenceLedger'].mask(a, b)
                got = new['EvidenceLedger'].mask(a, b)
                check(np.array_equal(expected, got) and bool(got[0, 0]) == (delta > 16),
                      ('mask threshold', i, str(dtype), delta))
                check(old['EvidenceLedger'].same(a, b) == new['EvidenceLedger'].same(a, b),
                      ('same threshold', i, str(dtype), delta))
                threshold_checks += 1
        # Compare the real baseline on the full signed domain, including abs's
        # int16 minimum, mixed dtypes, identity shortcuts and read-only inputs.
        left = rng.integers(-32768, 32768, shape, dtype=np.int16)
        right = rng.integers(-32768, 32768, shape, dtype=np.int16)
        left[0, 0] = (-32768, 0, 0); right[0, 0] = 0
        if i % 3 == 1:
            left = left.astype(np.float32) + .25
        if i % 3 == 2:
            right = left
        left.flags.writeable = False; right.flags.writeable = False
        before = (left.tobytes(), right.tobytes())
        expected = old['EvidenceLedger'].mask(left, right)
        actual = new['EvidenceLedger'].mask(left, right)
        check(actual.dtype == expected.dtype == np.bool_ and actual.tobytes() == expected.tobytes(),
              ('full-domain exact mask', i))
        check(before == (left.tobytes(), right.tobytes()) and not np.shares_memory(actual, left)
              and not np.shares_memory(actual, right), ('mask scratch ownership', i))
        mask_ownership_checks += 1
        w, h = int(rng.integers(8, 501)), int(rng.integers(8, 321))
        pixels = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        crop = (1, 2, w-1, h-1) if i % 2 else None
        for frame in (image, new['_decode_rgb'](png(pixels))):
            expected = old['_evidence_pixels'](frame, crop)
            # Do not let the old helper's representation cache satisfy the new call.
            if hasattr(frame, '_r21_evidence'):
                del frame._r21_evidence
            got = new['_evidence_pixels'](frame, crop)
            check(got.shape == expected.shape == (80, 112, 3) and got.dtype == expected.dtype
                  and got.tobytes() == expected.tobytes(), ('evidence bytes', i, crop))
            resize_checks += 1
        # Exact whole-frame crop and exact-size resize are separately exercised
        # against the baseline, for owned decoded and caller-owned PIL images.
        scale = 1+i % 4
        aligned = rng.integers(0, 256, (80*scale, 112*scale, 3), dtype=np.uint8)
        for frame in (Image.fromarray(aligned), new['_decode_rgb'](png(aligned))):
            for crop in (None, (0, 0, 112*scale, 80*scale)):
                if hasattr(frame, '_r21_evidence'):
                    del frame._r21_evidence
                expected = old['_evidence_pixels'](frame, crop)
                if hasattr(frame, '_r21_evidence'):
                    del frame._r21_evidence
                got = new['_evidence_pixels'](frame, crop)
                check(got.dtype == expected.dtype == np.int16 and got.shape == expected.shape
                      and got.tobytes() == expected.tobytes(), ('whole-crop/exact-resize bytes', i, scale, crop))
                if getattr(frame, '_r21_decoded', False):
                    check(set(frame._r21_evidence) == {crop}, 'whole-frame shortcut changed cache key')
                full_resize_checks += 1
        # Compare genuine JPEG/PNG endpoints with the baseline, including the
        # integer-box fused domain and both known non-equivalent direct-box domains.
        w, h = 641+i % 7, 361+i % 5
        source = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        boxes = (None, (0, 0, w, h), (1, 2, w-3, h-5),
                 (np.int32(3), np.int64(4), np.int32(w-4), np.int64(h-5)),
                 (-1, -2, w+1, h+2), (.5, 1.5, w-.5, h-.5))
        for fmt in ('JPEG', 'PNG'):
            encoded = io.BytesIO(); Image.fromarray(source).save(encoded, format=fmt)
            frame = new['_decode_rgb'](encoded.getvalue())
            for box in boxes:
                if hasattr(frame, '_r21_evidence'): del frame._r21_evidence
                expected = old['_evidence_pixels'](frame, box)
                if hasattr(frame, '_r21_evidence'): del frame._r21_evidence
                original_crop = frame.crop
                if box is not None and box != boxes[4] and box != boxes[5]:
                    def forbidden_crop(*args, **kwargs):
                        raise AssertionError('fused integer reduction copied the full crop')
                    frame.crop = forbidden_crop
                try:
                    got = new['_evidence_pixels'](frame, box)
                finally:
                    frame.crop = original_crop
                check(got.dtype == expected.dtype and got.shape == expected.shape
                      and got.tobytes() == expected.tobytes(), ('fused/fallback pixels', i, fmt, box))
                check(new['_evidence_pixels'](frame, box) is got and not got.flags.writeable,
                      ('fused/fallback cache identity', i, fmt, box))
                fused_resize_checks += 1
    return dict(trials=trials, threshold_checks=threshold_checks, exact_resize_cases=resize_checks,
                full_signed_mask_ownership_cases=mask_ownership_checks,
                full_crop_same_size_resize_cases=full_resize_checks,
                fused_and_domain_fallback_resize_cases=fused_resize_checks,
                threshold_flips=0, evidence_representation='unchanged reduce then bilinear')


def snapshots_exact(old, new, trials):
    decision_context = decision_context_contract(new)
    rng = np.random.default_rng(SEED+1)
    observations = 0
    shared = 0
    settled = 0
    window_checks = spatial_pressure_checks = 0
    retention_buffer = b'R' * (3*1024*1024)
    retention_digest = hashlib.sha256(retention_buffer).hexdigest()
    for i in range(trials):
        a, b = old['EvidenceLedger'](), new['EvidenceLedger']()
        for step in range(16):
            frame = 400+4*step
            pixels = np.full((80, 112, 3), 40, np.int16)
            pixels[20:25, 30:35] = int(rng.choice((40, 55, 56, 57, 80)))
            raw = png(pixels)
            digest = hashlib.sha256(raw).hexdigest()
            obs = Observation(frame, raw, INFO, frame/20,
                dict(tool='skip', ok=True, frame=frame, received_frame=frame-1),
                frames=tuple((f/20, raw) for f in range(frame-3, frame+1)))
            hashes = {f: digest for f in range(frame-3, frame+1)}
            buttons = ((500, 500, 450, 450, 550, 550),)
            a.observe(obs, pixels, CROP, buttons=buttons, frame_hashes=hashes)
            b.observe(obs, pixels, CROP, buttons=buttons, frame_hashes=hashes)
            ledger_fields_equal(a, b, decision_context=decision_context,
                                where=('observation', i, step))
            snapshot = b.previous[1]
            expected = snapshot.tobytes()
            pixels[:] = 233
            check(snapshot.tobytes() == expected and not np.shares_memory(snapshot, pixels)
                  and not snapshot.flags.writeable, ('borrowed snapshot', i, step))
            check(b.idle[-1][1] is snapshot, ('idle did not share endpoint', i, step))
            for baseline in b.baselines:
                if baseline[1] == frame:
                    check(baseline[3] is snapshot, ('baseline did not share endpoint', i, step))
                    shared += 1
            # A repeated raw image may legitimately reuse an older equal snapshot.
            check(np.array_equal(b._spatial_cache[digest][1], snapshot), 'spatial snapshot changed')
            observations += 1
        command = 'click 500 500'
        for ns, host in ((old, a), (new, b)):
            emit(ns, host, command)
        pixels = np.full((80, 112, 3), 40, np.int16)
        raw = png(pixels)
        digest = hashlib.sha256(raw).hexdigest()
        for frame, tool in ((464, 'click'), (468, 'skip')):
            obs = Observation(frame, raw, INFO, frame/20,
                dict(tool=tool, ok=True, frame=464 if tool == 'click' else frame,
                     received_frame=463 if tool == 'click' else frame-1),
                frames=tuple((f/20, raw) for f in range(frame-3, frame+1)))
            hashes = {f: digest for f in range(frame-3, frame+1)}
            a.observe(obs, pixels, CROP, frame_hashes=hashes)
            b.observe(obs, pixels, CROP, frame_hashes=hashes)
            ledger_fields_equal(a, b, decision_context=decision_context,
                                where=('pending observation', i, frame))
            if frame == 464:
                check(b.pending['before'] is b.previous[1] and not b.pending['before'].flags.writeable,
                      'accepted action did not own immutable endpoint')
                pixels[:] = 211
                check(np.all(b.pending['before'] == 40), 'mutation corrupted accepted before endpoint')
                pixels[:] = 40
            observations += 1
        check(b.pending is None and b.result == a.result, 'action did not settle identically')
        settled += 1
        first, last = int(rng.integers(100, 200)), int(rng.integers(220, 260))
        for family in ('constant', 'dynamic', 'missing', 'conflict'):
            hashes = {f: ('same' if family != 'dynamic' or f % 3 else 'different')
                      for f in range(first, last+1)}
            absent = int(rng.integers(first, last+1))
            if family in ('missing', 'conflict'):
                hashes.pop(absent)
            for host in (a, b):
                host._hashes = dict(hashes)
                host._hash_conflicts = {absent} if family == 'conflict' else set()
            for lo, hi in ((first, last), (first, first), (last, last), (last, first-1),
                           (first-1, last), (first, last+1), (absent, absent)):
                check(a._window(lo, hi) == b._window(lo, hi), ('window exactness', i, family, lo, hi))
                window_checks += 1
        # Reuse immutable 3 MiB buffers to exercise below/equal/above the real
        # 24 MiB retention bound without allocating an entire video per trial.
        for count in (int(rng.integers(1, 8)), 8, int(rng.integers(9, 15))):
            frame_ids = rng.choice(np.arange(281, 399), size=count-1, replace=False).tolist()+[400]
            rng.shuffle(frame_ids)
            conflict = next(f for f in range(281, 399) if f not in frame_ids)
            samples = tuple((f/20, retention_buffer) for f in frame_ids+[conflict])
            hashes = {f: retention_digest for f in frame_ids+[conflict]}
            obs = S(frame=400, info=INFO, image=retention_buffer, history=samples, frames=())
            pixels = np.full((80, 112, 3), 40, np.int16)
            left, right = old['EvidenceLedger'](), new['EvidenceLedger']()
            for host in (left, right):
                host._hash_conflicts.add(conflict)
                host._spatial_raw = {f: (retention_digest, retention_buffer) for f in (279, 401, conflict)}
                host._spatial_observe(obs, pixels, CROP, hashes)
            ledger_fields_equal(left, right, decision_context=decision_context,
                                where=('spatial retention', i, count))
            check(list(left._spatial_raw) == list(right._spatial_raw),
                  ('spatial retention/oldest-eviction exactness', i, count))
            expected = right._spatial_cache[retention_digest][1].tobytes()
            pixels[:] = 237
            check(right._spatial_cache[retention_digest][1].tobytes() == expected,
                  ('direct spatial caller aliased retained snapshot', i, count))
            spatial_pressure_checks += 1
    delivery = delivery_ownership(new, trials) if decision_context else dict(enabled=False)
    return dict(trials=trials, observations=observations, shared_baseline_endpoints=shared,
                settled_actions=settled, input_mutation_isolated=True, all_original_ledger_fields_equal=True,
                exact_extra_fields=list(sorted(C2_DELIVERY_FIELDS)) if decision_context else [],
                original_snapshot_ownership_complete=True, delivery_ownership=delivery,
                exact_window_comparisons=window_checks,
                spatial_retention_pressure_cases=spatial_pressure_checks,
                spatial_pressure_bytes=24*1024*1024)


def cache_contract(ns, trials):
    rng = np.random.default_rng(SEED+2)
    obs = S(frame=0)
    hits = misses = 0
    for i in range(trials):
        h, w = int(rng.integers(12, 65)), int(rng.integers(12, 97))
        if h == w:
            w += 1
        pixels = np.full((h, w, 3), 20, np.int16)
        pixels[h//3:2*h//3, w//4:3*w//4] = int(rng.integers(45, 150))
        # Same raw bytes with a different shape was an actual cache-key collision.
        for array in (pixels, pixels.reshape(w, h, 3), pixels.view(np.uint8).reshape(h, 2*w, 3)):
            visual = ns['be_production_ui_visual_id'](obs, array, {})
            expected = ns['be_ui_candidates'](array)
            kwargs = dict(episode=(i, 0, 0), crop=CROP, visual_id=visual)
            actual = ns['be_production_ui_candidates'](array, **kwargs)
            check(not ns['_be_ui_cache_last_hit'], ('shape/dtype key alias', i, array.shape, array.dtype.str))
            check(actual == expected, ('cold cache result', i))
            misses += 1
            cached = ns['be_production_ui_candidates'](array.copy(), **kwargs)
            check(ns['_be_ui_cache_last_hit'] and cached is actual and cached == expected,
                  ('cache hit mismatch', i))
            hits += 1
        ns['be_production_ui_cache_clear']()
    return dict(trials=trials, exact_hits=hits, exact_misses=misses,
                key_includes_shape_dtype=True, cached_geometry_does_not_include_cooling=True)


def coordinate_consumers(ns, trials):
    rng = random.Random(SEED+3)
    wrapper, _ = new_agent(ns, command='')
    q = wrapper.gemma
    q._plan_images = lambda el: [(el, Image.new('RGB', (112, 80)))]
    q._ctl_brief = lambda el: ''
    q._convo_trim = lambda info, el: None
    q.prev_small = np.zeros((54, 96), np.float32)
    kept = removed = negative_ui_checks = 0
    for i in range(trials):
        host = ns['EvidenceLedger']()
        now = 400+4*(i % 20)
        host._release_bucket = now//120
        key = (rng.randrange(29), rng.randrange(29))
        host.cooling[key] = now+40
        points = [(rng.randrange(1000), rng.randrange(1000)) for _ in range(14)]
        # Boundary witnesses: both sides of the same normalized bucket edge.
        points += [(min(999, 35*key[0]+d), min(999, 35*key[1]+d)) for d in (0, 34, 35, 69, 70)]
        boxes = tuple((x, y, max(0, x-9), max(0, y-11), min(999, x+9), min(999, y+11))
                      for x, y in points)
        pixels = np.zeros((80, 112, 3), np.int16)
        obs = Observation(now, b'', INFO, now/20, dict(tool='skip', ok=True))
        host.observe(obs, pixels, CROP, buttons=boxes)
        expected = tuple(b for b in boxes if max(abs(b[0]//35-key[0]), abs(b[1]//35-key[1])) > 1)
        check(host.buttons == expected, ('cooling coordinate drift', i, key))
        kept += len(expected); removed += len(boxes)-len(expected)
        consumer = state(ns, host)
        check(consumer.ui_buttons == tuple(b[:2] for b in expected), 'controller center remapping')
        q._be_host = host
        request = q._plan_request(INFO, now/20, '')
        field = coach_ui_contract(ns, request, host, expected)
        check(field['centers'] == tuple(b[:2] for b in expected[:field['cap']]),
              'Coach and controller current centers or ordering differ')
        negative_ui_checks += coach_ui_negative_mutations(ns, request, host, expected)
        x0, y0 = rng.randrange(100), rng.randrange(100)
        width, height = rng.randrange(1, 2001), rng.randrange(1, 1201)
        box = (x0, y0, x0+width, y0+height)
        compiler = ns['Compiler'](box[2], box[3], ns['ToolTable'](TOOLS), None, box)
        for x, y in points:
            actual = compiler.pix((x, y))
            wanted = (round(x0+x*(width-1)/999), round(y0+y*(height-1)/999))
            check(actual == wanted and x0 <= actual[0] < x0+width and y0 <= actual[1] < y0+height,
                  ('Compiler crop endpoint', i, actual, wanted))
    return dict(trials=trials, kept=kept, cooled=removed, coach_cap=field['cap'],
                coach_ui_contract=field['schema'], negative_ui_mutations_rejected=negative_ui_checks,
                controller_centers_exact=True,
                cooling_units='0..999 normalized 35-unit buckets, Chebyshev bucket radius 1; not physical pixels',
                compiler_mapping='round(crop_origin + normalized*(crop_size-1)/999)')


def sparse_adjacency(ns, trials):
    rng = random.Random(SEED+4)
    edge_count = sparse_edge_count = 0
    for i in range(trials):
        nx, ny = rng.randrange(2, 5), rng.randrange(2, 4)
        px, py = rng.randrange(15, 251), rng.randrange(15, 251)
        x0, y0 = rng.randrange(80), rng.randrange(80)
        pts = [(x0+x*px, y0+y*py) for y in range(ny) for x in range(nx)]
        dx, dy = rng.randrange(1, 51), rng.randrange(1, 51)
        check(max(x for x,y in pts)+dx <= 999 and max(y for x,y in pts)+dy <= 999, 'generator bounds')
        edges = ns['_r4_grid_adjacent_edges'](pts)
        shifted = ns['_r4_grid_adjacent_edges']([(x+dx, y+dy) for x,y in pts])
        check(edges and len(edges) <= 14 and len(set(edges)) == len(edges), 'bounded distinct adjacency')
        check(shifted == [((a[0]+dx, a[1]+dy), (b[0]+dx, b[1]+dy)) for a,b in edges],
              ('translation changed adjacency', i))
        for a, b in edges:
            check((abs(a[0]-b[0]), abs(a[1]-b[1])) in ((px, 0), (0, py)),
                  ('nonadjacent grid pair', i, a, b, px, py))
        explicit = ns['_r4_explicit_adjacent_edges'](pts, pts)
        check(explicit and len(explicit) <= 14, 'explicit same-grid roles lost adjacency')
        for a, b in explicit:
            check((abs(a[0]-b[0]), abs(a[1]-b[1])) in ((px, 0), (0, py)),
                  ('explicit roles skipped a visible cell', i, a, b, px, py))
        edge_count += len(edges)
        # A 14-point sample from a larger filled lattice can only use points it
        # actually observes. A contiguous core supplies genuine board neighbours;
        # remaining coverage points must not be relabelled as inferred cells.
        nx, ny = rng.randrange(5, 21), rng.randrange(5, 21)
        px, py = rng.randrange(15, 45), rng.randrange(15, 45)
        x0, y0 = rng.randrange(50), rng.randrange(50)
        cx, cy = rng.randrange(nx-2), rng.randrange(ny-2)
        core = [(cx+x, cy+y) for y in range(3) for x in range(3)]
        rest = [(x, y) for y in range(ny) for x in range(nx) if (x, y) not in core]
        selected = core+rng.sample(rest, 5)
        supplied = [(x0+x*px, y0+y*py) for x, y in selected]
        sparse = ns['_r4_grid_adjacent_edges'](supplied)
        roles = ns['_r4_explicit_adjacent_edges'](supplied, supplied)
        for family, proposals in (('default', sparse), ('explicit', roles)):
            check(proposals and len(proposals) <= 14, ('sparse sample budget', i, family))
            check(any((abs(a[0]-b[0]), abs(a[1]-b[1])) in ((px, 0), (0, py))
                      for a, b in proposals), ('contiguous core lost all true neighbours', i, family))
            for a, b in proposals:
                check(a in supplied and b in supplied, ('invented unobserved point', i, family))
                check(a[0] == b[0] or a[1] == b[1], ('non-axis sparse edge', i, family))
                between = [p for p in supplied if
                    (a[1] == b[1] == p[1] and min(a[0], b[0]) < p[0] < max(a[0], b[0])) or
                    (a[0] == b[0] == p[0] and min(a[1], b[1]) < p[1] < max(a[1], b[1]))]
                check(not between, ('sparse edge skipped supplied point', i, family, a, b))
            sparse_edge_count += len(proposals)
    return dict(trials=trials, checked_edges=edge_count, pitch_range=[15, 250],
                translations_normalized_units=[1, 50], sparse_14point_edges=sparse_edge_count,
                sparse_14point_board_dimensions=[5, 20], contiguous_core_cells=9,
                claim='visible axis neighbours; contiguous supplied core retains true board adjacency')


def rectangle_projection_geometry(ns, trials):
    """Public output oracle, independent of projection/integral implementation.

    A full expected rectangle must survive other controls' one-row/column
    projection offsets. Merely returning a centre in one half is insufficient.
    Deltas 23..33 respect the existing strict >22 boundary; this does not claim
    a delta-22 recall that would contradict the retained G23 threshold contract.
    """
    detect = ns['be_ui_candidates']
    counts = {}

    def inside(proposal, target, shape):
        h, w = shape[:2]
        x0, y0, x1, y1 = target
        return x0 < proposal[0]*w/999 < x1 and y0 < proposal[1]*h/999 < y1

    def full(proposal, target, shape):
        h, w = shape[:2]
        x0, y0, x1, y1 = target
        expected = (x0*999//w, y0*999//h, x1*999//w, y1*999//h)
        return inside(proposal, target, shape) and tuple(proposal[2:]) == expected

    def outcomes(pixels, targets, case, family, forbidden=False, complete=True):
        actual = detect(pixels)
        check(len(actual) <= 14, ('rectangle candidate bound', family, case))
        for x, y, x0, y0, x1, y1 in actual:
            check(0 <= x0 <= x <= x1 <= 999 and 0 <= y0 <= y <= y1 <= 999,
                  ('rectangle output coordinates', family, case))
        for target in targets:
            oracle = full if complete else inside
            present = any(oracle(proposal, target, pixels.shape) for proposal in actual)
            check(present != forbidden, ('complete rectangle geometry', family, case, target, actual))
        return actual

    families = [(n, line, False) for n in (1, 2) for line in (None, 'row', 'column')]
    families += [(n, line, True) for n in (1, 2) for line in ('row', 'column')]
    for count, internal, strong in families:
        family = f'{"strong" if strong else "low"}_contrast_{count}_{internal or "plain"}'
        # Multiple strong controls can satisfy the retained strict >=3-result
        # early return with legitimate subrectangles. Their interior centres
        # must survive; low controls and single strong controls need full boxes.
        complete = not (strong and count == 2)
        for case in range(trials):
            rng = random.Random(6210700+case)
            h, w = rng.randint(42, 64), rng.randint(64, 96)
            bg = rng.randint(0, 150 if strong else 200)
            pixels = np.full((h, w, 3), bg, np.int16)
            width = rng.randint(max(6, w//9), w//4)
            height = rng.randint(max(4, h//10), h//4)
            top = rng.randint(max(8, h*12//100+2), h-height-4)
            left = rng.randint(3, w//2-width-3)
            targets = []
            for j in range(count):
                x0 = left if j == 0 else rng.randint(w//2+3, w-width-3)
                y0 = top if j == 0 else max(8, min(h-height-3, top+rng.choice((-2,-1,0,1,2))))
                x1, y1 = x0+width, y0+height
                pixels[y0:y1, x0:x1] = bg+(rng.randint(35, 90) if strong else rng.randint(23, 33))
                if internal == 'row':
                    pixels[y0+height//2, x0:x1] = bg
                if internal == 'column':
                    pixels[y0:y1, x0+width//2] = bg
                targets.append((x0, y0, x1, y1))
            outcomes(pixels, targets, case, family, complete=complete)
        counts[family] = dict(trials=trials, controls=count*trials,
                              oracle='exact_full_rectangles' if complete else 'strict_subrectangle_interior_centers')

    family = 'two_strict_one_relaxed_interleaved'
    for case in range(trials):
        rng = random.Random(7210700+case)
        h, w, bg = 64, 96, rng.randint(10, 180)
        pixels = np.full((h, w, 3), bg, np.int16)
        targets = []
        for j in range(3):
            x0, y0 = rng.randint(3+30*j, 8+30*j), rng.randint(10, 45)
            width, height = rng.randint(12, 20), rng.randint(7, 13)
            delta = rng.randint(23, 33) if j == 2 else rng.randint(40, 60)
            pixels[y0:y0+height, x0:x0+width] = bg+delta
            targets.append((x0, y0, x0+width, y0+height))
        outcomes(pixels, targets, case, family)
    counts[family] = dict(trials=trials, exact_full_rectangles=3*trials)

    for orientation in ('row', 'column'):
        family = f'two_internal_{orientation}_negative'
        for case in range(trials):
            rng = random.Random(9210700+case)
            h, w, bg = 64, 96, rng.randint(0, 180)
            pixels = np.full((h, w, 3), bg, np.int16)
            x0, y0 = rng.randint(3, 35), rng.randint(10, 25)
            width, height = rng.randint(15, 40), rng.randint(12, 26)
            pixels[y0:y0+height, x0:x0+width] = bg+rng.randint(23, 33)
            for part in (1, 2):
                if orientation == 'row':
                    pixels[y0+part*height//3, x0:x0+width] = bg
                else:
                    pixels[y0:y0+height, x0+part*width//3] = bg
            outcomes(pixels, [(x0, y0, x0+width, y0+height)], case, family, forbidden=True)
        counts[family] = dict(trials=trials, forbidden_full_rectangles=0)

    family = 'noise_header_solid_body'
    for case in range(trials):
        rng = random.Random(8210700+case)
        h, w = rng.randint(32, 64), rng.randint(40, 96)
        pixels = np.full((h, w, 3), rng.randint(0, 255), np.int16)
        hud = h*12//100
        pixels[:hud] = np.random.default_rng(8210700+case).integers(0, 256, (hud, w, 3))
        check(not detect(pixels), ('header proposal on solid body', family, case))
    counts[family] = dict(trials=trials, false_candidates=0)
    return dict(trials=trials, subfamilies=counts, exact_bbox_oracle=True,
                contrast_interval=[23, 33], strict_relaxed_boundary='delta >22 retained',
                source='independently generated plain rectangles; no asset or game-specific layout')


def cycle_liveness(ns, trials):
    rng = random.Random(SEED+5)
    emissions = shop_emissions = 0
    exact_shop_cooldowns = 0
    for i in range(trials):
        host = ns['EvidenceLedger'](); host.crop = CROP; host.frame = 400
        points = [(100+100*x, 200+100*y) for y in range(2) for x in range(rng.randrange(2, 6))]
        obj = state(ns, host, points)
        budget = len(ns['_r4_grid_adjacent_edges'](points))
        for step in range(3*budget+2):
            command = obj.pair_interact_cycle()
            if host.handoff:
                check(host.handoff == 'r4 pair completed one candidate sweep', host.handoff)
                break
            check(bool(command), ('pair stalled', i, step))
            if step == 0:
                check(obj.pair_interact_cycle() == command and host.seq == 0, 'unsent pair consumed state')
            ops = emit(ns, host, command)
            check(tuple(ops[0]['xy']) in points, 'pair coordinate changed')
            check(obj.pair_interact_cycle() == '', 'pending pair emitted twice')
            settle(host, rng.choice(('EFFECT', 'INSUFFICIENT_EVIDENCE')))
            emissions += 1
        else:
            raise AssertionError(('pair failed finite sweep', i, host._r4))
        st = host._r4['pair']
        check(st.get('attempts', 0) <= budget <= 196 and len(st.get('point_anchors', ())) <= 28,
              ('pair bound', i, st))
        host = ns['EvidenceLedger'](); host.crop = CROP; host.frame = 400
        shops = [(700, 100+90*j) for j in range(rng.randrange(1, 8))]
        obj = state(ns, host, shops)
        primary = 'clicks 400 600 %d' % rng.randrange(1, 21)
        burst = rng.randrange(1, 9)
        require_work = False
        visited = set()
        for step in range((burst+1)*(len(shops)+2)):
            command = obj.work_and_shop_cycle(primary, shop_buttons=shops, work_burst=burst)
            check(bool(command), ('shop stalled', i, step))
            phase = host._r4['shop']['phase']
            if require_work:
                check(command == primary and phase == 'work', 'settled shop did not resume work')
            require_work = False
            check(obj.work_and_shop_cycle(primary, shop_buttons=shops, work_burst=burst) == command,
                  'unsent shop advanced')
            ops = emit(ns, host, command)
            if phase == 'shop':
                check(tuple(ops[0]['xy']) in shops, 'shop coordinate changed')
                visited.add(tuple(ops[0]['xy']))
                require_work = True
                effect = 'INSUFFICIENT_EVIDENCE'
            else:
                effect = 'EFFECT'
            settle(host, effect)
            check(not getattr(host, '_r4_shop_cd', {}) and not host.cooling,
                  'unknown shop produced negative cooling')
            shop_emissions += 1
        check(visited == set(shops), ('shop polling skipped point', i, visited, shops))
        # A confirmed failed shop uses its exact command, not the generic
        # neighbouring-bucket cooling. The TTL is exactly 15 decision grids.
        host = ns['EvidenceLedger'](); host.crop = CROP; host.frame = 400
        obj = state(ns, host, shops[:1])
        work = obj.work_and_shop_cycle(primary, shop_buttons=shops[:1], work_burst=1)
        emit(ns, host, work); settle(host, 'EFFECT')
        shop = obj.work_and_shop_cycle(primary, shop_buttons=shops[:1], work_burst=1)
        emit(ns, host, shop); settle(host, 'NO_EFFECT')
        resumed = obj.work_and_shop_cycle(primary, shop_buttons=shops[:1], work_burst=1)
        check(resumed == primary and not host.cooling, 'shop failure contaminated generic cooling')
        cd = host._r4_shop_cd
        expiry = host.frame+15*host.grid
        check(cd == {shop: expiry}, ('shop cooldown identity/TTL', i, cd))
        check(ns['_r4_next_shop'](shops[:1], 0, cd, expiry-1) == (None, None), 'cooldown expired early')
        check(ns['_r4_next_shop'](shops[:1], 0, cd, expiry) == (0, shop), 'cooldown stuck at expiry')
        exact_shop_cooldowns += 1
    return dict(trials=trials, pair_emissions=emissions, shop_emissions=shop_emissions,
                pair_sweep_bound=196, point_anchor_bound=28,
                exact_shop_cooldowns=exact_shop_cooldowns,
                fairness_condition='proposals are eventually emitted and accepted actions settle',
                synthetic_consumer_settlements=True)


def foreground_components_exact(old, new, trials):
    """Actual baseline CTL components are the independent differential oracle.

    Every seed covers twenty densities, including deliberately tied components
    beyond the fourteen-result cap and a pair that a wrapped bit shift would
    incorrectly join. All thirteen Blob fields and their order must agree.
    """
    fields = ('x', 'y', 'w', 'h', 'n', 'x0', 'y0', 'x1', 'y1', 'r', 'g', 'b', 'static')
    check(tuple(old['Blob'].__slots__) == fields == tuple(new['Blob'].__slots__),
          'foreground oracle must compare every Blob field')
    check(old['CTL_CELL'] == new['CTL_CELL'] == 4, 'foreground cell-size contract drift')
    detect = new['_be_foreground_components']
    densities = (0, .001, .002, 6/1536, .01, .02, 72/1536, .05, .08, .1,
                 .15, .2, .3, .4, .5, .6, .7, .8, .9, 1)
    comparisons = tied_cases = wrap_cases = 0
    for seed in range(trials):
        rng = np.random.default_rng(SEED+7000+seed)
        for variant, density in enumerate(densities):
            h, w = int(rng.integers(1, 33)), int(rng.integers(1, 49))
            mask = rng.random((h, w)) < density
            if variant in (3, 6):
                mask = np.zeros((32, 48), bool)
                cells = ((0, 11), (1, 0)) if variant == 3 else (
                    (y, x) for y in range(0, 8, 2) for x in range(0, 12, 2))
                for y, x in cells:
                    pixels = rng.choice(16, 3, replace=False)
                    mask[4*y+pixels//4, 4*x+pixels%4] = True
                tied_cases += variant == 6
                wrap_cases += variant == 3
            if (seed+variant) % 3 == 0:
                storage = np.zeros((mask.shape[0], mask.shape[1]*2), bool)
                storage[:, ::2] = mask
                mask = storage[:, ::2]
            if (seed+variant) % 2:
                mask.setflags(write=False)
            before = mask.tobytes()
            expected = old['ctl_blobs'](mask, limit=14, min_n=3, img=None)
            actual = detect(mask)
            signature = lambda rows: [tuple(getattr(b, field) for field in fields) for b in rows]
            check(signature(actual) == signature(expected),
                  ('foreground fields or tie order differ', seed, variant, mask.shape))
            check(mask.tobytes() == before, ('foreground mutated its input', seed, variant))
            if variant == 3:
                check(len(actual) == 2, ('row-wrap joined separated cells', seed))
            if variant == 6:
                check(len(actual) == 14 and all(b.n == 3 for b in actual),
                      ('equal-size component cap/tie fixture drift', seed))
            comparisons += 1
    return dict(trials=trials, masks_per_seed=len(densities), exact_comparisons=comparisons,
                compared_fields=list(fields), tie_cases_beyond_cap=tied_cases,
                row_wrap_negative_cases=wrap_cases, foreground_limit=14, min_pixels=3,
                readonly_and_strided_inputs=True, oracle='actual baseline ctl_blobs')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=200)
    args = parser.parse_args()
    if args.trials < 200:
        raise ValueError('every R21-07 invariant property needs at least 200 trials')
    old, new = load_notebook(args.baseline), load_notebook(args.candidate)
    tests = [
        ('exact_evidence_pixels_and_thresholds', lambda: evidence_exact(old, new, args.trials)),
        ('ledger_values_immutable_snapshot_ownership', lambda: snapshots_exact(old, new, args.trials)),
        ('cache_shape_dtype_and_byte_equivalence', lambda: cache_contract(new, args.trials)),
        ('cooling_controller_coach_and_compiler_coordinates', lambda: coordinate_consumers(new, args.trials)),
        ('sparse_grid_adjacency_and_translation', lambda: sparse_adjacency(new, args.trials)),
        ('pair_and_shop_bounded_liveness', lambda: cycle_liveness(new, args.trials)),
        ('local_rectangles_full_extent_and_projection_interference',
         lambda: rectangle_projection_geometry(new, args.trials)),
        ('foreground_components_all_fields_ties_and_no_row_wrap',
         lambda: foreground_components_exact(old, new, args.trials)),
    ]
    results = []
    try:
        for name, fn in tests:
            try:
                details = fn()
                results.append(dict(name=name, status='PASS', details=details))
            except Exception as exc:
                results.append(dict(name=name, status='FAIL', error=str(exc), traceback=traceback.format_exc()))
    finally:
        cleanup(old); cleanup(new)
    report = dict(schema='r21-07-invariants-v1', seed=SEED, trials_per_property=args.trials,
        candidate_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        optimized=bool(sys.flags.optimize), cases=results,
        passed=all(r['status'] == 'PASS' for r in results),
        scope='synthetic CPU properties; no real-game M1/G4 or unconditional correctness claim')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'], cases=[(r['name'], r['status']) for r in results])))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
