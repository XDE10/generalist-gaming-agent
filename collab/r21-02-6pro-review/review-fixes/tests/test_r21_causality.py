#!/usr/bin/env python3
"""Deterministic generated histories for the actual R21 ledger and cycle methods.

Clock tests use real PNG bytes, frame hashes, the production RGB representation,
Compiler/ledger.begin/observe. Cycle-consumer tests explicitly label synthetic
settlements; they prove state consumption, not physical game causation.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import random
import traceback
from types import SimpleNamespace as S

import numpy as np
from PIL import Image

from runtime_loader import Action, Observation, TOOLS, cleanup, load_notebook, new_agent, observation as sdk_observation

BASE = np.zeros((80, 112, 3), np.int16)
CROP = (0, 0, 112, 80)
INFO = dict(width=112, height=80, fps=20, grid_frames=4,
            description='Generated observable-state property fixture', controls='Arrow keys and mouse',
            scene_epoch=0, reset_epoch=0)
SEED = 210420261205


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def png(array):
    stream = io.BytesIO()
    Image.fromarray(np.asarray(array, np.uint8)).save(stream, format='PNG')
    return stream.getvalue()


def observation(frame, draw, *, tool='skip', received=None, effective=None,
                left=0., missing=(), rejected=False):
    samples = tuple((f / 20, png(draw(f))) for f in range(max(0, frame - 3), frame + 1)
                    if f not in missing)
    raw = png(draw(frame))
    receipt = dict(tool=tool, ok=not rejected, received_frame=frame - 1 if received is None else received,
                   frame=frame if effective is None else effective, dropped=[])
    return Observation(frame, raw, dict(INFO), frame / 20, receipt, left,
                       frames=samples, history=())


def feed(ns, host, obs, player=None):
    frame = ns['_decode_rgb'](obs.image)
    pixels = ns['_evidence_pixels'](frame)
    return host.observe(obs, pixels, CROP, player=player, frame_hashes=ns['be_frame_hashes'](obs))


def emit(ns, host, obs, command):
    ops = ns['parse_program'](command)
    compiler = ns['Compiler'](112, 80, ns['ToolTable'](TOOLS), None)
    action = compiler.compile(ops, True)
    host.begin(obs, action, ops, ns['fmt_program'](ops))
    return action


def clock_trial(ns, rng, kind, *, offset=0):
    width, height = rng.randint(1, 12), rng.randint(1, 10)
    x, y = rng.randint(0, 2), rng.randint(0, 2)
    if kind == 'large_background':
        width, height = 22, 12
    color = rng.randint(70, 110)

    def draw(f):
        z = BASE.copy()
        z[y:y + height, x:x + width] = 20 + ((f + offset) % 3) * color
        if kind == 'pointer_effect' and f >= 36:
            z[34:44, 48:58] = 230
        if kind == 'direction_effect' and f >= 36:
            z[39:42, 54:58] = 230
        if kind == 'transient' and f == 34:
            z[34:44, 48:58] = 230
        if kind == 'support_change' and f >= 20:
            z[y:y + height, x:x + width] = 0
            z[15:15 + height, x:x + width] = 20 + ((f + offset) % 3) * color
        return z

    host = ns['EvidenceLedger']()
    for f in range(0, 29, 4):
        obs = observation(f, draw)
        feed(ns, host, obs)
    command = 'tap ArrowRight' if kind == 'direction_effect' else 'click 500 500'
    if kind == 'roi_overlap':
        command = 'click 10 10'
    action = emit(ns, host, obs, command)
    players = ((450, 500, 73), (530, 500, 73)) if kind == 'direction_effect' else (None, None)
    feed(ns, host, observation(32, draw, tool=action.tool, received=29, effective=32, left=.2), players[0])
    result = feed(ns, host, observation(36, draw, missing=(34,) if kind == 'missing_frame' else ()), players[1])
    expected = {'clock_only': 'NO_EFFECT', 'pointer_effect': 'EFFECT', 'direction_effect': 'EFFECT'}.get(kind,
                   'INSUFFICIENT_EVIDENCE')
    check(result is not None and result['attributable_action_effect'] == expected,
          dict(kind=kind, expected=expected, result=result))
    check(result['score_or_progress_delta'] is None, result)
    if expected in ('NO_EFFECT', 'EFFECT'):
        certificate = result['spatial_certificate']
        check(certificate and certificate['mask_pixels'] <= int(.02 * 112 * 80), result)
        a, b = certificate['neutral_windows']
        check(a[1] < b[0] or b[1] < a[0], certificate)
        check(certificate['roi_disjoint'] and certificate['dense_action_frames'], certificate)
        if kind == 'clock_only':
            check(result['net_pixels'] == 0 and host.no_effect_streak == 1, result)
    else:
        check(not host.bad and not host.cooling and host.no_effect_streak == 0, result)
    check(len(host._spatial_raw) <= 121 and len(host._spatial_cache) <= 16, 'bounded spatial caches')
    return dict(kind=kind, state=expected, history_decodes=host.spatial_history_decodes)


def cycle_state(ns, host):
    state = ns['CtlState'](BASE, None, {}, 0, 0, '')
    state._be_host = host
    state.ui_buttons = ()
    return state


def synthetic_finish(host, effect, *, accepted=True, complete=True):
    """Labelled state-machine consumption only; use the real finish() contract."""
    pending = host.pending
    check(pending is not None, 'a real emitted action must own the synthetic settlement')
    host.frame += 8
    if accepted:
        pending['start'] = host.frame - 4
        host._hashes = {f: 'synthetic-complete-static-frame' for f in range(pending['start'], host.frame + 1)}
    else:
        pending['start'] = None
    pending['representation_complete'] = True
    return host.finish(effect, 'explicit synthetic settlement for cycle consumer property', complete)


def pair_sequences(ns, count, rng):
    emissions = 0
    successes = 0
    for case in range(count):
        host = ns['EvidenceLedger']()
        host.crop, host.frame = CROP, 0
        state = cycle_state(ns, host)
        sources = [(160, 160 + 170 * j) for j in range(rng.randint(1, 4))]
        targets = [(740, 160 + 170 * j) for j in range(rng.randint(1, 4))]
        end = (930, 940)
        drag = bool(rng.getrandbits(1))
        initial_budget = len(sources) * len(targets)
        end_for = {}
        for step in range(10 * initial_budget + 40):
            # All candidates are anchored before introducing +/- two source-pixel noise.
            def jitter(points):
                if step == 0:
                    return points
                return [(x + rng.randint(-2, 2) * 8, y + rng.randint(-2, 2) * 12) for x, y in points]
            cmd = state.pair_interact_cycle(sources=jitter(sources), targets=jitter(targets), end_btn=end,
                                           use_drag=drag)
            if host.handoff:
                check(host.handoff == 'r4 pair completed one candidate sweep', host.handoff)
                break
            check(bool(cmd), dict(case=case, step=step, state=host._r4))
            st = host._r4['pair']
            if cmd == 'click 930 940':
                successful_seq = st.get('target_success_seq')
                check(successful_seq is not None, st)
                result = host.result
                check(result['seq'] == successful_seq and result['attributable_action_effect'] == 'EFFECT'
                      and result['input_accepted'] and result['completed'], result)
            else:
                successful_seq = None
            if rng.randrange(5) == 0:
                attempts_before = st.get('attempts', 0)
                state.pair_interact_cycle(sources=sources, targets=targets, end_btn=end, use_drag=drag)
                check(st.get('attempts', 0) == attempts_before, ('unsent advanced sweep', st))
                continue
            obs = S(frame=host.frame, info=INFO)
            action = emit(ns, host, obs, cmd)
            if successful_seq is not None:
                end_for[successful_seq] = end_for.get(successful_seq, 0) + 1
                check(end_for[successful_seq] == 1, 'one successful seq emitted end twice')
                successes += 1
            emissions += 1
            event = rng.choice(['EFFECT', 'NO_EFFECT', 'INSUFFICIENT_EVIDENCE', 'rejected'])
            synthetic_finish(host, 'INSUFFICIENT_EVIDENCE' if event == 'rejected' else event,
                             accepted=event != 'rejected', complete=event != 'rejected')
            if host.handoff.startswith('six'):
                host.handoff = ''  # acknowledgement of unrelated no-effect handoff in this consumer fixture
        else:
            raise AssertionError(dict(case=case, message='jitter sweep did not terminate', state=host._r4))
        st = host._r4['pair']
        check(st.get('attempts', 0) <= initial_budget, st)
        check(len(st.get('point_anchors', ())) <= 28, st)
        check(all(n == 1 for n in end_for.values()), end_for)
    return dict(sequences=count, emitted_actions=emissions, unique_success_end_actions=successes,
                seed=SEED + 1, synthetic_settlement_consumer_only=True)


def shop_sequences(ns, count, rng):
    unsent = unknown = work_resumptions = 0
    for case in range(count):
        host = ns['EvidenceLedger']()
        host.crop, host.frame = CROP, 0
        state = cycle_state(ns, host)
        burst = rng.randint(1, 8)
        primary = 'clicks 450 650 %d' % rng.randint(1, 20)
        shops = [(760, 100 + 90 * j) for j in range(rng.randint(1, 8))]
        expect_work = False
        for step in range(64):
            cmd = state.work_and_shop_cycle(primary, shop_buttons=shops, work_burst=burst)
            check(bool(cmd), dict(case=case, step=step, state=host._r4))
            st = host._r4['shop']
            phase = st['phase']
            if expect_work:
                check(cmd == primary and phase == 'work', (cmd, st))
                work_resumptions += 1
            expect_work = False
            if phase == 'shop' and rng.randrange(4) == 0:
                index = st['shop_i']
                again = state.work_and_shop_cycle(primary, shop_buttons=shops, work_burst=burst)
                check(again == cmd and st['shop_i'] == index, (cmd, again, st))
                unsent += 1
                continue
            obs = S(frame=host.frame, info=INFO)
            emit(ns, host, obs, cmd)
            effect = rng.choice(['EFFECT', 'NO_EFFECT', 'INSUFFICIENT_EVIDENCE', 'rejected', 'calibration_intercept'])
            if effect == 'calibration_intercept':
                # The normal send wrapper replaces a proposal with a neutral
                # command. Rebind through begin with a different command.
                host.pending = None
                st['last_seq'] = None
                before_index = st.get('shop_i')
                emit(ns, host, obs, 'wait 200')
                synthetic_finish(host, 'INSUFFICIENT_EVIDENCE')
                if phase == 'shop':
                    again = state.work_and_shop_cycle(primary, shop_buttons=shops, work_burst=burst)
                    check(st.get('shop_i') == before_index and again == cmd, (again, cmd, st))
                continue
            synthetic_finish(host, 'INSUFFICIENT_EVIDENCE' if effect == 'rejected' else effect,
                             accepted=effect != 'rejected', complete=effect != 'rejected')
            if phase == 'shop':
                expect_work = True
                if effect == 'INSUFFICIENT_EVIDENCE':
                    unknown += 1
                    check(cmd not in getattr(host, '_r4_shop_cd', {}), 'unknown shop gained cooldown')
            if host.handoff.startswith('six'):
                host.handoff = ''
    check(unsent > 0 and unknown > 0 and work_resumptions > 0, 'generator coverage')
    return dict(sequences=count, unsent_shop_retries=unsent, unknown_shops=unknown,
                work_resumptions=work_resumptions, seed=SEED + 2, synthetic_settlement_consumer_only=True)


def causal_streams(ns, count, rng):
    events_seen = {}
    handoffs = 0
    for case in range(count):
        host = ns['EvidenceLedger']()
        host.crop, host.frame = CROP, 0
        model_streak = 0
        stream = [rng.choice(['EFFECT', 'NO_EFFECT', 'INSUFFICIENT_EVIDENCE', 'rejected', 'unsent',
                              'decision_gap', 'scene_epoch_jump', 'calibration_intercept']) for _ in range(64)]
        stream += ['NO_EFFECT'] * 6 + ['EFFECT']
        for index, event in enumerate(stream):
            events_seen[event] = events_seen.get(event, 0) + 1
            host.handoff = ''
            bad_before, cooling_before = dict(host.bad), dict(host.cooling)
            if event == 'unsent':
                check(host.no_effect_streak == model_streak, 'an unsent proposal modified evidence')
                continue
            if event in ('decision_gap', 'scene_epoch_jump'):
                host.invalidate(event, bump=event == 'scene_epoch_jump', preserve_scene=event == 'decision_gap')
                model_streak = 0
            else:
                command = 'click %d 500' % (300 + index % 20)
                obs = S(frame=host.frame, info=INFO)
                emit(ns, host, obs, 'wait 200' if event == 'calibration_intercept' else command)
                result = synthetic_finish(host, event if event in ('EFFECT', 'NO_EFFECT') else 'INSUFFICIENT_EVIDENCE',
                                          accepted=event != 'rejected', complete=event != 'rejected')
                if event == 'NO_EFFECT':
                    model_streak += 1
                else:
                    model_streak = 0
                if event in ('INSUFFICIENT_EVIDENCE', 'rejected', 'calibration_intercept'):
                    check(host.bad == bad_before and host.cooling == cooling_before,
                          dict(event=event, bad=host.bad, before=bad_before))
                check(result['score_or_progress_delta'] is None, result)
            check(host.no_effect_streak == model_streak, (case, index, event, host.no_effect_streak, model_streak))
            expected_handoff = event == 'NO_EFFECT' and model_streak == 6
            check(bool(host.handoff) == expected_handoff, (event, host.handoff, model_streak))
            handoffs += bool(host.handoff)
    return dict(sequences=count, events=events_seen, six_consecutive_handoffs=handoffs, seed=SEED + 3,
                unknown_resets_consecutive_streak=True, unsent_is_not_a_completed_trial=True)


def external_start_sequences(ns, count, rng):
    for case in range(count):
        host = ns['EvidenceLedger']()
        host.crop, host.frame = CROP, 28
        obs = S(frame=28, info=INFO)
        emit(ns, host, obs, 'click 500 500')
        host.bad['old'] = 2
        host.cooling[(1, 1)] = 999
        host.no_effect_streak = 5
        invalidations = []
        old_program = dict(sent_frame=28, tool='sequence', epoch=host.epoch, crop=CROP,
                           states=[dict(keys=['ArrowRight'], buttons=[], x=50, y=40)], tail_s=1.6,
                           start_frame=32, end_frame=64, tail_start_frame=32, checked_frame=32)
        agent = S(_be_host=host, _be_obs=obs, _rtc_obs=obs, _rtc_program=old_program,
                  rtc_actor=S(invalidate=lambda: invalidations.append(1)),
                  run_entry={'t': 0, 'cmd': 'old'}, next_entry={'t': 1, 'cmd': 'old2'},
                  commit_until=99., last_tool='sequence', pointer=(0, 0), box=CROP)
        action = (Action('click', {'x': rng.randrange(112), 'y': rng.randrange(80)}) if rng.randrange(2)
                  else Action('sequence', {'steps': [dict(keys=['Enter'], buttons=[], duration_ms=100),
                                                     dict(keys=[], buttons=[], duration_ms=0)]}))
        previous_epoch = host.epoch
        ns['_r21_external_start'](agent, obs, action)
        check(agent._rtc_program is None and agent._be_obs is None and host.pending is None, agent)
        check(agent.run_entry is None and agent.next_entry is None and agent.commit_until == -1, agent)
        check(host.epoch == previous_epoch + 1 and not host.bad and not host.cooling and host.no_effect_streak == 0,
              (host.epoch, previous_epoch))
        check(len(invalidations) == 1, invalidations)
        raw_left = rng.randint(1, 80) / 20
        next_obs = S(frame=32, info=INFO, program_left_s=raw_left,
                     last_action=dict(tool='sequence', ok=True, received_frame=29, frame=32), program=())
        check(ns['committed_left_s'](agent, next_obs) == raw_left, 'foreign input borrowed an old open tail')
    return dict(sequences=count, ownership_fields_cleared=['_rtc_program', '_be_obs', 'run_entry', 'next_entry', 'commit_until'],
                external_programs_preserved=count, seed=SEED + 4)


def mounted_startstep_sequences(ns, count, rng):
    """Exercise real Agent.step routing with deterministic menu/input seams."""
    routed = sampled = 0
    for case in range(count):
        agent, info = new_agent(ns, command='wait 200', start=0.)
        inner = agent.gemma
        inner.ctl = None
        obs = sdk_observation(4, info, color=tuple(rng.randrange(256) for _ in range(3)))
        frame = inner._frame_for(obs)
        inner.fbox = CROP
        method = inner._be_observe
        check(getattr(method, '__self__', None) is inner, 'observer is not bound on the actual QwenAgent')
        method(obs, frame)
        host = inner._be_host
        check(host.frame == obs.frame and obs.frame in host._spatial_raw, 'mounted observer missed dense raw collection')
        digest = ns['be_frame_hashes'](obs)[obs.frame]
        check(digest in host._spatial_cache, 'current shared RGB was not cached by the mounted observer')
        check(np.array_equal(host._spatial_cache[digest][1], ns['_evidence_pixels'](frame, CROP)),
              'mounted observer changed the evidence representation')
        sampled += 1
        host.bad['old'] = 3
        host.cooling[(1, 1)] = 999
        host.no_effect_streak = 5
        prior_epoch = host.epoch
        inner._rtc_program = {'sent_frame': 0, 'tool': 'sequence', 'old_owner': True}
        inner._rtc_obs = sdk_observation(0, info)
        inner.run_entry = {'t': 0, 'cmd': 'old'}
        inner.next_entry = {'t': 5, 'cmd': 'old queued'}
        inner.commit_until = 99.
        action = (Action('click', {'x': rng.randrange(112), 'y': rng.randrange(80)}) if rng.randrange(2)
                  else Action('sequence', {'steps': [dict(keys=['Enter'], buttons=[], duration_ms=100),
                                                     dict(keys=[], buttons=[], duration_ms=0)]}))
        called = []
        option = S(label='generated StartStep fixture')
        scene = S()
        agent._observe_menu = lambda menu_obs, shared_frame: scene
        agent._start_candidate = lambda menu_obs: option
        agent.on_menu = True
        agent._known_menu_return = False
        agent.inputs = S(play=lambda chosen, width, height, seen, world:
                         called.append((chosen, width, height, seen)) or action)
        def unexpected_fallback(*args, **kwargs):
            raise AssertionError('actual Agent.step did not route through StartStep')
        inner.step = unexpected_fallback
        returned = agent.step(obs, TOOLS)
        check(returned is action and len(called) == 1, 'StartStep emitted more than one external action')
        check(inner._rtc_program is None and inner._be_obs is None and host.pending is None,
              'real StartStep call did not clear old evidence/RTC ownership')
        check(inner.run_entry is None and inner.next_entry is None and inner.commit_until == -1,
              'real StartStep call retained queued work')
        check(host.epoch == prior_epoch + 1 and not host.bad and not host.cooling and host.no_effect_streak == 0,
              'real StartStep call retained old episode evidence')
        routed += 1
    return dict(sequences=count, bound_qwen_observer_calls=sampled, actual_agent_step_startstep_calls=routed,
                fixture_seams='Menu recognition and emitted SDK action only; actual Agent.step and its ownership helper execute.',
                seed=SEED + 5)


def spatial_raw_integrity(ns, count, rng):
    variants = ['duplicate_bytes', 'forged_digest_alias', 'missing_raw_with_cache',
                'hash_conflict', 'raw_digest_mismatch', 'full_transient']
    counts = {name: 0 for name in variants}
    for case in range(count):
        kind = variants[case % len(variants)]
        host = ns['EvidenceLedger']()
        host.crop = CROP
        a = np.full(BASE.shape, rng.randrange(50), np.int16)
        b = np.full(BASE.shape, rng.randrange(180, 256), np.int16)
        ra, rb = png(a), png(b)
        ha, hb = hashlib.sha256(ra).hexdigest(), hashlib.sha256(rb).hexdigest()
        middle = rng.randrange(1, 4)
        for frame in range(5):
            raw, digest = (rb, hb) if frame == middle and kind in ('full_transient', 'forged_digest_alias') else (ra, ha)
            if kind == 'forged_digest_alias':
                digest = ha
            host._hashes[frame] = digest
            host._spatial_raw[frame] = (digest, raw)
        host._spatial_cache[ha] = (ra, a.copy())
        if kind == 'missing_raw_with_cache':
            host._spatial_raw.pop(middle)
        elif kind == 'hash_conflict':
            host._hash_conflicts.add(middle)
            host._hashes.pop(middle)
        elif kind == 'raw_digest_mismatch':
            host._spatial_raw[middle] = (hb, ra)
        result = host._spatial_window(0, 4, limit=int(.02 * 8960))
        if kind == 'duplicate_bytes':
            check(result is not None and not result[1].any(), kind)
            check(host.spatial_history_decodes == 0, 'same raw decoded despite exact cache hit')
        else:
            check(result is None, (kind, None if result is None else int(result[1].sum())))
        counts[kind] += 1
    return dict(sequences=count, variants=counts, seed=SEED + 6,
                forged_digest_scope='Deliberately corrupted frame metadata; no claim of a real SHA256 collision.',
                missing_raw_fails_even_when_digest_cache_exists=True)


def startstep_flag_matrix(entry, count, rng):
    combinations = [(p, o, b) for p in (0, 1) for o in (0, 1) for b in (0, 1)]
    cases_per_flag = {combo: sum(i % len(combinations) == n for i in range(count))
                      for n, combo in enumerate(combinations)}
    rows = []
    for (prefetch, open_hold, eyes), repetitions in cases_per_flag.items():
        flags = dict(GGA_RTC_PREFETCH=str(prefetch), GGA_RTC_OPEN_HOLD_FIX=str(open_hold),
                     GGA_BORROWED_EYES_CTL=str(eyes))
        ns = load_notebook(entry, flags=flags)
        ns['MANAGER'].ready = lambda: False
        protected = external = direct = 0
        try:
            for index in range(repetitions):
                agent, info = new_agent(ns, command='tap ArrowRight', start=0.)
                inner = agent.gemma
                inner.ctl = None
                # Preserve the real decision path; omit only non-RTC wall-time padding.
                inner.step = lambda obs, tools: inner._step(obs, tools)[0]
                obs = sdk_observation(4, info, left=rng.randrange(1, 41) / 20)
                seen = []
                option, scene = S(label='flag matrix StartStep'), S()
                action = Action('click', {'x': 56, 'y': 40})
                agent._observe_menu = lambda menu_obs, frame: scene
                agent._start_candidate = lambda menu_obs: option
                agent.on_menu, agent._known_menu_return = True, False
                agent.inputs = S(play=lambda *args: seen.append(1) or action)
                returned = agent.step(obs, TOOLS)
                enabled = bool(prefetch or open_hold or eyes)
                if enabled:
                    check(returned.tool == 'skip' and not seen,
                          dict(flags=flags, tool=returned.tool, menu_emissions=len(seen)))
                    protected += 1
                else:
                    check(returned is action and len(seen) == 1, 'all-off menu semantics changed')
                # The direct compiler entry has its own guard when open-hold/eyes owns it.
                inner._rtc_obs = obs
                if hasattr(inner, '_be_host'):
                    inner._be_obs = obs
                if open_hold or eyes:
                    guarded = inner._send(ns['parse_program']('tap ArrowRight'), 112, 80, obs.elapsed_s, None)
                    check(guarded.tool == 'skip', ('direct _send cut finite input', flags))
                    direct += 1
                inner.run_entry = {'old': True}
                inner.next_entry = {'old': True}
                inner.commit_until = 99.
                inner._rtc_program = {'old_owner': True}
                after = sdk_observation(8, info, left=0.)
                resumed = agent.step(after, TOOLS)
                check(resumed is action and len(seen) == (1 if enabled else 2), ('StartStep never resumed', flags))
                if enabled:
                    check(inner._rtc_program is None and inner.run_entry is None and inner.next_entry is None
                          and inner.commit_until == -1, ('external ownership survived', flags))
                else:
                    check(inner._rtc_program == {'old_owner': True} and inner.run_entry == {'old': True}
                          and inner.next_entry == {'old': True} and inner.commit_until == 99.,
                          'all-off external clearing changed original behavior')
                external += 1
            rows.append(dict(flags=flags, sequences=repetitions, finite_inputs_preserved=protected,
                             direct_send_guards=direct, completed_inputs_then_startstep=external))
        finally:
            cleanup(ns)
    return dict(sequences=count, configurations=rows, seed=SEED + 7,
                actual_entry='Agent.step -> QwenAgent._step -> _send; only menu recognition, emitted StartStep action and wall-time padding are fixture seams.')


def active_menu_handoff(entry, count, rng):
    rows = []
    for prefetch in (0, 1):
        for open_hold in (0, 1):
            repetitions = count // 4 + int(2 * prefetch + open_hold < count % 4)
            flags = dict(GGA_RTC_PREFETCH=str(prefetch), GGA_RTC_OPEN_HOLD_FIX=str(open_hold),
                         GGA_BORROWED_EYES_CTL='1')
            ns = load_notebook(entry, flags=flags)
            ns['MANAGER'].ready = lambda: False
            protected = released = resumed = 0
            try:
                for index in range(repetitions):
                    agent, info = new_agent(ns, command='tap ArrowRight', start=20.)
                    inner = agent.gemma
                    original_controller = inner.ctl
                    inner.step = lambda obs, tools: inner._step(obs, tools)[0]
                    option, scene = S(label='returned-menu StartStep'), S()
                    observed = []
                    action = Action('click', {'x': 56, 'y': 40})
                    agent._observe_menu = lambda menu_obs, frame: scene
                    agent._start_candidate = lambda menu_obs: option
                    agent.on_menu, agent._known_menu_return = True, True
                    agent.inputs = S(play=lambda *args: observed.append(1) or action)
                    # An active controller sees a remembered menu while finite input still owns it.
                    finite = sdk_observation(400, info, left=rng.randrange(1, 41) / 20)
                    kept = agent.step(finite, TOOLS)
                    check(kept.tool == 'skip' and not observed and inner.ctl is original_controller
                          and inner.ctl.on, ('menu handoff interrupted finite prefix', flags))
                    check(inner._be_host.handoff == 'known opening menu returned', inner._be_host.handoff)
                    protected += 1
                    released_action = agent.step(sdk_observation(404, info, left=0.), TOOLS)
                    check(released_action.tool == 'wait' and released_action.arguments.get('release_inputs')
                          and not observed and inner.ctl is None, ('handoff did not release once', flags, released_action))
                    released += 1
                    started = agent.step(sdk_observation(408, info, left=0.), TOOLS)
                    check(started is action and len(observed) == 1,
                          ('menu did not resume after safe release', flags, started))
                    check(inner._rtc_program is None and inner._be_host.pending is None
                          and inner._be_obs is None, 'StartStep inherited handoff input ownership')
                    resumed += 1
                rows.append(dict(flags=flags, sequences=repetitions, prefixes_preserved=protected,
                                 handoff_releases=released, menu_startsteps=resumed))
            finally:
                cleanup(ns)
    return dict(sequences=count, configurations=rows, seed=SEED + 8,
                synthetic_menu_recognition_only=True, actual_controller_handoff_and_input_path=True)


def clock_600_seconds(ns):
    host = ns['EvidenceLedger']()
    counts = {'EFFECT': 0, 'NO_EFFECT': 0, 'INSUFFICIENT_EVIDENCE': 0}
    raw_observations = 0
    canvas = BASE.copy()
    for block, begin in enumerate(range(0, 12000 - 32, 36)):
        before = canvas.copy()
        kind = block % 3
        after = before.copy()
        if kind == 1:
            after[34:44, 48:58] = 255 - before[34:44, 48:58]
        elif kind == 2:
            after[39:42, 54:58] = 255 - before[39:42, 54:58]

        def draw(f):
            p = (after if f >= begin + 32 else before).copy()
            p[0:2, 0:2] = 30 + (f % 3) * 90
            return p

        for f in range(begin, begin + 25, 4):
            obs = observation(f, draw)
            feed(ns, host, obs)
            raw_observations += 1
        command = 'tap ArrowRight' if kind == 2 else 'click 500 500'
        action = emit(ns, host, obs, command)
        feed(ns, host, observation(begin + 28, draw, tool=action.tool, received=begin + 25,
                                  effective=begin + 28, left=.2), (450, 500, 73) if kind == 2 else None)
        result = feed(ns, host, observation(begin + 32, draw), (530, 500, 73) if kind == 2 else None)
        raw_observations += 2
        counts[result['attributable_action_effect']] += 1
        canvas = after
        host.handoff = ''
    last_trial_frame = host.frame
    for f in range(last_trial_frame + 4, 12001, 4):
        def final_draw(at):
            p = canvas.copy()
            p[0:2, 0:2] = 30 + (at % 3) * 90
            return p
        feed(ns, host, observation(f, final_draw))
        raw_observations += 1
    expected_trials = sum(counts.values())
    return dict(game_duration_seconds=host.frame / 20, last_trial_frame=last_trial_frame,
                last_observation_frame=host.frame, sampled_observations=raw_observations,
                trials=expected_trials, states=counts, history_decodes=getattr(host, 'spatial_history_decodes', 0),
                clock_area_pixels=4, frame_area_pixels=8960,
                protocol='20 FPS, 4-frame decision grid; dense raw PNG history; synthetic game time, no sleep')


def run(entry, output, cases=200, baseline=None):
    check(cases >= 200, 'each randomized property needs at least 200 sequences')
    ns = load_notebook(entry)
    check('_evidence_pixels' in ns, 'build r21_hotpath before running the final causality properties')
    rows = []

    def case(name, fn):
        try:
            rows.append(dict(name=name, status='PASS', details=fn()))
        except Exception as error:
            rows.append(dict(name=name, status='FAIL', error=str(error), traceback=traceback.format_exc()))

    def clocks():
        rng = random.Random(SEED)
        kinds = ['clock_only', 'pointer_effect', 'direction_effect', 'roi_overlap',
                 'large_background', 'missing_frame', 'transient', 'support_change']
        data = [clock_trial(ns, rng, kinds[i % len(kinds)], offset=rng.randrange(3)) for i in range(cases)]
        counts = {kind: sum(row['kind'] == kind for row in data) for kind in kinds}
        return dict(sequences=cases, variants=counts, seed=SEED,
                    history_decodes=sum(row['history_decodes'] for row in data), synthetic_settlements=False)

    def long_clock():
        actual = clock_600_seconds(ns)
        check(actual['states']['NO_EFFECT'] > 0 and actual['states']['EFFECT'] > 0, actual)
        result = dict(candidate=actual)
        if baseline:
            old = load_notebook(baseline)
            # Only the representation helper is supplied for this independent
            # source-entry driver; the old classifier, ledger and cycles stay intact.
            old['_evidence_pixels'] = ns['_evidence_pixels']
            try:
                prior = clock_600_seconds(old)
                check(prior['states']['EFFECT'] == prior['states']['NO_EFFECT'] == 0, prior)
                result['baseline'] = prior
            finally:
                cleanup(old)
        return result

    try:
        case('clock_dense_spatial_certificate_properties', clocks)
        case('pair_randomized_effects_unsent_and_two_pixel_jitter', lambda: pair_sequences(ns, cases, random.Random(SEED + 1)))
        case('shop_randomized_unknown_unsent_calibration_and_work_liveness', lambda: shop_sequences(ns, cases, random.Random(SEED + 2)))
        case('four_layer_mixed_event_streams_and_strict_consecutive_streak', lambda: causal_streams(ns, cases, random.Random(SEED + 3)))
        case('startstep_external_input_ownership_properties', lambda: external_start_sequences(ns, cases, random.Random(SEED + 4)))
        case('mounted_observer_and_real_startstep_entry_properties', lambda: mounted_startstep_sequences(ns, cases, random.Random(SEED + 5)))
        case('spatial_raw_digest_integrity_properties', lambda: spatial_raw_integrity(ns, cases, random.Random(SEED + 6)))
        case('startstep_all_rtc_eyes_flag_combinations', lambda: startstep_flag_matrix(entry, cases, random.Random(SEED + 7)))
        case('active_controller_menu_handoff_preserves_prefix_then_starts', lambda: active_menu_handoff(entry, cases, random.Random(SEED + 8)))
        case('clock_600_seconds_reproducible_counterexample', long_clock)
    finally:
        cleanup(ns)
    report = dict(scope='CPU source-entry synthetic protocol; conditional observable-state proof, no hidden-game causal guarantee',
                  entry_sha256=hashlib.sha256(Path(entry).read_bytes()).hexdigest(),
                  test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  python_optimized=bool(sys.flags.optimize), minimum_sequences_per_randomized_property=cases,
                  tests=rows, passed=sum(row['status'] == 'PASS' for row in rows),
                  failed=sum(row['status'] != 'PASS' for row in rows))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: report[k] for k in ('passed', 'failed', 'entry_sha256')}))
    return report['failed'] == 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--entry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--cases', type=int, default=200)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.entry, args.output, args.cases, args.baseline) else 1)
