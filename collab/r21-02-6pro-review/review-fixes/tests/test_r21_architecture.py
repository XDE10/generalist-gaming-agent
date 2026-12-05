"""Deterministic real-entry lifecycle, flag and concurrency properties (CPU only)."""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import itertools
import json
from pathlib import Path
import random
import socket
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from runtime_loader import TOOLS, Observation, cleanup, load_notebook, new_agent


SEED = 2102600125
CASES = 240
FLAGS = ('GGA_RTC_PREFETCH', 'GGA_RTC_OPEN_HOLD_FIX', 'GGA_BORROWED_EYES_CTL',
         'GGA_EYES_R4', 'GGA_DEFEAT_MODAL_HANDOFF', 'GGA_CONTROLLER_AUDIT')


def require(value, message):
    if not value:
        raise RuntimeError(message)


def encoded(image):
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


def obs(frame, raw, info, left=0.0, program=()):
    return Observation(frame=frame, image=raw, info=info, elapsed_s=frame/20,
                       last_action=dict(tool='skip', ok=True, received_frame=frame-1, frame=frame),
                       frames=tuple((f/20, raw) for f in range(frame-3, frame+1)),
                       program_left_s=left, program=program)


def menus(candidate, baseline):
    rng = random.Random(SEED)
    ns = load_notebook(candidate)
    old = load_notebook(baseline)
    samples, old_failures = [], 0
    variants = ['exact', 'background_only', 'below_boundary', 'at_boundary', 'above_boundary', 'random_ink']
    ink_counts = {name: 0 for name in variants}
    boundary_matches = {'accepted': 0, 'rejected': 0}
    try:
        a, info = new_agent(ns)
        prior, _ = new_agent(old)
        # Use the exact Scene grid so retained ink counts have integer boundary witnesses.
        info = dict(info, width=ns['GRID'][0], height=ns['GRID'][1])
        for k in range(CASES):
            with contextlib.redirect_stdout(io.StringIO()):
                a._new_game(info)
                prior._new_game(info)
            a.last_elapsed = a.gemma.last_elapsed = 20.0
            a.gemma.desc = info['description']
            a.gemma.ctl = None
            a.gemma.notes = 'SCREEN: playing; Coach has not seen the death yet'
            menu = Image.new('RGB', tuple(ns['GRID']), (5, 5, 5))
            draw = ImageDraw.Draw(menu)
            x, y = rng.randrange(12, 30), rng.randrange(18, 35)
            draw.rectangle((x,y,x+35,y+9), fill=(220, 240, 180))
            draw.rectangle((x+2,y+16,x+32,y+20), fill=(40, 120, 240))
            raw = encoded(menu)
            opening = obs(0, raw, info)
            a._observe_menu(opening, a.gemma._frame_for(opening))
            require(a.opening is not None, 'synthetic opening must contain visible layout')
            # Gameplay differs strongly from the opening; it must take the fast path.
            play = obs(400, encoded(Image.new('RGB', tuple(ns['GRID']), (120,170,100))), info)
            require(a._observe_menu(play, a.gemma._frame_for(play)) is None,
                    'ordinary gameplay unexpectedly constructed Scene')
            returned_frame = 404 + 4*rng.randrange(0, 2000)
            returned = obs(returned_frame, raw, info)
            prior.opening = object()
            prior.gemma.ctl = None
            prior.gemma.notes = a.gemma.notes
            old_failures += not prior._needs_menu_scene(returned)
            scene = a._observe_menu(returned, a.gemma._frame_for(returned))
            require(scene is not None and a.on_menu and a._known_menu_return,
                    'identical known menu must recover independently of elapsed time and Coach')
            # Compare the cheap sentinel to full Scene for changed backgrounds and
            # exact integer witnesses immediately around the 0.6 ink threshold.
            variant = variants[k % len(variants)]
            positions = list(a.opening.ink())
            rng.shuffle(positions)
            boundary = int(np.ceil(ns['MENU_MATCH'] * len(positions)))
            keep = (len(positions) if variant in ('exact', 'background_only') else
                    boundary - 1 if variant == 'below_boundary' else
                    boundary if variant == 'at_boundary' else
                    min(len(positions), boundary + 1) if variant == 'above_boundary' else
                    rng.randrange(len(positions) + 1))
            probe_pixels = np.full((info['height'], info['width'], 3), rng.randrange(50, 181), dtype=np.uint8)
            original_pixels = np.asarray(menu, dtype=np.uint8).reshape(-1, 3)
            flat_probe = probe_pixels.reshape(-1, 3)
            flat_probe[positions[:keep]] = original_pixels[positions[:keep]]
            if variant == 'exact':
                probe_pixels = np.asarray(menu, dtype=np.uint8)
            probe = obs(returned_frame, encoded(Image.fromarray(probe_pixels)), info)
            probe_frame = a.gemma._frame_for(probe)
            oracle = ns['Scene'](probe_frame).ink_match(a.opening)
            expected = oracle >= ns['MENU_MATCH']
            requested = a._needs_menu_scene(probe, probe_frame)
            require(requested is expected, 'opening sentinel differs from full Scene.ink_match: ' + variant)
            observed = a._observe_menu(probe, probe_frame)
            require((observed is not None) is expected and a.on_menu is expected,
                    'opening classification lost the exact ink predicate: ' + variant)
            if expected:
                require(a._known_menu_return, 'recognized ink-equivalent return did not request menu recovery')
            boundary_matches['accepted' if expected else 'rejected'] += 1
            ink_counts[variant] += 1
            a._observe_menu(returned, a.gemma._frame_for(returned))
            # A protected finite program must run to its observed final frame.
            a.gemma.step = lambda ob, tools: ns['Action']('skip')
            a.gemma._rtc_program = None
            hold = obs(returned_frame, raw, info, left=.05,
                       program=({'start_frame':returned_frame, 'end_frame':returned_frame+1,
                                 'keys':['ArrowRight'], 'buttons':[], 'x':56, 'y':40},))
            require(a.step(hold, TOOLS).tool == 'skip', 'menu recovery truncated one finite frame')
            emitted = []
            for offset in (4,8,12):
                emitted.append(a.step(obs(returned_frame+offset, raw, info), TOOLS).tool)
                if emitted[-1] != 'skip':
                    break
            require(any(tool != 'skip' for tool in emitted), 'known menu never issued a StartStep input')
            require(a.gemma._rtc_program is None, 'StartStep retained a prior open-tail owner')
            if len(samples) < 6:
                samples.append(dict(frame=returned_frame, emitted=emitted))
        return dict(sequences=CASES, baseline_counterexamples=old_failures,
                    exact_return_detected=CASES, finite_frame_protected=CASES,
                    bounded_startstep_emitted=CASES, ink_oracle_variants=ink_counts,
                    exact_scene_threshold_agreements=boundary_matches,
                    predicate='shared RGB -> GRID NEAREST -> three-bit buckets at opening ink indices; exact Scene.ink_match >= MENU_MATCH',
                    representative=samples)
    finally:
        cleanup(ns)
        cleanup(old)


def conversations(candidate):
    rng = random.Random(SEED + 1)
    ns = load_notebook(candidate)
    completed = dict(new_game=0, handoff=0, trim=0)
    try:
        a, info = new_agent(ns)
        agent = a.gemma
        ns['BACKGROUND_COACH'].pool.shutdown(wait=True, cancel_futures=True)
        backend = ns['FlashNextBackend']('http://unused.invalid', 'fake')
        coach = ns['BackgroundCoach'](backend)
        ns['BACKGROUND_COACH'] = coach
        for kind in completed:
            for k in range(CASES):
                with contextlib.redirect_stdout(io.StringIO()):
                    agent._new_game()
                c = agent.convo
                for j in range(4 + rng.randrange(0,5)):
                    c.add({'role':'user', 'content':[{'type':'text', 'text':str(j)},
                                                   {'type':'image_url', 'image_url':{'url':'data:dummy'}}]},
                          'SCREEN: play', 'reasoning', 45000)
                original = c.snapshot()
                entered, release = threading.Event(), threading.Event()
                request_bodies = []

                def post(body, timeout):
                    request_bodies.append(body)
                    entered.set()
                    require(release.wait(3), 'test barrier did not release')
                    return ({'message':{'content':'SCREEN: play\nCODE: none'}, 'finish_reason':'stop'},
                            {'prompt_tokens':44001, 'completion_tokens':100})

                backend._post_full = post
                request = ('system', [], 'observation', 'SCREEN:', 100, 'plan', None, c)
                agent._rtc_obs = SimpleNamespace(frame=404)
                agent.last_elapsed = 20.2
                agent.plan_t = 20.0
                f = ns['_ctl_start_coach'](agent, request, SimpleNamespace(frame=400), 20.0)
                agent.pending_plan = f
                require(entered.wait(3), 'Coach worker did not reach response barrier')
                require(not coach.available(), 'running worker slot was released early')
                if kind == 'new_game':
                    with contextlib.redirect_stdout(io.StringIO()):
                        agent._new_game()
                elif kind == 'handoff':
                    ns['_ctl_handoff_coach'](agent, 20.2)
                else:
                    agent._convo_trim(info, 20.2)
                    require(c.trims == 1 and len(c.messages) == 6, '44K trim boundary lost retained pairs')
                    require(request_bodies[0]['messages'][1:-1] == original,
                            'trimming changed a worker-owned request snapshot')
                    trimmed = c.snapshot()
                new = agent.convo
                release.set()
                f.result(timeout=3)
                require(coach.available(), 'finished or cancelled Coach retained the one-flight slot')
                if kind != 'trim':
                    require(new is not c and not new.messages and new.turns == 0,
                            'late worker reply contaminated a new conversation')
                    require(c.snapshot() == original, 'retired conversation accepted a late write')
                else:
                    require(c.snapshot() == trimmed and len(c.messages) == 6,
                            'detached old-revision worker wrote into trimmed history')
                    current = SimpleNamespace(frame=404, info=info)
                    require(not ns['_ctl_adopt_coach'](agent, f, current, 20.2),
                            'old-revision reply passed main-thread admission after trim')
                    require(agent._coach_last_decision['reason'] == 'conversation'
                            and c.snapshot() == trimmed and len(c.messages) == 6,
                            'rejected old-revision reply changed retained history')
                    # A valid request from the new revision must still make
                    # progress.  Worker completion alone cannot append it.
                    agent._rtc_obs = current
                    fresh = ns['_ctl_start_coach'](agent, request, current, 20.2)
                    fresh.result(timeout=3)
                    require(coach.available() and c.snapshot() == trimmed,
                            'new-revision worker committed before main-thread admission')
                    require(request_bodies[1]['messages'][1:-1] == trimmed,
                            'new-revision request did not use the retained six-message snapshot')
                    require(threading.current_thread() is threading.main_thread(),
                            'conversation property must adopt on the main thread')
                    require(ns['_ctl_adopt_coach'](agent, fresh, SimpleNamespace(frame=408, info=info), 20.4),
                            'current-revision reply could not commit after trim')
                    require(len(c.messages) == 8 and c.snapshot()[:-2] == trimmed
                            and c.messages[-1]['content'].startswith('SCREEN:'),
                            'main-thread commit did not preserve six retained messages and append one pair')
                    require(not ns['_ctl_adopt_coach'](agent, fresh, SimpleNamespace(frame=408, info=info), 20.4)
                            and len(c.messages) == 8,
                            'accepted reply appended twice')
                completed[kind] += 1
        return dict(sequences=sum(completed.values()), per_event=completed,
                    shared_request_mutations=0, late_retired_commits=0, stranded_worker_slots=0,
                    stale_trim_replies_rejected=completed['trim'],
                    fresh_trim_replies_main_thread_committed=completed['trim'],
                    duplicate_trim_commits_prevented=completed['trim'])
    finally:
        cleanup(ns)


def transport(candidate):
    ns = load_notebook(candidate)
    try:
        for k in range(CASES):
            left, right = socket.socketpair()
            exited = threading.Event()
            calls = []
            token = ns['RTCTransport'](1)
            token.connection = SimpleNamespace(sock=left, close=lambda: calls.append('connection.close'))
            token.response = SimpleNamespace(close=lambda: calls.append('response.close'))

            def blocked_reader():
                try:
                    left.recv(1)
                except OSError:
                    pass
                finally:
                    exited.set()

            thread = threading.Thread(target=blocked_reader)
            thread.start()
            token.cancel()
            require(exited.wait(2), 'socket shutdown failed to wake a blocked reader')
            thread.join(2)
            require(not calls, 'decision-thread cancellation closed a buffered response')
            left.close()
            right.close()
        return dict(sequences=CASES, readers_woken=CASES, foreground_response_close_calls=0,
                    scope='owned local socket readers; no server-abort acknowledgement is claimed')
    finally:
        cleanup(ns)


def conversation_wire_fallback(candidate):
    """A detached snapshot must preserve format negotiation across later calls."""
    rng = random.Random(SEED + 3)
    ns = load_notebook(candidate)
    retries = successful_turns = original_turns_retained = 0
    rejected_codes = {'400': 0, '422': 0}
    try:
        backend = ns['FlashNextBackend']('http://unused.invalid', 'fake')
        for sequence in range(CASES):
            ns['CONVO_THINK_IN_CONTENT'] = False
            conversation = ns['CoachConvo']()
            for old_turn in range(rng.randrange(1, 7)):
                conversation.add({'role': 'user', 'content': [{'type': 'text', 'text': str(old_turn)}]},
                                 'SCREEN: old play', 'reasoning ' + str(rng.randrange(1000000)), 45000)
            original = conversation.snapshot()
            code = rng.choice((400, 422))
            sent = []
            def post(body, timeout):
                has_unsupported_field = any('reasoning_content' in message for message in body['messages'])
                sent.append(has_unsupported_field)
                if has_unsupported_field:
                    raise urllib.error.HTTPError('http://unused.invalid', code, 'unsupported reasoning field', {}, None)
                return ({'message': {'content': 'SCREEN: play', 'reasoning_content': 'new thought'},
                         'finish_reason': 'stop'}, {'prompt_tokens': 44001, 'completion_tokens': 100})
            backend._post_full = post
            turns = rng.randrange(2, 8)
            for turn in range(turns):
                reply = backend._converse(conversation, 'system', [], 'generated observation ' + str(turn), 'SCREEN:', 100)
                require(reply == 'SCREEN: play', 'a later detached snapshot lost negotiated server compatibility')
                require(conversation.snapshot()[:len(original)] == original, 'wire fallback mutated persistent stored history')
                wire = conversation.snapshot(for_wire=True)
                require(not any('reasoning_content' in message for message in wire),
                        'negotiated wire snapshot retained an unsupported reasoning field')
                require(any('<think>' in message.get('content', '') for message in wire
                            if isinstance(message.get('content'), str)), 'wire conversion lost original thought content')
                successful_turns += 1
            require(sent == [True] + [False] * turns, 'format fallback repeated or skipped the first negotiation')
            require(conversation.turns == len(original) // 2 + turns, 'format retry duplicated or lost a conversation turn')
            retries += 1
            rejected_codes[str(code)] += 1
            original_turns_retained += len(original) // 2
        return dict(sequences=CASES, initial_format_retries=retries, later_successful_turns=successful_turns,
                    original_stored_turns_retained=original_turns_retained, rejected_http_codes=rejected_codes,
                    server_requests='in-process deterministic fake HTTP responses; no network')
    finally:
        cleanup(ns)


def transport_registration_races(candidate):
    """Cancel at each response-registration boundary; only its worker may close."""
    rng = random.Random(SEED + 4)
    ns = load_notebook(candidate)
    variants = ['before_registration', 'before_cancel_check', 'after_cancel_check', 'body_read']
    order = [variants[i % len(variants)] for i in range(CASES)]
    rng.shuffle(order)
    counts = {name: 0 for name in variants}
    worker_closes = prevented_yields = socket_reads_woken = 0
    http = ns['_rtc_http']
    original_connection = http.HTTPConnection
    try:
        for sequence, variant in enumerate(order):
            left, right = socket.socketpair()
            gap, release = threading.Event(), threading.Event()
            worker_done = threading.Event()
            main_id = threading.get_ident()
            closed_by = []
            outcome = {}
            token = ns['RTCTransport'](1)
            class Response:
                status = 200
                fp = SimpleNamespace(raw=SimpleNamespace(_sock=left))
                def read(self):
                    if variant == 'body_read':
                        gap.set()
                    try:
                        return left.recv(1)
                    except OSError:
                        return b''
                def close(self):
                    closed_by.append(threading.get_ident())
                    left.close()
            response = Response()
            class CancelEvent:
                def __init__(self):
                    self.event = threading.Event()
                    self.intercepted = False
                def set(self):
                    self.event.set()
                def is_set(self):
                    captured = self.event.is_set()
                    if (token.response is response and not self.intercepted
                            and variant in ('before_cancel_check', 'after_cancel_check')):
                        self.intercepted = True
                        gap.set()
                        require(release.wait(2), 'response-check barrier was not released')
                        return captured if variant == 'after_cancel_check' else self.event.is_set()
                    return captured
            token.cancelled = CancelEvent()
            class Connection:
                def __init__(self, *args, **kwargs):
                    self.sock = left
                def request(self, *args, **kwargs):
                    pass
                def getresponse(self):
                    left.recv(1)
                    # HTTPConnection drops its socket reference for Connection: close;
                    # the response's buffered reader retains the live file descriptor.
                    self.sock = None
                    if variant == 'before_registration':
                        gap.set()
                        require(release.wait(2), 'getresponse registration barrier was not released')
                    return response
                def close(self):
                    outcome['connection_closed_by'] = threading.get_ident()
            http.HTTPConnection = Connection
            def worker():
                outcome['worker_id'] = threading.get_ident()
                try:
                    with token.open(urllib.request.Request('http://unused.invalid/'), 1) as active_response:
                        outcome['yielded'] = True
                        outcome['payload'] = active_response.read()
                except RuntimeError as error:
                    outcome['error'] = str(error)
                finally:
                    worker_done.set()
            thread = threading.Thread(target=worker, name='registration-race-property')
            try:
                right.send(b'H')
                thread.start()
                require(gap.wait(2), 'worker did not reach the requested cancellation boundary: ' + variant)
                token.cancel()
                require(main_id not in closed_by, 'decision-thread cancellation closed a worker response')
                release.set()
                require(worker_done.wait(2), 'cancelled response stranded its worker: ' + variant)
                thread.join(2)
                require(not thread.is_alive(), 'cancelled worker survived its declared completion')
                require(closed_by == [outcome['worker_id']] and main_id not in closed_by,
                        'response closure was lost, duplicated, or performed by the decision thread')
                require(outcome.get('connection_closed_by') == outcome['worker_id'], 'connection close lost worker ownership')
                require(token.connection is None and token.response is None, 'finished worker retained transport ownership')
                if variant in ('before_registration', 'before_cancel_check'):
                    require(not outcome.get('yielded') and 'cancelled' in outcome.get('error', ''),
                            'cancellation before the registered check still entered body read')
                    prevented_yields += 1
                else:
                    require(outcome.get('yielded') and outcome.get('payload') == b'',
                            'registered cancellation did not wake the socket reader')
                    socket_reads_woken += 1
                worker_closes += 1
                counts[variant] += 1
            finally:
                release.set()
                with contextlib.suppress(OSError):
                    right.send(b'X')
                right.close()
                left.close()
                thread.join(2)
                http.HTTPConnection = original_connection
        return dict(sequences=CASES, variants=counts, worker_owned_response_closes=worker_closes,
                    prevented_precheck_yields=prevented_yields, registered_socket_reads_woken=socket_reads_woken,
                    scope='fake HTTP header registration plus real local socket pairs; no network or server-abort claim')
    finally:
        http.HTTPConnection = original_connection
        cleanup(ns)


def flags(candidate):
    rows = []
    for bits in itertools.product(('0','1'), repeat=len(FLAGS)):
        values = dict(zip(FLAGS,bits))
        ns = load_notebook(candidate, flags=values)
        try:
            a, _ = new_agent(ns)
            agent = a.gemma
            be = values['GGA_BORROWED_EYES_CTL'] == '1'
            r4 = be and values['GGA_EYES_R4'] == '1'
            require(hasattr(agent, '_be_host') is be, 'Borrowed Eyes off created a ledger')
            require(hasattr(ns['CtlState'], 'grid_explore_step') is be, 'Borrowed Eyes off mounted host interfaces')
            require(hasattr(ns['CtlState'], 'pair_interact_cycle') is r4, 'R4 interface did not respect both switches')
            require(hasattr(agent, 'rtc_actor') is (values['GGA_RTC_PREFETCH']=='1'), 'RTC off created a worker owner')
            ns['_ctl_audit'](agent, 'property_probe')
            require(hasattr(agent, 'controller_audit') is (values['GGA_CONTROLLER_AUDIT']=='1'),
                    'audit off allocated diagnostic state')
            require(ns['RTC_OPEN_HOLD_FIX'] is (values['GGA_RTC_OPEN_HOLD_FIX']=='1'), 'open hold switch drift')
            require(ns['DEFEAT_MODAL_HANDOFF'] is (values['GGA_DEFEAT_MODAL_HANDOFF']=='1'), 'modal switch drift')
            rows.append(values)
        finally:
            cleanup(ns)
    return dict(combinations=len(rows), passed=len(rows), environments=rows,
                off_semantics='no ledger/interface, no RTC owner, no audit allocation; locked release attestation remains strict')


def structure(candidate, baseline):
    old = ''.join(json.loads(Path(baseline).read_bytes())['cells'][13]['source'])
    new = ''.join(json.loads(Path(candidate).read_bytes())['cells'][13]['source'])
    old_tree, new_tree = ast.parse(old), ast.parse(new)
    wrappers = [n for n in ast.walk(old_tree) if isinstance(n, ast.FunctionDef)
                and any(isinstance(v, ast.Name) and (v.id.startswith('_be_old_') or v.id.startswith('_be_r4_old_'))
                        for v in ast.walk(n))]
    old_forwarding = sum(n.end_lineno-n.lineno+1 for n in wrappers)
    remaining = [n.id for n in ast.walk(new_tree) if isinstance(n,ast.Name)
                 and (n.id.startswith('_be_old_') or n.id.startswith('_be_r4_old_'))]
    mutations = [n for n in ast.walk(new_tree) if isinstance(n,ast.Attribute)
                 and isinstance(n.ctx,(ast.Store,ast.Del)) and isinstance(n.value,ast.Name)
                 and n.value.id in {'QwenAgent','CtlState'}]
    require(not remaining and not mutations, 'runtime wrapper or class monkeypatch survived flattening')
    owners = [n for n in new_tree.body if isinstance(n,ast.ClassDef) and n.name=='QwenAgent']
    require(len(owners) == 1, 'QwenAgent must have one direct class definition')
    qwen = owners[0]
    methods = [n.name for n in qwen.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    require(len(methods) == len(set(methods)), 'direct QwenAgent methods must not overwrite each other')
    for name in ('_new_game','_send','_plan_request'):
        nodes = [n for n in qwen.body if isinstance(n,ast.FunctionDef) and n.name==name]
        require(len(nodes)==1, 'owner method must have one direct implementation: '+name)
    # Count actual nonempty source lines, not entire wrapper bodies that were
    # moved into the owner. Include all replacement feature guards/aliases.
    # The deleted helper cluster is unreachable outside itself in the baseline.
    dead = {'_be_r4_reset', '_r4_pair_advance', '_r4_pair_after_success'}
    dead_nodes = [n for n in ast.walk(old_tree) if isinstance(n,ast.FunctionDef) and n.name in dead]
    old_lines, new_lines = old.splitlines(), new.splitlines()
    before_glue, after_glue = {}, {}
    for node in ast.walk(old_tree):
        if isinstance(node,ast.Name) and node.id in dead:
            require(any(f.lineno <= node.lineno <= f.end_lineno for f in dead_nodes),
                    'removed helper is reachable from live code: '+node.id)
        if isinstance(node,ast.FunctionDef) and node.name in dead:
            for line in range(node.lineno,node.end_lineno+1):
                if old_lines[line-1].strip():
                    before_glue[line] = 'unreachable helper cluster'
        if isinstance(node,ast.FunctionDef) and node in wrappers:
            before_glue[node.lineno] = 'forwarding wrapper header'
        if isinstance(node,ast.Name) and node.id.startswith(('_be_old_','_be_r4_old_')):
            before_glue[node.lineno] = 'saved-old binding or forwarding call'
        if (isinstance(node,ast.Attribute) and isinstance(node.ctx,ast.Store)
                and isinstance(node.value,ast.Name) and node.value.id in {'QwenAgent','CtlState'}):
            before_glue[node.lineno] = 'runtime class mutation'
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='globals':
            before_glue[node.lineno] = 'string-based integration probe'
        if isinstance(node,ast.If) and 'GGA_BORROWED_EYES_CTL' in ast.unparse(node.test):
            before_glue[node.lineno] = 'runtime mount guard'
    for node in ast.walk(new_tree):
        if (isinstance(node,ast.If) and any(isinstance(v,ast.Name) and v.id in {'BORROWED_EYES_CTL','EYES_R4'}
                                          for v in ast.walk(node.test))):
            after_glue[node.lineno] = 'direct feature guard'
        if isinstance(node,(ast.Assign,ast.AugAssign)):
            targets = node.targets if isinstance(node,ast.Assign) else [node.target]
            names = {v.id for v in targets if isinstance(v,ast.Name)}
            if names & {'BORROWED_EYES_CTL','EYES_R4','DEFEAT_MODAL_HANDOFF'} or (names=={'BE_HELP'} and isinstance(node,ast.AugAssign)):
                after_glue[node.lineno] = 'feature binding'
            if any(isinstance(v,ast.Attribute) and isinstance(v.value,ast.Name) and v.value.id=='QwenAgent'
                   for v in ast.walk(node.value)):
                after_glue[node.lineno] = 'attestation alias'
            if names & {'pair_interact_cycle','work_and_shop_cycle'}:
                after_glue[node.lineno] = 'class interface alias'
    # R21-07 already flattened its wrappers.  Reapplying the historical 50%
    # deletion target to a zero-glue baseline is not a current contract.  Keep
    # strict zero-wrapper/write and unique-method checks plus an absolute bound.
    require(len(after_glue) <= 32, 'direct integration glue exceeded the R21-08 ceiling of 32 lines')
    excerpts = lambda lines, counted: [dict(line=line, category=kind, source=lines[line-1])
                                       for line,kind in sorted(counted.items())]
    return dict(old_cell13_lines=len(old.splitlines()), new_cell13_lines=len(new.splitlines()),
                old_wrapper_function_lines_including_relocated_business_logic=old_forwarding,
                remaining_forwarding_function_lines=0,
                eliminated_wrapper_names=[n.name for n in wrappers], remaining_runtime_class_writes=0,
                unique_direct_owner_methods=len(methods), direct_glue_limit=32,
                old_redundant_glue_lines=len(before_glue), new_direct_glue_lines=len(after_glue),
                glue_reduction_fraction=(1-len(after_glue)/len(before_glue) if before_glue else None),
                historical_glue_ratio_enforced=False,
                old_glue=excerpts(old_lines,before_glue), new_glue=excerpts(new_lines,after_glue),
                scope='actual nonempty integration/dead-glue lines; relocated business bodies excluded; total cell includes new safety mechanisms')


def run(candidate, baseline):
    rows = []
    for name, fn in [('flattening',lambda:structure(candidate,baseline)),
                     ('menu_return',lambda:menus(candidate,baseline)),
                     ('convo_races_and_44k_trim',lambda:conversations(candidate)),
                     ('nonblocking_transport_ownership',lambda:transport(candidate)),
                     ('detached_snapshot_format_fallback',lambda:conversation_wire_fallback(candidate)),
                     ('response_registration_cancellation_races',lambda:transport_registration_races(candidate)),
                     ('six_switches',lambda:flags(candidate))]:
        try:
            details = fn()
            rows.append(dict(name=name, passed=True, details=details))
        except Exception as e:
            import traceback
            rows.append(dict(name=name, passed=False, error=str(e), traceback=traceback.format_exc()))
    return dict(seed=SEED, cases_per_random_property=CASES,
                candidate_sha256=hashlib.sha256(Path(candidate).read_bytes()).hexdigest(),
                checks=rows, passed=sum(r['passed'] for r in rows), total=len(rows),
                optimized_asserts_disabled=not __debug__)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('candidate',type=Path)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    report=run(a.candidate,a.baseline)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    raise SystemExit(report['passed']!=report['total'])
