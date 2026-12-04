"""[提案] Run paired, prebuilt Coach requests on the existing local G4 SGLang.

Does not start a server, alter the model, inspect games, or claim live-control gains.
The manifest contract is described in snapshot-synthesis-runbook.md.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import http.client
import json
import queue
import re
import select
import socket
import subprocess
import threading
import time
import urllib.parse
import uuid
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_urls(body):
    return [part['image_url']['url'] for m in body['messages']
            if isinstance(m.get('content'), list) for part in m['content']
            if part.get('type') == 'image_url']


class Job:
    def __init__(self, endpoint, row, arm, body, max_new, deadline, completed):
        self.endpoint, self.row, self.arm = endpoint, row, arm
        self.body, self.max_new = body, max_new
        self.deadline, self.completed = deadline, completed
        self.connection = None
        self.response = None
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.request_id = 'snapshot-' + uuid.uuid4().hex
        self.record = dict(evidence_state='[正在跑的实验]', case_id=row['case_id'],
            family_cluster_id=row['family_cluster_id'], mechanism=row['mechanism'],
            snapshot_sha256=row['snapshot_sha256'], arm=arm,
            request_id=self.request_id, server_abort_confirmed=False,
            model=body['model'], started_monotonic=None, finished_monotonic=None,
            status='NOT_STARTED_BUDGET', http_calls=[])

    def cancel(self):
        self.cancelled.set()
        with self.lock:
            conn, response = self.connection, self.response
        if conn:
            sock = conn.sock or getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)
            if sock:
                try: sock.shutdown(socket.SHUT_RDWR)
                except OSError: pass
            conn.close()

    def post(self, body):
        if self.cancelled.is_set() or time.monotonic() >= self.deadline:
            raise TimeoutError('batch deadline')
        u = urllib.parse.urlsplit(self.endpoint)
        remain = max(.001, self.deadline-time.monotonic())
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=remain)
        started = time.monotonic()
        trace = dict(started_monotonic=started,
                     body_sha256=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())
        self.record['http_calls'].append(trace)
        with self.lock: self.connection = conn
        try:
            conn.request('POST', u.path or '/', json.dumps(body).encode(),
                         {'Content-Type':'application/json', 'Connection':'close',
                          # Trace correlation only: not SGLang's internal rid.
                          'X-Request-Id':self.request_id})
            while True:
                if self.cancelled.is_set() or time.monotonic() >= self.deadline:
                    raise TimeoutError('batch deadline')
                if conn.sock is None: raise ConnectionError('connection closed')
                if select.select([conn.sock], [], [], min(.05, self.deadline-time.monotonic()))[0]:
                    break
            response = conn.getresponse()
            with self.lock: self.response = response
            trace['http_status'] = response.status
            payload = response.read()
            trace['finished_monotonic'] = time.monotonic()
            if self.cancelled.is_set() or trace['finished_monotonic'] > self.deadline:
                raise TimeoutError('batch deadline')
            if response.status >= 400:
                raise RuntimeError(f'HTTP {response.status}: {payload[:600].decode(errors="replace")}')
            result = json.loads(payload)
            trace['response'] = result
            return result['choices'][0]
        finally:
            conn.close()
            with self.lock:
                if self.connection is conn: self.connection = self.response = None

    def run(self):
        self.record['started_monotonic'] = time.monotonic()
        self.record['status'] = 'RUNNING'
        try:
            choice = self.post(self.body)
            msg = choice.get('message') or {}
            out = re.sub(r'(?s)<think>.*?</think>', '', msg.get('content') or '').strip()
            thought = (msg.get('reasoning_content') or '').strip()
            self.record['fallback_required'] = bool(not out or choice.get('finish_reason') == 'length'
                                                    or 'SCREEN' not in out.upper())
            # Matches pinned StatefulCoach._converse fallback; never change COACH_THINK.
            if self.record['fallback_required']:
                body = json.loads(json.dumps(self.body))
                body.update(temperature=0.0, top_p=1.0, top_k=1, max_tokens=self.max_new,
                            chat_template_kwargs={'enable_thinking':False, 'preserve_thinking':True})
                last = body['messages'][-1]['content'][-1]
                last['text'] += ('\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-3000:]
                                 + '\n\nNow reply in exactly the required format.')
                choice = self.post(body)
                out = ((choice.get('message') or {}).get('content') or '').strip()
            if out and not out.lstrip().upper().startswith('SCREEN'):
                out = 'SCREEN: ' + out
            self.record.update(status='COMPLETE', evidence_state='[开发对照]',
                               output=out, finish_reason=choice.get('finish_reason'))
        except Exception as exc:
            censored = self.cancelled.is_set() or time.monotonic() >= self.deadline or isinstance(exc, TimeoutError)
            self.record.update(status='CENSORED_DEADLINE' if censored else 'REQUEST_ERROR',
                               error=f'{type(exc).__name__}: {exc}')
        finally:
            self.record['evidence_state'] = '[开发对照]'
            self.record['finished_monotonic'] = time.monotonic()
            self.completed.put(self)


def validate_manifest(manifest, root):
    if manifest['status'] != 'READY_FOR_GPU_SYNTHESIS':
        raise ValueError('manifest not admitted')
    if manifest['server_maxreq'] != 2 or manifest['coach_think'] < 0:
        raise ValueError('MAXREQ must be 2; preserve COACH_THINK')
    if manifest['model_sha256'] != manifest['baseline_model_sha256']:
        raise ValueError('model changed')
    if manifest['coach_think'] != manifest['baseline_coach_think']:
        raise ValueError('COACH_THINK changed')
    jobs, ids = [], set()
    for i, row in enumerate(manifest['cases']):
        if row['case_id'] in ids: raise ValueError('duplicate case_id')
        ids.add(row['case_id'])
        if row['family_verified'] is not True or row['sealed_family'] is not False:
            raise ValueError('unverified or sealed family')
        snapshot = (root/row['snapshot_file']).resolve()
        if not snapshot.is_relative_to(root.resolve()) or sha(snapshot) != row['snapshot_sha256']:
            raise ValueError('snapshot package hash/path mismatch')
        package = json.loads(snapshot.read_text(encoding='utf-8'))
        if package['case_id'] != row['case_id'] or package['family_cluster_id'] != row['family_cluster_id']:
            raise ValueError('snapshot identity differs')
        if package['capture']['status'] != 'COMPLETE' or package['sealed_family'] is not False:
            raise ValueError('snapshot capture incomplete or sealed')
        bodies = {}
        for arm in ('C2_OFF', 'C2_ON'):
            p = (root/row[arm]['request_file']).resolve()
            if not p.is_relative_to(root.resolve()): raise ValueError('request path escapes package')
            if sha(p) != row[arm]['request_sha256']: raise ValueError('request hash mismatch')
            b = json.loads(p.read_text(encoding='utf-8'))
            if b.get('stream'): raise ValueError('prepared requests must be non-streaming')
            if b.get('max_tokens') != manifest['coach_think'] + manifest['plan_max_tokens']:
                raise ValueError('token budget changed')
            if b.get('chat_template_kwargs') != {'enable_thinking':True, 'preserve_thinking':True}:
                raise ValueError('not pinned stateful Coach request')
            if (b.get('temperature'), b.get('top_p'), b.get('top_k')) != (.6, .95, 20):
                raise ValueError('sampling changed')
            if not isinstance(b['messages'][-1]['content'], list) or b['messages'][-1]['content'][-1]['type'] != 'text':
                raise ValueError('unexpected canonical Coach request format')
            if any(not url.startswith('data:image/') for url in image_urls(b)):
                raise ValueError('external image URL forbidden')
            bodies[arm] = b
        if {k:v for k,v in bodies['C2_OFF'].items() if k!='messages'} != {k:v for k,v in bodies['C2_ON'].items() if k!='messages'}:
            raise ValueError('paired model or sampling differs')
        if image_urls(bodies['C2_OFF']) != image_urls(bodies['C2_ON']):
            raise ValueError('paired snapshots differ')
        if bodies['C2_OFF']['messages'][1:-1] != bodies['C2_ON']['messages'][1:-1]:
            raise ValueError('paired conversation history differs')
        order = ('C2_OFF','C2_ON') if i%2==0 else ('C2_ON','C2_OFF')
        for arm in order: jobs.append((row, arm, bodies[arm]))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True, type=Path)
    ap.add_argument('--endpoint', default='http://127.0.0.1:8001/v1/chat/completions')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--validate-only', action='store_true')
    a = ap.parse_args()
    u = urllib.parse.urlsplit(a.endpoint)
    if u.scheme!='http' or u.hostname not in {'127.0.0.1','localhost','::1'} or u.username or u.password:
        raise ValueError('only existing loopback HTTP SGLang endpoint allowed')
    manifest = json.loads(a.manifest.read_text(encoding='utf-8'))
    prepared = validate_manifest(manifest, a.manifest.parent)
    if a.validate_only:
        print(json.dumps(dict(status='VALIDATED_NOT_RUN', requests=len(prepared))))
        return
    if manifest.get('fixture_only'):
        raise ValueError('CPU authored fixtures cannot schedule GPU requests')
    gpu = subprocess.run(['nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader'],
                         capture_output=True, text=True, check=True, timeout=5).stdout.strip()
    if 'H100' in gpu.upper() or not gpu: raise RuntimeError('BLOCKED_GPU_TYPE')
    if manifest['gpu_environment'] != 'G4': raise RuntimeError('G4 manifest required')
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + 90
    completed, active, records = queue.Queue(), {}, []
    pending = collections.deque(prepared)
    while pending or active:
        while pending and len(active)<2 and time.monotonic()<deadline:
            row, arm, body = pending.popleft()
            job = Job(a.endpoint, row, arm, body, manifest['plan_max_tokens'], deadline, completed)
            active[job.request_id] = job
            threading.Thread(target=job.run, daemon=True).start()
        if time.monotonic() >= deadline:
            for job in active.values(): job.cancel()
            break
        try: job = completed.get(timeout=min(.05, max(.001, deadline-time.monotonic())))
        except queue.Empty: continue
        active.pop(job.request_id, None)
        records.append(dict(job.record))
    # Cancellation cleanup is bounded and does not open additional GPU requests.
    cleanup_end = time.monotonic()+1
    while active and time.monotonic()<cleanup_end:
        try: job = completed.get(timeout=.05)
        except queue.Empty: continue
        active.pop(job.request_id, None)
        records.append(dict(job.record))
    for job in active.values():
        row = dict(job.record)
        row.update(status='CENSORED_DEADLINE', worker_exit_observed=False)
        records.append(row)
    for row, arm, body in pending:
        records.append(dict(evidence_state='[提案]', case_id=row['case_id'],
                            family_cluster_id=row['family_cluster_id'], mechanism=row['mechanism'],
                            arm=arm, status='NOT_STARTED_BUDGET'))
    bycase = collections.defaultdict(dict)
    for row in records: bycase[row['case_id']][row['arm']] = row['status']
    summary = dict(evidence_state='[开发对照]', manifest_sha256=sha(a.manifest), gpu=gpu,
        server_maxreq_asserted=2, client_max_concurrency=2, deadline_seconds=90,
        server_running_slots_measured=False, server_abort_confirmed=False,
        wall_seconds=time.monotonic()-started, requests=len(prepared),
        status_counts=dict(collections.Counter(r['status'] for r in records)),
        completed_pairs=sum(all(v.get(a)=='COMPLETE' for a in ('C2_OFF','C2_ON')) for v in bycase.values()),
        score_claim=False, effective_controller_mount_rate=None)
    (a.out/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records), encoding='utf-8')
    (a.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2), encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__': main()
