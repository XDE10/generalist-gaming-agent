"""Run the pinned CPU regression suites, retaining assertions under python -O.

No notebook startup/model cells, game fixtures, network or accelerator work is
performed. Timing acceptance is a separate, exclusive run of benchmark_r21.py.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(candidate, output, jobs=1, only=()):
    candidate = candidate.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    original = HERE.parent / 'frozen-source/eyes-r4/candidate.ipynb'
    before = HERE / 'history/5fcdf1a/entry.ipynb'
    old = HERE / 'history/a4dcf7f5/entry.ipynb'
    manifest = candidate.parent / 'manifest.json'
    plan = [
        ('rtc', 'tests/rtc_regressions.py', ['--candidate', candidate, '--out', '{out}']),
        ('causal', 'tests/test_causal.py', [candidate, '{out}']),
        ('source_identity', 'tests/test_source_identity.py', [candidate, '--manifest', manifest, '--output', '{out}']),
        ('build_attestation', 'tests/test_build_attestation.py', [original, candidate, '{out}']),
        ('g23', 'tests/test_g23.py', [candidate, '{out}']),
        ('g4', 'tests/test_g4.py', ['--baseline', old, '--candidate', candidate, '--out', '{out}']),
        ('admission', 'test_preflight.py', []),
        ('evidence_gate', 'test_gate_evidence.py', []),
        ('legacy_performance_gate', 'tests/test_performance_gate.py', ['{out}']),
        ('r21_properties', 'tests/test_r21_properties.py', [candidate, '{out}']),
        ('r21_causality', 'tests/test_r21_causality.py', ['--entry', candidate, '--baseline', before, '--output', '{out}']),
        ('r21_hotpath', 'tests/test_r21_hotpath.py', [candidate, '--baseline', before, '--out', '{out}']),
        ('r21_architecture', 'tests/test_r21_architecture.py', [candidate, before, '{out}']),
    ]
    names = {name for name, _, _ in plan}
    if set(only) - names:
        raise ValueError('unknown suite: ' + repr(set(only) - names))
    plan = [item for item in plan if not only or item[0] in only]
    pinned_paths = {candidate, candidate.parent / 'agent.py', manifest, original, before, old,
                    Path(__file__).resolve(), HERE / 'checked_test_runner.py', HERE / 'tests/runtime_loader.py',
                    HERE / 'build_review.py', HERE / 'r21_performance_gate.py'}
    pinned_paths.update(HERE / script for _, script, _ in plan)
    pinned_paths.update((HERE / 'patches').glob('*.py'))
    pinned = {str(path): sha(path) for path in sorted(pinned_paths)}
    tasks = [(mode, name, script, arguments) for mode in ('normal', 'optimized')
             for name, script, arguments in plan]
    registration = dict(candidate_sha256=sha(candidate), agent_sha256=sha(candidate.parent/'agent.py'),
                        python=sys.executable, tests=[dict(mode=m, name=n, script=s) for m,n,s,_ in tasks],
                        source_sha256=pinned, parallel_jobs=jobs,
                        optimized_assertion_policy='test body and runtime fixture compile(optimize=0); candidate compile inherits interpreter python -O; both assertion and optimization sentinels checked',
                        scope='synthetic CPU regression; excludes production SDK, models, GPU and sealed fixtures')
    (output/'registration.json').write_text(json.dumps(registration, indent=2)+'\n')

    def execute(task):
        mode, name, script, arguments = task
        directory = output/mode
        directory.mkdir(exist_ok=True)
        report = directory/(name+'.json')
        log = directory/(name+'.log')
        command = [sys.executable] + (['-O'] if mode == 'optimized' else [])
        command += [str(HERE/'checked_test_runner.py'), str(HERE/script)]
        command += [str(report) if value == '{out}' else str(value) for value in arguments]
        environment = os.environ.copy()
        environment['PYTHONHASHSEED'] = '0'
        start = time.perf_counter()
        with log.open('w') as stream:
            process = subprocess.run(command, cwd=HERE, env=environment,
                                     stdout=stream, stderr=subprocess.STDOUT, check=False)
        error = None
        payload = None
        try:
            if not arguments:
                payload = json.loads(log.read_text())
                report.write_text(json.dumps(payload, indent=2)+'\n')
            else:
                payload = json.loads(report.read_text())
        except (OSError, ValueError) as exception:
            error = str(exception)
        row = dict(mode=mode, name=name, command=command, exit_code=process.returncode,
                   wall_seconds=time.perf_counter()-start, report=str(report.relative_to(output)),
                   log=str(log.relative_to(output)), log_sha256=sha(log),
                   report_sha256=sha(report) if report.exists() else None,
                   report_present=payload is not None, report_error=error,
                   passed=process.returncode == 0 and payload is not None)
        print(json.dumps(dict(mode=mode, suite=name, passed=row['passed'],
                              exit_code=process.returncode, wall_seconds=row['wall_seconds'])), flush=True)
        return row

    started = time.time()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(execute, tasks))
    changed = [path for path, digest in pinned.items() if sha(path) != digest]
    passed = sum(row['passed'] for row in rows)
    report = dict(candidate_sha256=registration['candidate_sha256'], agent_sha256=registration['agent_sha256'],
                  decision='PASS_SCOPED' if passed == len(rows) and not changed else 'FAIL',
                  passed=passed, total=len(rows), changed_during_run=changed, suites=rows,
                  started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started)),
                  wall_seconds=time.time()-started, registration_sha256=sha(output/'registration.json'),
                  scope=registration['scope'])
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, choices=(1,2,3), default=1)
    parser.add_argument('--only', nargs='*', default=())
    args = parser.parse_args()
    summary = run(args.candidate, args.out, args.jobs, args.only)
    print(json.dumps(dict(decision=summary['decision'], passed=summary['passed'], total=summary['total'],
                          changed_during_run=summary['changed_during_run'])), flush=True)
    raise SystemExit(summary['decision'] != 'PASS_SCOPED')
