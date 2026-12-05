"""Run the pinned CPU regression suites, retaining assertions under python -O.

No notebook startup/model cells, game fixtures, network or accelerator work is
performed. Timing acceptance is a separate, exclusive run of benchmark_r21_07.py.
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


def run(candidate, output, jobs=1, only=(), candidate_sha=None):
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
        ('r21_m2_properties', 'tests/test_r21_m2_properties.py', [candidate, '{out}']),
        ('r21_07_invariants', 'tests/test_r21_07_invariants.py', [candidate, '--baseline', HERE / 'history/0aca786d/entry.ipynb', '--out', '{out}']),
    ]
    names = {name for name, _, _ in plan}
    if set(only) - names:
        raise ValueError('unknown suite: ' + repr(set(only) - names))
    plan = [item for item in plan if not only or item[0] in only]
    pinned_paths = {candidate, candidate.parent / 'agent.py', manifest, original, before, old,
                    Path(__file__).resolve(), HERE / 'checked_test_runner.py', HERE / 'tests/runtime_loader.py',
                    HERE / 'build_review.py', HERE / 'r21_performance_gate.py', HERE / 'history/0aca786d/entry.ipynb'}
    pinned_paths.update(HERE / script for _, script, _ in plan)
    if any(name == 'r21_m2_properties' for name, _, _ in plan):
        pinned_paths.add(HERE / 'r21_07_performance_gate.py')
    pinned_paths.update((HERE / 'patches').glob('*.py'))
    # Pin local import dependencies as well as the selected test entrypoints.
    pinned_paths.update(HERE.glob('*.py'))
    pinned_paths.update((HERE / 'tests').glob('*.py'))
    if json.loads(manifest.read_bytes()).get('build_method') == 'R21_G4_readiness_postbuild':
        pinned_paths.add(HERE / 'build_g4_readiness.py')
        pinned_paths.update(path for path in candidate.parent.rglob('*') if path.is_file())
        frozen_root = HERE / 'eyes-r4-fix'
        pinned_paths.update(frozen_root / name for name in ('entry.ipynb', 'agent.py', 'manifest.json'))
        for name in ('o1_perception', 'o1_actions', 'o1_pickers', 'o1_agent'):
            pinned_paths.add(frozen_root / 'agent_modules' / (name + '.py'))
            pinned_paths.add(candidate.parent / 'agent_modules' / (name + '.py'))
    pinned = {str(path): sha(path) for path in sorted(pinned_paths)}
    repo = Path(subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', '--show-toplevel'], text=True).strip())
    if candidate_sha is not None:
        resolved = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', candidate_sha], text=True).strip()
        if len(candidate_sha) != 40 or candidate_sha != resolved:
            raise ValueError('pass the exact frozen 40-character candidate commit')
        for path in pinned_paths:
            relative = path.resolve().relative_to(repo).as_posix()
            frozen = subprocess.check_output(['git', '-C', str(repo), 'show', candidate_sha + ':' + relative])
            if hashlib.sha256(frozen).hexdigest() != pinned[str(path)]:
                raise ValueError('regression input differs from frozen commit: ' + relative)
    tasks = [(mode, name, script, arguments) for mode in ('normal', 'optimized')
             for name, script, arguments in plan]
    registration = dict(candidate_commit=candidate_sha, candidate_sha256=sha(candidate), agent_sha256=sha(candidate.parent/'agent.py'),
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
    report = dict(candidate_commit=candidate_sha, candidate_sha256=registration['candidate_sha256'], agent_sha256=registration['agent_sha256'],
                  decision='PASS_SCOPED' if passed == len(rows) and not changed else 'FAIL',
                  passed=passed, total=len(rows), changed_during_run=changed, suites=rows,
                  started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started)),
                  wall_seconds=time.time()-started, registration_sha256=sha(output/'registration.json'),
                  scope=registration['scope'])
    original = [row for row in rows if row['name'] not in ('r21_m2_properties', 'r21_07_invariants')]
    added = [row for row in rows if row['name'] == 'r21_m2_properties']
    report['baseline_suites'] = dict(passed=sum(row['passed'] for row in original), total=len(original),
                                    required_when_full=26)
    report['added_m2_suites'] = dict(passed=sum(row['passed'] for row in added), total=len(added),
                                   required_when_full=2)
    invariant = [row for row in rows if row['name'] == 'r21_07_invariants']
    report['added_invariant_suites'] = dict(passed=sum(row['passed'] for row in invariant), total=len(invariant), required_when_full=2)
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, choices=(1,2,3), default=1)
    parser.add_argument('--only', nargs='*', default=())
    parser.add_argument('--candidate-sha', help='exact frozen Git commit; verify all test/build inputs against it')
    args = parser.parse_args()
    summary = run(args.candidate, args.out, args.jobs, args.only, args.candidate_sha)
    print(json.dumps(dict(decision=summary['decision'], passed=summary['passed'], total=summary['total'],
                          changed_during_run=summary['changed_during_run'])), flush=True)
    raise SystemExit(summary['decision'] != 'PASS_SCOPED')
