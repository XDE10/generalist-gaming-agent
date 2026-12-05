"""One pinned Windows official-SDK 59-grid closeout, with strict R21-08 gates."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

PRIOR_VALIDATOR_SHA256 = '88ef709f904bd33c87b2bb26bcdc127e061103f931615a0ef65f54ac4699c390'
CANDIDATE_REL = 'collab/r21-08-g4-readiness/builds/c2'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def run(repo, commit, prior, output):
    require(os.name == 'nt', 'this is the Windows M1 gate')
    repo, prior, output = repo.resolve(), prior.resolve(), output.resolve()
    require(re.fullmatch('[0-9a-f]{40}', commit), 'exact frozen commit required')
    require(subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip() == commit,
            'M1 worktree HEAD differs from frozen commit')
    build = repo / CANDIDATE_REL
    paths = [Path(__file__).resolve()] + sorted(p for p in build.rglob('*') if p.is_file())
    pins = {}
    for path in paths:
        require(not path.is_symlink(), 'symlink in tested source closure')
        relative = path.relative_to(repo).as_posix()
        raw = path.read_bytes()
        require(raw == subprocess.check_output(['git', '-C', str(repo), 'show', commit + ':' + relative]),
                'M1 input differs from frozen commit: ' + relative)
        pins[relative] = hashlib.sha256(raw).hexdigest()
    validator = prior / 'validate_frozen.py'
    require(sha(validator) == PRIOR_VALIDATOR_SHA256, 'official M1 validator drift')
    require(not output.exists(), 'M1 output must be new; never overwrite a prior run')
    require(not output.is_relative_to(build) and not build.is_relative_to(output), 'output overlaps candidate')
    output.mkdir(parents=True)
    report = dict(schema='gga.r21-08.windows-m1.v1', candidate_commit=commit, decision='BLOCK',
                  validator_sha256=PRIOR_VALIDATOR_SHA256, input_sha256=pins,
                  seed=42, mock_actor_latency_ms=350, required_grids=59)
    try:
        spec = importlib.util.spec_from_file_location('pinned_m1_validator', validator)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        digests = {p.relative_to(build).as_posix(): sha(p) for p in build.rglob('*') if p.is_file()}
        environment = dict(os.environ, **module.FLAGS, PYTHONDONTWRITEBYTECODE='1',
                           PYTHONHASHSEED='0', CUDA_VISIBLE_DEVICES='')
        returned = module.run_m1(repo, output, environment, commit, build, digests)
        report['original_validator_returned'] = returned
        require(returned is True, 'official M1 helper returned failure')
        base = json.loads((output / 'm1_result.json').read_bytes())
        summary = json.loads((output / 'm1/rtc.json').read_bytes())
        trace = json.loads((output / 'm1/rtc.trace.json').read_bytes())
        require(base['candidate_commit'] == commit and base['agent_sha256'] == digests['agent.py']
                and base['notebook_sha256'] == digests['entry.ipynb'], 'M1 receipt source mismatch')
        require(base['module_sha256'] == {name:digests['agent_modules/' + name + '.py']
                                        for name in module.MODULES}, 'M1 receipt module mismatch')
        rows = trace['timings']
        non = [row for row in rows if row['tool'] != 'skip']
        verified = [row for row in non if row['ok'] is True and row['receipt']['ok'] is True]
        skips = [row for row in rows if row['tool'] == 'skip']
        active = [row for row in skips if row['obs']['program_left_s'] > 0]
        require(non and verified, 'no accepted control in M1 trace')
        metrics = dict(p50_ms=base['p50_ms'], p95_ms=base['p95_ms'], missed=base['missed'],
                       eligible=base['eligible'], first_non_skip=non[0]['frame'],
                       first_verified_control=verified[0]['effective'], non_skip=len(non),
                       active_program_skip=len(active), idle_empty_skip=len(skips)-len(active))
        report.update(metrics=metrics, original_receipt=base,
                      first_verified_control_definition='effective SDK receipt frame of the first successful non-skip; not visual EFFECT',
                      trace_sha256=sha(output / 'm1/rtc.trace.json'))
        require(base['decision'] == 'PASS' and metrics['p50_ms'] < 45 and metrics['p95_ms'] < 85,
                'strict M1 timing gate failed')
        require(metrics['missed'] == 0 and metrics['eligible'] == 59 and len(rows) == 59,
                'strict M1 requires zero missed grids out of 59')
        require(metrics['first_non_skip'] == 8 and metrics['first_verified_control'] == 12,
                'strict M1 first-control frame gate failed')
        require(summary['seed'] == 42 and summary['actor_mock_latency_ms'] == 350
                and summary['coach_enabled'] is False, 'M1 frozen fixture settings changed')
        require(all(sha(repo / rel) == digest for rel,digest in pins.items())
                and sha(validator) == PRIOR_VALIDATOR_SHA256, 'M1 source changed during run')
        report['decision'] = 'PASS'
    except Exception as error:
        report['error'] = dict(type=type(error).__name__, message=str(error))
    (output / 'm1_readiness_receipt.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('decision', 'candidate_commit', 'metrics', 'error') if k in report}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--candidate-sha', required=True)
    parser.add_argument('--prior', type=Path, default=Path('D:/Codex/Artifacts/r21-07-perf-ad6'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.repo, args.candidate_sha, args.prior, args.out)['decision'] != 'PASS')
