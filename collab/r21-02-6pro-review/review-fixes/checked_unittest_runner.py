"""Run unittest contracts without stripping fixture/test assertions under -O."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import types
import unittest


def load(path, name):
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(path.read_bytes(), str(path), 'exec', optimize=0), module.__dict__)
    return module


def run(test, output, candidate, candidate_sha):
    test = test.resolve()
    here = Path(__file__).resolve().parent
    repo = here.parents[2]
    candidate = candidate.resolve()
    if not re.fullmatch('[0-9a-f]{40}', candidate_sha):
        raise ValueError('exact frozen commit required')
    head = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if head != candidate_sha:
        raise ValueError('unit runner HEAD is not the frozen commit')
    source = here / 'eyes-r4-fix'
    manifest = json.loads(candidate.with_name('manifest.json').read_bytes())
    if manifest.get('build_method') != 'R21_G4_readiness_postbuild':
        raise ValueError('explicit readiness candidate required')
    paths = {Path(__file__).resolve(), test, repo / 'scripts/g4_gate0_preflight.py',
             repo / 'tests/test_g4_gate0_preflight.py'}
    for directory in (here, here / 'tests', here / 'patches'):
        paths.update(directory.glob('*.py'))
    paths.update(p for p in candidate.parent.rglob('*') if p.is_file())
    paths.update(source / p for p in ('entry.ipynb', 'agent.py', 'manifest.json'))
    paths.update((source / 'agent_modules').glob('o1_*.py'))
    pinned = {}
    for path in sorted(paths):
        relative = path.resolve().relative_to(repo).as_posix()
        raw = path.read_bytes()
        blob = subprocess.check_output(['git', '-C', str(repo), 'show', candidate_sha + ':' + relative])
        if raw != blob:
            raise ValueError('unittest input differs from frozen commit: ' + relative)
        pinned[relative] = hashlib.sha256(raw).hexdigest()
    os.environ.update(GGA_TEST_CANDIDATE=str(candidate), GGA_TEST_SOURCE_BUNDLE=str(source),
                      GGA_TEST_PARENT_COMMIT='46dedd2648b42a45c06964d5a4a58da45771931f',
                      GGA_TEST_SOURCE_NOTEBOOK_SHA256='06b37a8602f81280dc34e19ed476578d5827edf16321ddd3ed5c72e224de047d',
                      GGA_TEST_SOURCE_MANIFEST_SHA256='c6a19d0f72e968f2d6ad3c20f2482e24f6189798b10a7207a93f898aef1e49b2')
    sys.path[:0] = [str(test.parent), str(here / 'tests'), str(here)]
    load(here / 'tests/runtime_loader.py', 'runtime_loader')
    try:
        exec(compile('assert False', '<assertion-sentinel>', 'exec', optimize=0), {})
    except AssertionError:
        assertion_sentinel = True
    else:
        assertion_sentinel = False
    candidate_sentinel = {}
    exec(compile('debug = __debug__', '<candidate-sentinel>', 'exec'), candidate_sentinel)
    if not assertion_sentinel or candidate_sentinel['debug'] != (sys.flags.optimize == 0):
        raise RuntimeError('assertion or candidate optimization sentinel failed')
    module = load(test, '_r21_checked_unittest')
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    count = suite.countTestCases()
    if count <= 0:
        raise RuntimeError('zero discovered tests')
    started = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    changed = [name for name, digest in pinned.items()
               if hashlib.sha256((repo / name).read_bytes()).hexdigest() != digest]
    payload = dict(test=str(test), test_sha256=hashlib.sha256(test.read_bytes()).hexdigest(),
                   candidate_commit=candidate_sha, candidate_path=candidate.relative_to(repo).as_posix(),
                   candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                   source_sha256=pinned, changed_during_run=changed,
                   optimize=sys.flags.optimize, count=count, run=result.testsRun,
                   failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
                   seconds=time.perf_counter() - started,
                   assertion_sentinel=assertion_sentinel,
                   candidate_optimization_sentinel=True,
                   passed=result.wasSuccessful() and result.testsRun == count and not result.skipped and not changed)
    if hasattr(module, 'ACTOR_MEASUREMENTS'):
        payload['actor_measurements'] = module.ACTOR_MEASUREMENTS
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(payload))
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('test', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--candidate-sha', required=True)
    args = parser.parse_args()
    raise SystemExit(not run(args.test, args.out, args.candidate, args.candidate_sha)['passed'])
