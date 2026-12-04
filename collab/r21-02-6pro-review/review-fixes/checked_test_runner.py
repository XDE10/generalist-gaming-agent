"""Run an existing test script without stripping its checks under python -O.

The test script and its fixture loader are compiled with optimize=0, retaining
both test assertions and fixture preconditions. The loader's ordinary
compile(candidate_cell, ..., 'exec') uses the interpreter's -O optimization
level. Thus optimized candidate code faces the same checks as normal code.
This never imports or executes notebook startup cells.
"""
from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: checked_test_runner.py TEST_SCRIPT [ARGS...]')
    script = Path(sys.argv[1]).resolve()
    root = Path(__file__).resolve().parent
    allowed = {root/'test_preflight.py', root/'test_gate_evidence.py'}
    if script.parent != root/'tests' and script not in allowed:
        raise ValueError('only this review package test scripts are accepted')
    # Verify the test-side assertion is active even when the process has -O.
    try:
        exec(compile('assert False, "test assertion sentinel"', '<assertion-sentinel>', 'exec', optimize=0), {})
    except AssertionError:
        pass
    else:
        raise RuntimeError('test assertion sentinel was optimized away')
    # The implicit compile optimization follows the interpreter, not the
    # optimize=0 setting used to compile this test/fixture module.
    if eval(compile('__debug__', '<candidate-optimization-sentinel>', 'eval')) is not (sys.flags.optimize == 0):
        raise RuntimeError('candidate compile optimization did not follow the process')
    fixture = root/'tests/runtime_loader.py'
    loader = ModuleType('runtime_loader')
    loader.__file__ = str(fixture)
    loader.__package__ = None
    loader.__cached__ = None
    sys.modules['runtime_loader'] = loader
    exec(compile(fixture.read_bytes(), str(fixture), 'exec', optimize=0), loader.__dict__)
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    namespace = {'__name__':'__main__', '__file__':str(script), '__package__':None,
                 '__cached__':None, '__spec__':None}
    exec(compile(script.read_bytes(), str(script), 'exec', optimize=0), namespace)


if __name__ == '__main__':
    main()
