"""Archive actual normal/-O negative-control executions without mutating raw data."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
repo = out.parents[3]
gate = repo / 'collab/r21-02-6pro-review/review-fixes/r21_07_performance_gate.py'
code = 'd66b10315a1610f16fdebcd3db332192d1669385'
sha = lambda data: hashlib.sha256(data).hexdigest()
receipt_path = out / 'negative-control-execution-receipt.json'
if receipt_path.exists():
    raise RuntimeError('Refusing to overwrite an existing execution receipt')
reg = json.loads((out / 'registration.json').read_bytes())
if reg['candidate_commit'] != code:
    raise RuntimeError('Frozen candidate identity drift')
raw_sha = sha((out / 'raw_samples.json').read_bytes())
commands = []
for flags, name in (([], 'normal'), (['-O'], 'optimized')):
    dest = out / ('negative-controls-' + name + '.json')
    if dest.exists():
        raise RuntimeError('Refusing to overwrite an existing negative result')
    command = [sys.executable, *flags, str(gate), str(out), '--negative-controls', '--output', str(dest)]
    started = time.time_ns()
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(process.stderr + process.stdout)
    optimize = int(subprocess.check_output([sys.executable, *flags, '-c', 'import sys; print(sys.flags.optimize)'], text=True))
    commands.append({'command': command, 'process_returncode': process.returncode,
                     'interpreter_optimize_flag_with_identical_arguments': optimize,
                     'started_unix_ns': started, 'completed_unix_ns': time.time_ns(),
                     'result_path': dest.name, 'result_sha256': sha(dest.read_bytes()),
                     'stdout_sha256': sha(process.stdout.encode()), 'stderr': process.stderr})
if sha((out / 'raw_samples.json').read_bytes()) != raw_sha:
    raise RuntimeError('Original raw samples changed')
receipt = {'scope': 'Normal and python -O controls on poisoned copies of actual C3 raw measurements; original BLOCK is retained and no positive performance claim follows.',
           'candidate_commit': code, 'gate_sha256': sha(gate.read_bytes()), 'raw_sha256': raw_sha,
           'registration_sha256': sha((out / 'registration.json').read_bytes()),
           'raw_unchanged_after_execution': True, 'runner_sha256': sha(Path(__file__).read_bytes()),
           'commands': commands}
receipt_path.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'receipt_path': str(receipt_path), 'sha256': sha(receipt_path.read_bytes()),
                  'optimize_flags': [c['interpreter_optimize_flag_with_identical_arguments'] for c in commands],
                  'returncodes': [c['process_returncode'] for c in commands]}))
