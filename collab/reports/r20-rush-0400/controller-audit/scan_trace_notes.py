from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import hashlib
import json
import re
import subprocess
import sys

out = Path(__file__).resolve().parent
inputs = out.parents[1] / 'full-pool-ab' / 'fast-results'
traces = []
for path in sorted(inputs.glob('*.json')):
    summary = json.loads(path.read_bytes())
    for arm, data in sorted(summary['arms'].items()):
        trace = data.get('decision_trace')
        traces.append((path.stem, arm, trace))

def inspect(item):
    game, arm, trace = item
    result = dict(game=game, arm=arm, recorded_wall_clock_notes=None, controller_error_notes=None)
    if not trace:
        return result
    response = subprocess.run(
        ['wsl.exe', '-e', 'bash', '-lc', 'source ~/.proxy_env.sh; exec "$@"',
         'rclone', 'rclone', 'cat', trace['drive'], '--contimeout', '8s', '--timeout', '20s'],
        capture_output=True, timeout=60,
    )
    response.check_returncode()
    raw = response.stdout
    if hashlib.sha256(raw).hexdigest() != trace['sha256']:
        raise ValueError(f'Hash mismatch: {game}/{arm}')
    payload = json.loads(gzip.decompress(raw))
    hits = []
    count = 0
    def visit(value):
        nonlocal count
        if isinstance(value, dict):
            note = value.get('action_note')
            if isinstance(note, str):
                count += 1
                if re.search(r'\[ctl\]\s*error:|ctl tracker error:', note, re.I):
                    hits.append(note)
            for child in value.values():
                if isinstance(child, (dict, list)):
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(payload)
    return {**result, 'sha256':trace['sha256'], 'recorded_wall_clock_notes':count,
            'controller_error_notes':hits}

destination = out / 'historical-trace-note-scan.json'
if '--retry' in sys.argv and destination.exists():
    cached = {(row['game'], row['arm']): row for row in json.loads(destination.read_bytes())
              if 'scan_error' not in row}
else:
    cached = {}
def inspect_or_reuse(item):
    key = item[:2]
    return cached[key] if key in cached else inspect(item)

with ThreadPoolExecutor(max_workers=2) as pool:
    futures = [pool.submit(inspect_or_reuse, item) for item in traces]
    rows = []
    for item, future in zip(traces, futures):
        try:
            rows.append(future.result())
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
            rows.append(dict(game=item[0],arm=item[1],scan_error=type(error).__name__,detail=str(error)))
destination.write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(json.dumps(rows),flush=True)

