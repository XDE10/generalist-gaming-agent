from pathlib import Path
from types import SimpleNamespace
import asyncio
import collections
import gzip
import hashlib
import json
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
PAYLOAD = HERE.parent.parent / 'full-pool-ab/cpu/payload-with-replicated-raw.zip'
sys.path.insert(0, str(PAYLOAD) + '/official')
from gga.inputs import Inputs

class Page:
    def __init__(self, host):
        self.host = host
        self.xy = (0, 0)
        self.events = []
        self.keyboard = SimpleNamespace(down=self.key, up=self.ignore)
        self.mouse = SimpleNamespace(down=self.pointer, up=self.ignore, move=self.move, wheel=self.ignore)

    async def ignore(self, *args, **kwargs):
        pass

    async def evaluate(self, *args):
        return True

    async def key(self, key):
        code = 'Key' + key.upper() if len(key) == 1 and key.isalpha() else key
        if code == ' ':
            code = 'Space'
        self.events.append(dict(frame=self.host.frame, kind='key', code=code))

    async def move(self, x, y):
        self.xy = (x, y)

    async def pointer(self, button):
        self.events.append(dict(frame=self.host.frame, kind='pointer', x=self.xy[0], y=self.xy[1], button=button))


async def replay(trace):
    host = SimpleNamespace(frame=0, episode_frame=0, viewport=(800, 800), frame_limit=3600)
    host.elapsed = lambda: host.frame / 20
    host.page = Page(host)
    inputs = Inputs(host)
    replies = {r['receipt']['frame']: r for r in trace['decisions']}
    assert len(replies) == len(trace['decisions'])
    for frame in range(802):
        host.frame = host.episode_frame = frame
        row = replies.get(frame)
        if row is not None:
            assert row['receipt']['ok'] and not row['receipt'].get('dropped')
            outcome = await inputs.start_at_point(row['tool'], row['params'])
            assert outcome.get('replaced') == row['receipt'].get('replaced'), (frame, outcome, row['receipt'])
        else:
            await inputs._lock_apply_due()
    return host.page.events


def run():
    path = HERE / 'crate-source-pinned.html'
    with zipfile.ZipFile(PAYLOAD) as archive:
        path.write_bytes(archive.read('harness/games/S23_crate_vault/index.html'))
    expected = '54084ca49d8f203043066d61b54f61bf6569451be82eb1ca2c1a56e75385e327'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    results = {}
    for label in ('pr18', 'without_receipt_text'):
        trace = json.loads(gzip.decompress((HERE/f'{label}.trace.json.gz').read_bytes()))
        events = asyncio.run(replay(trace))
        checkpoints = [r for r in trace['score_checkpoints'] if r['frame'] <= 801]
        process = subprocess.run(['node',str(HERE/'crate_replay_vm.cjs'),str(path)],
            input=json.dumps(dict(events=events,checkpoints=checkpoints)), text=True,
            capture_output=True,check=True,timeout=9)
        output = json.loads(process.stdout)
        assert not output['checkpoint_mismatches'], output['checkpoint_mismatches']
        rows = output.pop('rows')
        report = [r for r in rows if 280<=r['frame']<=800]
        results[label] = dict(**output, classification=dict(collections.Counter(
                r['effect'] for r in report)), key_classification=dict(collections.Counter(
                (r.get('code','pointer') + ':' + r['effect']) for r in report)),
            first_events=report[:16], first_wall=next((r for r in report if r['effect']=='wall'),None))
    (HERE/'crate-window-replay.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:{f:v for f,v in row.items() if f not in ('first_events','first_wall')} for k,row in results.items()},indent=2))


if __name__ == '__main__':
    run()
