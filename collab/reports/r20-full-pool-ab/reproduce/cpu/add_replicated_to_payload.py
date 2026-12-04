"""Stage the separately scored replicated cases alongside the unchanged Forge jobs."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import zipfile

DIR=Path(__file__).resolve().parent
HOME=DIR.parent

def once(text, original, replacement):
    if text.count(original)!=1:
        raise ValueError(f"expected one source anchor: {original!r}")
    return text.replace(original,replacement,1)

def run_pair(source):
    source=once(source,"arm, split, key, seed_arg, frames_arg, output = sys.argv[1:7]",
        """arm, split, key, seed_arg, frames_arg, output = sys.argv[1:7]
raw_only = split == 'replicated_raw'
cpu_smoke = arm == 'cpu-smoke'
if cpu_smoke and not raw_only:
    raise ValueError('CPU smoke is limited to staged raw fixtures')
if sys.platform == 'win32' and not hasattr(os, 'getloadavg'):
    def unavailable_loadavg():
        raise OSError('Unix load average is unavailable')
    os.getloadavg = unavailable_loadavg""")
    source=once(source,"if arm not in ('upstream','pr18'):", "if arm not in ('upstream','pr18','cpu-smoke'):")
    start=source.index("module_spec=importlib.util.spec_from_file_location")
    end=source.index("if '--import-only'",start)
    original=source[start:end]
    assert "agent=module.Agent()" in original
    source=source[:start]+"if cpu_smoke:\n    module = None\n    agent = None\nelse:\n"+''.join(f"    {line}\n" for line in original.splitlines())+source[end:]
    source=once(source,"catalog=load_forge_catalog(split)",
        """if raw_only:
    catalog=json.loads((PROJECT_ROOT/'forge_replicated_raw.json').read_bytes())['games']
else:
    catalog=load_forge_catalog(split)""")
    source=once(source,"action=agent.step(obs,tools)", "action=Action('skip') if cpu_smoke else agent.step(obs,tools)")
    source=once(source,"ctl=getattr(agent.gemma,'ctl',None)", "ctl=getattr(getattr(agent,'gemma',None),'ctl',None)")
    source=once(source,"raw_score=raw,normalized_score=normalize(raw,float(scoring['reference']),scoring['direction'],floor_of(scoring)),",
        """raw_score=raw,
            normalized_score=None if raw_only else normalize(raw,float(scoring['reference']),scoring['direction'],floor_of(scoring)),""")
    source=once(source,"coach_stats=module.COACH_STATS,wall_seconds=time.monotonic()-started,ok=True)",
        """coach_stats={} if cpu_smoke else module.COACH_STATS,wall_seconds=time.monotonic()-started,ok=True)
if raw_only:
    result.update(score_scope='replicated_raw', original_source_sha256=game_spec['source_sha256'],
                  terminal_phase=truth.get('phase'), score_reference_status='not_calibrated_for_600_seconds')""")
    ast.parse(source)
    return source.encode()

def evaluate(source):
    source=once(source,"import json\n","import json\nimport math\n")
    source=once(source,"    result = work/'result.json'\n    result.write_text(json.dumps(dict(case=case, order=order, arms=scored,\n           session=job['session'], server=server, manifest=json.loads((root/'manifest.json').read_bytes()),\n           normalized_delta=updated['normalized_score']-original['normalized_score']), indent=2, allow_nan=False))",
        """    if case['split'] == 'replicated_raw':
        if original['original_source_sha256'] != updated['original_source_sha256']:
            raise RuntimeError('Unmodified source identity differs')
        raw_scores = [row['raw_score'] for row in (original, updated)]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in raw_scores):
            raise RuntimeError('Replicated raw score is unavailable or invalid')
        if any(row['normalized_score'] is not None or row.get('score_scope') != 'replicated_raw'
               for row in (original, updated)):
            raise RuntimeError('Replicated raw score scope is invalid')
        metric = {'score_scope': 'replicated_raw', 'raw_delta': raw_scores[1] - raw_scores[0]}
    else:
        metric = {'normalized_delta': updated['normalized_score'] - original['normalized_score']}
    result = work/'result.json'
    result.write_text(json.dumps(dict(case=case, order=order, arms=scored,
           session=job['session'], server=server, manifest=json.loads((root/'manifest.json').read_bytes()),
           **metric), indent=2, allow_nan=False))""")
    ast.parse(source)
    return source.encode()

def build(args):
    cases=json.loads(args.cases.read_bytes())
    assert len(cases)==30 and all(x['split'] in ('main','blindspot') for x in cases)
    with zipfile.ZipFile(args.raw) as raw, zipfile.ZipFile(args.base) as base:
        spec=json.loads(raw.read('forge_replicated_raw.json'))
        games=spec['games']
        assert len(games)==48
        with zipfile.ZipFile(args.output,'w',zipfile.ZIP_DEFLATED) as new:
            names=set()
            for record in base.infolist():
                body=base.read(record)
                if record.filename=="run_pair.py":
                    body=run_pair(body.decode())
                if record.filename=="evaluate.py":
                    body=evaluate(body.decode())
                new.writestr(record,body)
                names.add(record.filename)
            new.writestr("harness/forge_replicated_raw.json",raw.read("forge_replicated_raw.json"))
            new.writestr("harness/forge_replicated_raw_report.json",raw.read("forge_replicated_raw_report.json"))
            for key,row in sorted(games.items()):
                rel=PurePosixPath(row['entry'])
                assert not rel.is_absolute() and '..' not in rel.parts and rel.parts[0]=='replicated_raw'
                path=f'harness/{rel}'
                assert path not in names
                new.writestr(path,raw.read(str(rel)))
                cases.append({'split':'replicated_raw','game':key,'seed':42,'frames':12000})
    assert len(cases)==78 and len({case['game'] for case in cases})==78
    args.cases_output.write_text(json.dumps(cases,indent=2),encoding='utf-8')
    assert args.output.stat().st_size < 50_000_000
    print(json.dumps(dict(cases=len(cases),archive=str(args.output),bytes=args.output.stat().st_size,
                          sha256=sha256(args.output.read_bytes()).hexdigest())),flush=True)

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=HOME/'payload.zip')
    p.add_argument('--cases',type=Path,default=HOME/'cases.json')
    p.add_argument('--raw',type=Path,default=DIR/'forge-replicated-raw.zip')
    p.add_argument('--output',type=Path,default=DIR/'payload-with-replicated-raw.zip')
    p.add_argument('--cases-output',type=Path,default=DIR/'cases-with-replicated-raw.json')
    build(p.parse_args())
