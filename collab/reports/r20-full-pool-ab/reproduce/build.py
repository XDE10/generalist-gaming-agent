import ast
import json
import pathlib
import zipfile

root = pathlib.Path(__file__).resolve().parent
source = root.parent / 'colab-public-pair' / 'payload.zip'
with zipfile.ZipFile(source) as original, zipfile.ZipFile(root / 'payload.zip', 'w', zipfile.ZIP_DEFLATED) as bundle:
    for entry in original.infolist():
        data = original.read(entry)
        if entry.filename == 'runtime.py':
            code = data.decode().replace('CFG = dict(', 'COACH_SLOT_PER_GAME = False\nCFG = dict(', 1)
            code = code.replace('MAXREQ=3 if COACH_SLOT_PER_GAME else 2', 'MAXREQ=4')
            code = code.replace('CUDAGRAPH_MAXBS=3 if COACH_SLOT_PER_GAME else 2', 'CUDAGRAPH_MAXBS=4')
            code = code.replace('MAMBA_CACHE=24 if COACH_SLOT_PER_GAME else 16', 'MAMBA_CACHE=32')
            ast.parse(code)
            data = code.encode()
        if entry.filename == 'run_pair.py':
            code = data.decode()
            code = code.replace('arm,idx=sys.argv[1],int(sys.argv[2])', 'arm, split, key, seed_arg, frames_arg, output = sys.argv[1:7]')
            code = code.replace('seed=42\nframes=12000', 'seed=int(seed_arg)\nframes=int(frames_arg)')
            code = code.replace("catalog=load_forge_catalog('blindspot')\nkey=sorted(catalog)[idx]", 'catalog=load_forge_catalog(split)')
            code = code.replace("holdout='blindspot'", 'holdout=split')
            code = code.replace("game.initialize({'minutes':10})", "game.initialize({'minutes':frames/(FPS*60)})")
            code = code.replace("print('PAIR_START',arm,idx,flush=True)", "print('PAIR_START',arm,split,key,seed,flush=True)\nnext_report=240")
            code = code.replace("        terminal=obs.info.get('remaining_s')==0", "        if frame>=next_report:\n            print('PROGRESS',arm,key,frame,flush=True)\n            next_report=frame+240\n        terminal=obs.info.get('remaining_s')==0")
            code = code.replace("dst=root/f'pair-{idx}-{arm}.json'", 'dst=Path(output)')
            ast.parse(code)
            data = code.encode()
        if entry.filename == 'prepare_remote.py':
            code = data.decode()
            begin = code.index('def browser():')
            end = code.index('def copy(group):')
            browser = """def browser():
    env = {**offline, **{key: '' for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy')}}
    run(sys.executable,'-m','pip','--disable-pip-version-check','install','playwright',env=env,timeout=150)
    run(sys.executable,'-m','playwright','install','chromium','--only-shell',env=env,timeout=220)
    shell=next(p for p in (root/'browsers').rglob('chrome-headless-shell') if p.is_file())
    ldd=subprocess.check_output(['ldd',str(shell)],text=True,timeout=15)
    packages={'libatk-1.0.so.0':'libatk1.0-0t64','libatk-bridge-2.0.so.0':'libatk-bridge2.0-0t64',
              'libXcomposite.so.1':'libxcomposite1','libatspi.so.0':'libatspi2.0-0t64'}
    missing=[pkg for lib,pkg in packages.items() if f'{lib} => not found' in ldd]
    if missing:
        run('apt-get','-y','install',*missing,timeout=150)
    run(sys.executable,'-c','import cv2, numpy, PIL; from playwright.sync_api import sync_playwright; p=sync_playwright().start(); b=p.chromium.launch(headless=True); b.close(); p.stop()',env=env,timeout=35)

"""
            code = code[:begin] + browser + code[end:]
            code = code.replace('time.monotonic()+900','time.monotonic()+1500')
            code = code.replace("return {'model':model,", "return {'max_running_requests': info.get('max_running_requests'), 'model':model,")
            ast.parse(code)
            data = code.encode()
        bundle.writestr(entry, data)
    for name in ('evaluate.py',):
        bundle.write(root / name, name)
    manifest = []
    for split, name in (('blindspot', 'forge_holdout_blindspot.json'), ('main', 'forge_games.json')):
        catalog = json.loads(original.read(f'harness/games/{name}'))['games']
        for key, spec in sorted(catalog.items()):
            assert f"harness/{spec['entry']}" in original.namelist()
            manifest.append(dict(split=split, game=key, seed=42, frames=12000))
(root / 'cases.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
assert len(manifest) == 30 and len({case['game'] for case in manifest}) == 30
print('Prepared', len(manifest), 'unique Forge games', (root / 'payload.zip').stat().st_size)
