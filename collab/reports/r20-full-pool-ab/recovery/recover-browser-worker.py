from pathlib import Path
import json
import os
import subprocess
import sys

root = Path('/content/gga-public-pair')
prep = json.loads((root/'prep.json').read_bytes())
if prep.get('phase') != 'failed' or 'browser' not in prep.get('error', ''):
    raise RuntimeError(f'Refusing browser recovery for phase {prep.get("phase")!r}')
for pid in (root/'jobs').glob('*/pid'):
    if (Path('/proc')/pid.read_text().strip()).exists():
        raise RuntimeError(f'Active job: {pid}')
guard = root/'recovery-browser.pid'
if guard.exists() and (Path('/proc')/guard.read_text().strip()).exists():
    raise RuntimeError('Recovery is already running')

body = r"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

r=Path('/content/gga-public-pair')
src=(r/'prepare_remote.py').read_text()
namespace={}
exec(compile(src.split('\ntry:\n    config.chmod',1)[0],str(r/'prepare_remote.py'),'exec'),namespace)
run=namespace['run']
def browser():
    env={**namespace['offline'], **{k:'' for k in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy')}}
    env.update(PIP_DEFAULT_TIMEOUT='20',PIP_RETRIES='2',PLAYWRIGHT_DOWNLOAD_CONNECTION_TIMEOUT='25000')
    try:
        run(sys.executable,'-c','import playwright',env=env,timeout=12)
    except subprocess.SubprocessError:
        run(sys.executable,'-m','pip','--disable-pip-version-check','install','playwright',env=env,timeout=220)
    shell=next((p for p in (r/'browsers').rglob('chrome-headless-shell') if p.is_file()),None)
    if shell is None:
        run(sys.executable,'-m','playwright','install','chromium','--only-shell',env=env,timeout=260)
        shell=next(p for p in (r/'browsers').rglob('chrome-headless-shell') if p.is_file())
    packages={'libatk-1.0.so.0':'libatk1.0-0t64','libatk-bridge-2.0.so.0':'libatk-bridge2.0-0t64',
              'libXcomposite.so.1':'libxcomposite1','libatspi.so.0':'libatspi2.0-0t64','libXtst.so.6':'libxtst6'}
    private=r/'chromium-deps'
    debs=private/'debs'
    debs.mkdir(parents=True,exist_ok=True)
    lib=private/'usr/lib/x86_64-linux-gnu'
    check_bin=shell.with_name(shell.name+'.real') if shell.with_name(shell.name+'.real').is_file() else shell
    for _ in range(4):
        ldd=subprocess.check_output(['ldd',str(check_bin)],env={**env,'LD_LIBRARY_PATH':str(lib)},text=True,timeout=15)
        missing=[line.strip().split()[0] for line in ldd.splitlines() if '=> not found' in line]
        if not missing: break
        old=missing.copy()
        download=[]
        for key in missing:
            pkg=packages[key]
            local=next(iter(debs.glob(pkg+'_*.deb')),None)
            cached=next(iter(Path('/var/cache/apt/archives').glob(pkg+'_*.deb')),None)
            if local is None and cached:
                shutil.copyfile(cached,debs/cached.name)
            elif local is None:
                download.append(pkg)
        if download:
            subprocess.run(['apt-get','-o','Acquire::Retries=2','-o','Acquire::http::Timeout=15','download',*download],
                           cwd=debs,env=env,timeout=110,check=True)
        for file in sorted(debs.glob('*.deb')):
            run('dpkg-deb','-x',str(file),str(private),timeout=15)
        check=subprocess.check_output(['ldd',str(check_bin)],env={**env,'LD_LIBRARY_PATH':str(lib)},text=True,timeout=15)
        if all(f'{key} => not found' in check for key in old): raise RuntimeError(check)
    else:
        raise RuntimeError('Chromium shared libraries remain unresolved')
    if check_bin==shell:
        wrapper=shell.with_name(shell.name+'.wrapper')
        wrapper.write_text('#!/bin/sh\nexport LD_LIBRARY_PATH='+str(lib)+':${LD_LIBRARY_PATH:-}\nexec "'+str(shell)+'.real" "$@"\n')
        wrapper.chmod(0o755)
        shell.rename(shell.with_name(shell.name+'.real'))
        wrapper.rename(shell)
    run(sys.executable,'-c','import cv2,numpy,PIL; from playwright.sync_api import sync_playwright; p=sync_playwright().start(); b=p.chromium.launch(headless=True); q=b.new_page(); q.goto("data:text/html,ready"); assert q.locator("body").inner_text()=="ready"; b.close(); p.stop()',env=env,timeout=45)
    print('RECOVERY_BROWSER_READY',flush=True)
def model():
    inv=namespace['inventory']
    for name,size in inv.items():
        if name.startswith(('model/','draft/')) and (r/'assets'/name).stat().st_size != size:
            raise RuntimeError(f'Staged file mismatch: {name}')
    if not tuple((r/'assets/pennyroyal').rglob('requirements.lock')):
        raise RuntimeError('Staged runtime incomplete')
    print('RECOVERY_REUSING_STAGED_ASSETS',flush=True)
    model=namespace['ready_model']()
    print('RECOVERY_MODEL_READY',flush=True)
    return model
status=namespace['status']
try:
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True,timeout=8).strip()
    if 'RTX PRO 6000' not in gpu and 'G4' not in gpu:
        raise RuntimeError(gpu)
    status('recovering',gpu=gpu)
    with ThreadPoolExecutor(max_workers=2) as pool:
        br=pool.submit(browser)
        sm=pool.submit(model)
        br.result()
        server=sm.result()
    status('ready',gpu=gpu,server=server)
except BaseException:
    status('failed',error=traceback.format_exc())
    raise
"""
path = root/'recovery-browser-worker.py'
path.write_text(body,encoding='utf-8')
compile(body,str(path),'exec')
with (root/'prepare.log').open('ab') as log:
    p = subprocess.Popen([sys.executable,'-B','-u',str(path)],stdout=log,stderr=log,start_new_session=True,cwd=root)
guard.write_text(str(p.pid))
print('RECOVERY_STARTED',p.pid,flush=True)
