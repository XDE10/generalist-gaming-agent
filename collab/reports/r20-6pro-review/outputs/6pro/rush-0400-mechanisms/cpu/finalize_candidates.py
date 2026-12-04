"""[CPU 功能验证] Freeze independent candidates and the eight-way composition receipt."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
REPO=next(p for p in OUT.parents if (p/'.git').exists())
BASE=REPO/'collab/reports/r20-rush-0400/entry.ipynb'
SDK=Path('D:/Codex/Artifacts/gga-r19-gates/rush-0400/deadline/cpu-shape-130/official')
STAGING=Path('D:/Codex/Artifacts/gga-rush-6pro-audit-tmp/borrowed_eyes/implementation')
FINAL=OUT/'candidates/final'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def command(args,name):
    p=subprocess.run([sys.executable,*map(str,args)],capture_output=True,text=True,timeout=60)
    (HERE/(name+'.log')).write_text(p.stdout+p.stderr,encoding='utf-8')
    if p.returncode:raise RuntimeError(name+' failed: '+p.stdout[-3000:]+p.stderr[-3000:])
    print(name+': PASS',flush=True)

def main():
    assert sha(BASE)=='7e021ad14989fd289f04fe711fe56a7243ed143cdbee74aa9adcf330351fea99'
    assert sha(STAGING/'evidence.py')=='3da9148a73006e443db2a0d8cdfc06f26a92a328b409b6e30ab19dc26082502a'
    for name in ('evidence.py','integration.py','build.py','test_evidence.py','test_notebook.py',
                 'profile_cpu.py','dryrun.py','smoke_dryrun.py','test_dryrun_timeout.py',
                 'README.md','source-index.json','cpu-evidence-final-cloud.log',
                 'cpu-notebook-results-final-cloud.json','cpu-notebook-results-ui-centers-cloud.json',
                 'cpu-dryrun-timeout-final-cloud.json','cpu-dryrun-timeout-bounded-cloud.json'):
        shutil.copyfile(STAGING/name,OUT/'commit2'/name)
    shutil.copyfile(STAGING/'build.py',OUT/'commit2/apply_eyes.py')
    shutil.copyfile(STAGING/'evidence.py',OUT/'commit3/evidence.py')
    shutil.copyfile(STAGING/'paper-mechanisms.md',OUT/'literature/borrowed-eyes-paper-mechanisms.md')
    records={}
    for name,factors in [('rtc',['rtc']),('eyes',['eyes']),('modal',['modal']),('combined',['rtc','eyes','modal'])]:
        command([OUT/'build_candidate.py','--base',BASE,'--out',FINAL/name,'--factors',*factors],name+'-final-build')
        records[name]=json.loads((FINAL/name/'manifest.json').read_bytes())
    command(['-m','unittest','discover','-s',OUT/'commit1','-p','test_rtc.py','-v'],'rtc-final-unit')
    command(['-m','unittest','discover','-s',OUT/'commit2','-p','test_evidence.py','-v'],'eyes-final-unit')
    command([OUT/'commit2/test_notebook.py',BASE,SDK,HERE/'eyes-final-api.json','--skip-benchmark'],'eyes-final-api')
    command(['-m','unittest','discover','-s',OUT/'commit3','-p','test_modal.py','-v'],'modal-final-unit')
    command([HERE/'test_composition.py',BASE,SDK,HERE/'composition-final.json'],'composition-final')
    composition=json.loads((HERE/'composition-final.json').read_bytes())
    assert composition['built_source_sha256']==records['combined']['tested_source_sha256']
    assert records['rtc']['agent_sha256']==json.loads((HERE/'final-350ms/rtc.json').read_bytes())['agent_sha256']
    report=dict(evidence_state='CPU 功能验证',baseline_sha256=sha(BASE),candidates=records,
                rtc_unit_tests=6,eyes_ledger_tests=17,eyes_api_tests=8,modal_tests=10,
                flag_combinations=composition['combinations_passed'],gpu_executions=0,
                performance_gate='BLOCKED',game_score=None,official_score=None)
    (HERE/'final-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
