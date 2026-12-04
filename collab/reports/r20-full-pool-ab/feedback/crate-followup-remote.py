from pathlib import Path
import hashlib,json,os,subprocess,sys,time
root=Path('/content/gga-public-pair')
work=root/'crate-ablation'
drive='mydrive:gga_game_pool/g4_stage2/full_pool_fast180_20261204/crate-ablation'
def put(path):
    cmd=['rclone','--config',str(root/'drive.conf'),'--contimeout','10s','--timeout','25s']
    dest=f'{drive}/{path.name}'
    subprocess.run([*cmd,'copyto',str(path),dest],timeout=60,check=True)
    assert hashlib.sha256(subprocess.check_output([*cmd,'cat',dest],timeout=40)).digest()==hashlib.sha256(path.read_bytes()).digest()
    return dest
def run():
    rows={}
    for label,toggle in [('pr18',False),('without_receipt_text',True)]:
        path=work/f'{label}.json'
        if not path.exists():
            subprocess.run([sys.executable,'-B','-u',str(root/'run_pair_trace.py'),'pr18','blindspot',
                's23_crate_vault','42','3600',str(path)],cwd=work,
                env={**os.environ,'PYTHONHASHSEED':'0','GGA_RECEIPT_TEXT_ABLATION':str(int(toggle))},timeout=365,check=True)
        row=json.loads(path.read_bytes())
        row['trace_drive']=put(path.with_suffix('.trace.json.gz'))
        put(path)
        rows[label]=row
    a,b=rows.values()
    assert all(a[k]==b[k] for k in ('seed','source_sha256','episode_frames','viewport'))
    summary=work/'summary.json'
    summary.write_text(json.dumps(dict(arms=rows,delta=b['raw_score']-a['raw_score'],
        scope='Single paired 180 s screen, PR18 unchanged versus removal of Coach receipt paragraph'),indent=2,allow_nan=False))
    print('ABLATION_ARCHIVED',put(summary),flush=True)
if __name__=='__main__':
    run()
