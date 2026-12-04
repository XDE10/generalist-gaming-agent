"""Run one fixture at a time against the merged payload and check raw-only semantics."""
import json
from pathlib import Path
import os
import subprocess
import sys
import zipfile

out=Path(__file__).resolve().parent
stage=out/"replicated-lockstep-smoke"
stage.mkdir(exist_ok=True)
with zipfile.ZipFile(out/"payload-with-replicated-raw.zip") as payload:
    payload.extractall(stage)
cases=("rep_replicated_fredygames_block_coding_games","rep_synthetic_batch2_s36_slingshot_arc")
for case in cases:
    target=out/f"replicated-lockstep-{case}.json"
    cmd=[sys.executable,"-B","-u",str(stage/"run_pair.py"),"cpu-smoke","replicated_raw",case,"42","24",str(target)]
    completed=subprocess.run(cmd,env={**os.environ,"GGA_PAIR_ROOT":str(stage)},cwd=stage,timeout=95,check=True)
    result=json.loads(target.read_bytes())
    assert result["ok"] and result["episode_frames"]==24 and result["game_id"]==case
    assert result["seed"]==42 and result["normalized_score"] is None and type(result["raw_score"]) in (int,float)
    print("VERIFIED",case,result["terminal_phase"],result["raw_score"],flush=True)
