import json, os, subprocess, sys, time, traceback
from pathlib import Path

ROOT=Path("/content/r16-ab")
RUN=ROOT/"long-run"
REPO=RUN/"repo"
PLAN=[(42,0,3),(42,3,3),(42,6,4),(43,0,5)]
STATE={"phase":"preparing","target_episode_seconds":27_000,"episode_seconds":600,"completed":[],
       "plan":[{"seed":seed,"offset":offset,"cases":cases} for seed,offset,cases in PLAN],
       "checkout":subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()}
def save():
    target=RUN/"status.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(STATE,indent=2))
    temp.replace(target)
def running(pid):
    try: return Path("/proc",str(pid),"stat").read_text().split()[2]!="Z"
    except FileNotFoundError: return False
def run():
    save()
    marker=ROOT/"browser-repair.pid"
    if not marker.exists(): raise RuntimeError("Browser repair was not started")
    pid=int(marker.read_text())
    while running(pid): time.sleep(2)
    browser=next((ROOT/"browsers").glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"))
    ldd=subprocess.check_output(["ldd",str(browser)],text=True)
    missing=[line.strip() for line in ldd.splitlines() if "not found" in line]
    if missing: raise RuntimeError("Browser still missing libraries: "+", ".join(missing))
    proof=json.loads((ROOT/"three-image-nextn.json").read_text())
    telemetry=proof["telemetry"]
    if proof["status"]!="ready" or not proof["schema_valid"] or telemetry["input_contract"]["image_count"]!=3 or telemetry["spec_draft_tokens"]<=0:
        raise RuntimeError("Previous three-image/NEXTN evidence is invalid")
    env={**os.environ,"PYTHONPATH":str(REPO/"data"),"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
         "HF_DATASETS_OFFLINE":"1","PLAYWRIGHT_BROWSERS_PATH":str(ROOT/"browsers"),"GGA_HEADLESS":"1"}
    expected=set()
    for number,(seed,offset,cases) in enumerate(PLAN,1):
        report=RUN/f"batch-{number}.json"
        STATE.update(phase="evaluating",active_batch=number,batch_started_unix=time.time())
        save()
        print("START_600S_BATCH",number,"seed",seed,"offset",offset,"cases",cases,flush=True)
        subprocess.run([sys.executable,"-u","-m","scripts.run_r16_factor_ab","--route",str(ROOT/"route.json"),
                        "--baseline-hero",str(ROOT/"baseline-hero.py"),"--baseline-hero-sha256",
                        "afd6a10c768143c1a96c401416a4c5ca3d1a5b751ac6ed91d7f6f7675462e2be",
                        "--output",str(report),"--case-offset",str(offset),"--cases",str(cases),"--seed",str(seed)],
                        cwd=REPO,env=env,check=True)
        observed=json.loads(report.read_text())
        identities={(row["seed"],row["game_id"],row["arm"]) for row in observed["rows"]}
        if (observed.get("status")!="complete" or observed["episode_seconds"]!=600
                or len(observed["rows"])!=cases*3 or len(identities)!=cases*3 or identities & expected):
            raise RuntimeError(f"Invalid or duplicate episode records for batch {number}")
        expected.update(identities)
        STATE["completed"].append({"batch":number,"seed":seed,"episodes":len(identities),
                                   "mean_paired_delta":observed["mean_paired_delta"],"report":report.name})
        STATE["completed_episode_seconds"]=len(expected)*600
        save()
    if STATE["completed_episode_seconds"]<STATE["target_episode_seconds"]:
        raise RuntimeError("The completed episode total is below the authorized target")
    STATE.update(phase="complete",active_batch=None)
    save()
    print("SEVEN_HOUR_QUEUE_COMPLETE",STATE["completed_episode_seconds"],flush=True)
try:
    run()
except Exception as error:
    STATE.update(phase="failed",error=f"{type(error).__name__}: {error}")
    save()
    raise
