"""Run the frozen C1 registered CPU audit on the authorized Windows device."""
import json, subprocess, sys
from pathlib import Path
repo = Path("D:/Projects/generalist-gaming-agent")
commit = "a4e6984d8e0c2589c960d0a452ca667bf5a38ae1"
rf = Path("collab/r21-02-6pro-review/review-fixes")
out = Path("collab/r21-07-m2-closed")
if subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()!=commit:
    raise RuntimeError("frozen HEAD drift")
paths = [rf/"benchmark_r21_07.py",rf/"r21_07_performance_gate.py",rf/"benchmark_r21.py",
 rf/"benchmark_full_perception.py",rf/"tests/runtime_loader.py",rf/"eyes-r4-fix/entry.ipynb",
 out/"evidence/m2_visual_annotations.json",out/"evidence/admitted_pack_viewports.json",
 out/"build_visual_annotations.py",out/"evidence/m2_low_contrast_grid_annotations.json",
 out/"build_low_contrast_grid_annotations.py",out/"evidence/wip-23c9ea-entry.ipynb",
 out/"handoff/be_ui_candidates-137.py",Path("collab/r21-02-6pro-review/frozen-source/eyes-r4/verify_r4.py")]
normalized=[]
for p in paths:
    expected=subprocess.check_output(["git","-C",str(repo),"show",commit+":"+p.as_posix()])
    current=(repo/p).read_bytes()
    if current!=expected:
        if current.replace(b"\r\n",b"\n")!=expected:raise RuntimeError("non-line-ending source drift: "+str(p))
        (repo/p).write_bytes(expected);normalized.append(p.as_posix())
result=out/"results/frozen-run-a4e6984-windows"
log=Path("D:/Codex/Artifacts/gga-r21-07/6pro-cpu-diagnostic/frozen-c1-windows.log")
print(json.dumps({"stage":"verified_frozen_sources","commit":commit,"files":len(paths),"normalized_line_endings":normalized}),flush=True)
command=[sys.executable,str(rf/"benchmark_r21_07.py"),str(rf/"eyes-r4-fix/entry.ipynb"),
 "--repo",".","--candidate-sha",commit,"--wip",str(out/"evidence/wip-23c9ea-entry.ipynb"),
 "--wip-detector",str(out/"handoff/be_ui_candidates-137.py"),
 "--legacy-verifier","collab/r21-02-6pro-review/frozen-source/eyes-r4/verify_r4.py",
 "--handoff",str(out/"handoff"),"--out",str(result)]
with log.open("x",encoding="utf-8") as stream:
    completed=subprocess.run(command,cwd=repo,stdout=stream,stderr=subprocess.STDOUT)
print(json.dumps({"stage":"finished","returncode":completed.returncode,"log":str(log)}),flush=True)
report=repo/result/"performance_report.json"
if report.exists():
    body=json.loads(report.read_text())
    print(json.dumps({"decision":body["decision"],"environment":body.get("environment"),
     "checks":[c for c in body["checks"] if not c["passed"]]},indent=2),flush=True)
else:
    print(log.read_text()[-8000:],flush=True)
raise SystemExit(completed.returncode)
