import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

root = Path(r"D:\Projects\generalist-gaming-agent")
sys.path[:0] = [str(root), str(root / "data")]
os.environ["GGA_ROOT"] = str(root / "data")
if not hasattr(os, "getloadavg"):
    def unavailable():
        raise OSError("loadavg unavailable")
    os.getloadavg = unavailable
from gga.lockstep import CADENCE, FPS
from src.game_forge import lockstep_adapter as h

KEY="s23_crate_vault"
case=h.ForgeCase(KEY,seed=42,holdout="blindspot",episode_frames=120,mode="idle")
spec=h.load_forge_catalog("blindspot")[KEY]
result=h.EpisodeResult(KEY,False,42,"idle",[800,800],120,"seed=42",dict(spec["scoring"]),holdout="blindspot")
rows=[]
actions=[
 ("opening","click",{"x":400,"y":520}),
 ("walk","press_key",{"key":"ArrowUp"}),
 ("blocked_wall","press_key",{"key":"ArrowUp"}),
 ("return","press_key",{"key":"ArrowDown"}),
 ("solve","press_key",{"key":"ArrowLeft"}),
]
truth=h._TRUTH_JS.replace("best_score: b?.getBestScore?.(),","best_score: b?.getBestScore?.(), hero: b?.getHeroPos?.(), steps: b?.getHealth?.(),")
assert truth != h._TRUTH_JS
with h._EPISODE_LOCK,h._episode_environment(42,"seed=42"),ExitStack() as stack:
 stack.enter_context(h._scoped_attribute(h,"_TRUTH_JS",truth))
 game=h._configure_game(stack,case,spec,result)
 stack.callback(game.stop)
 recorder=h._TruthRecorder(game._browser,[800,800],120)
 recorder.install(stack,game,CADENCE)
 game.initialize({"minutes":120/(FPS*60)})
 index=0
 wait=0
 while True:
  obs=game.get_observation()
  if obs.info.get("remaining_s")==0: break
  if index<len(actions) and not wait:
   tag,tool,params=actions[index]
   receipt=game.handle_tool(tool,params)
   rows.append(dict(tag=tag,source_frame=obs.frame,receipt=receipt,params=params))
   index+=1
   wait=2
  else:
   game.handle_tool("skip",{})
   if wait: wait-=1
 game._driver.result(timeout=15)
 assert not game.driver_error and not recorder.errors, (game.driver_error,recorder.errors)
 for row in rows:
  effective=row["receipt"]["frame"]
  for name in ("pre","post"):
   sample=recorder.by_frame[(effective,name)]
   row[name]={k:sample[k] for k in ("phase","score","hero","steps")}
 assert len(rows)==5 and all(r["receipt"]["ok"] for r in rows),rows
 assert rows[1]["pre"]["hero"]!=rows[1]["post"]["hero"] and rows[1]["pre"]["score"]==rows[1]["post"]["score"],rows
 assert rows[2]["pre"]==rows[2]["post"],rows
 assert rows[4]["post"]["score"]>rows[4]["pre"]["score"],rows
 for row in rows:
  print(row["tag"],row["receipt"]["ok"],row["receipt"]["frame"],row["pre"],row["post"],flush=True)
Path(__file__).with_name("crate-action-effect-cpu.json").write_text(json.dumps(
 dict(game=KEY,seed=42,scope="controlled CPU fixture, not model play",rows=rows),indent=2),encoding="utf-8")
