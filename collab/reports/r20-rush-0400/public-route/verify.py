from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib
import io
import json
import sys
import tempfile
from concurrent.futures import Future
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from gga.protocol import Action, Observation, tools, validate

ROOT = Path(__file__).resolve().parent

def sha(body):
    return hashlib.sha256(body).hexdigest()

def source(cell):
    return "".join(cell["source"])

def observe(image, info, frame, receipt=None):
    return Observation(image=image, elapsed_s=frame/20, frame=frame, info=info,
                       held={}, last_action=receipt or {})

def test(dataset, fixtures):
    entry = ROOT/"entry.ipynb"
    nb = json.loads(entry.read_bytes())
    manifest = json.loads((ROOT/"manifest.json").read_bytes())
    assert sha(entry.read_bytes()) == manifest["notebook_sha256"]
    registry = json.loads((dataset/"games.json").read_bytes())
    capture = io.StringIO()

    with tempfile.TemporaryDirectory(prefix="verify-", dir=ROOT) as working:
        work = Path(working)
        for cell in nb["cells"]:
            s = source(cell)
            if not s.startswith("%%writefile /kaggle/working/"):
                continue
            name, body = s.split("\n", 1)
            original = name.removeprefix("%%writefile ")
            dest = work/original.removeprefix("/kaggle/working/")
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(body.encode("utf-8"))
            if original in manifest["route_files"]:
                assert sha(dest.read_bytes()) == manifest["route_files"][original]
        sys.path[:0]=[str(work), str(work/"o1")]
        wrapper = source(nb["cells"][31])
        import solvers.dispatch as dispatch
        assert list(dispatch.SOLVERS) == manifest["route_ids"]
        from o1_actions import starter_options
        from o1_agent import START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent
        from o1_perception import Scene
        ns = dict(__name__="__main__", Action=Action, Scene=Scene,
                  CoachConvo=SimpleNamespace, CtlTracker=SimpleNamespace, deque=deque,
                  ToolTable=lambda values:values, COACH_STATS={},
                  coach_reads_menu=lambda notes:False, starter_options=starter_options,
                  STATIC_DISTANCE=STATIC_DISTANCE, START_PATIENCE_S=START_PATIENCE_S,
                  TwoTierAgent=TwoTierAgent)
        tree = ast.parse(source(nb["cells"][13]))
        names = {"QwenAgent", "PROBE_OPEN_S"}
        selected = [n for n in tree.body if getattr(n,"name", None) in names
            or (isinstance(n,ast.Assign) and any(getattr(t,"id",None) in names for t in n.targets))]
        assert len(selected) == 2
        exec(compile(ast.Module(selected,type_ignores=[]),str(entry),"exec"),ns)
        def stub(self, obs, available):
            self.model_elapsed = obs.elapsed_s
            return Action("skip")
        ns["QwenAgent"].step=stub
        exec(compile(source(nb["cells"][19]),str(entry),"exec"),ns)
        baseline = ns["Agent"]
        exec(compile(wrapper,str(entry),"exec"),ns)
        agent = ns["Agent"]()
        assert type(agent.fallback) is baseline
        outcomes = []
        for index,game in enumerate(manifest["route_ids"]):
            group = "hud-a" if index in (0,2) else "hud-b"
            frame = fixtures/group/f"public-hud-{index}"/"frame-00004.jpg"
            image = frame.read_bytes()
            width,height = Image.open(io.BytesIO(image)).size
            if game == "cavebots":
                assert (width,height) == (1600,900)
            info = {**registry["games"][game], "game_id":game, "width":width,"height":height,
                    "remaining_s":599.8, "fps":20}
            with contextlib.redirect_stdout(capture):
                reply = agent.step(observe(image, info, 4),tools(width,height))
            assert type(agent.solver) is importlib.import_module(dispatch.SOLVERS[game]).Solver
            validate(reply.tool, reply.params,width,height)
            old = agent.solver
            unnamed = {key:value for key,value in info.items() if key!="game_id"}
            assert dispatch.game_of(observe(image, unnamed,4)) == game
            with contextlib.redirect_stdout(capture):
                reply2 = agent.step(observe(image, info,8,{"dropped":[{"code":"relaunch"}]}),
                                  tools(width,height))
            assert type(agent.solver) is type(old) and agent.solver is not old
            validate(reply2.tool,reply2.params,width,height)
            outcomes.append(dict(game=game,asset_sha256=sha(image),first_action=reply.tool,
                                 relaunch_action=reply2.tool,description_fallback=True))
        assert "solver step failed:" not in capture.getvalue(),capture.getvalue()
        assert "failed to load:" not in capture.getvalue(),capture.getvalue()
        info = {"game_id":"unseen-fixture","description":"A new game with no known public brief",
                "controls":"Press Enter to start.", "width":width,"height":height, "remaining_s":400,"fps":20}
        agent = ns["Agent"]()
        agent.step(observe(image,info,4000),tools(width,height))
        assert agent.solver is agent.fallback and agent.fallback.gemma.model_elapsed==200
        old = agent.fallback.gemma.convo
        future = Future()
        future.set_running_or_notify_cancel()
        agent.fallback.gemma.pending_plan=future
        reply=agent.step(observe(image,info,4100,{"dropped":[{"code":"relaunch"}]}),tools(width,height))
        assert agent.solver is agent.fallback and agent.fallback.gemma.convo is not old
        assert agent.fallback.gemma.pending_plan is None
        validate(reply.tool,reply.params,width,height)
        future.set_result("late")
    result = dict(public_routes=outcomes,unseen_fallback="pinned restart-only class, stubbed model call",
                  unseen_relaunch="clears live conversation / pending plan",valid_tool_outputs=True,
                  scope="CPU and captured real Kaggle SDK frames; no model serving, full game run, or Kaggle submission")
    (ROOT/"verify.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("dataset",type=Path)
    cli.add_argument("fixtures",type=Path)
    args=cli.parse_args()
    test(args.dataset,args.fixtures)
