"""CPU-only, selected-AST diagnostics; no game/model run and no score claim."""
import ast
import io
import json
import os
import socket
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
def forbidden_network(*args, **kwargs):
    raise RuntimeError("Offline diagnostic: network prohibited")
socket.create_connection = forbidden_network
socket.socket.connect = forbidden_network
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE_SHA = "bd64619a0206bff35b330f47077058982ddb73c1"
nb = json.loads((ROOT / "pr18_candidate.ipynb").read_text())
def source(i):
    value = nb["cells"][i]["source"]
    return "".join(value) if isinstance(value, list) else value
def selected(i, names, ns):
    nodes = [n for n in ast.parse(source(i)).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), f"{SOURCE_SHA}:cell{i}", "exec"), ns)

ns = dict(np=np, Image=Image, io=io, json=json, deque=deque, ThreadPoolExecutor=ThreadPoolExecutor,
          COACH_STATS={}, CtlTracker=lambda: SimpleNamespace(), CoachConvo=lambda: SimpleNamespace(messages=[]))
selected(14, ["BackgroundCoach", "QwenAgent"], ns)
selected(20, ["ReceiptAwareQwen", "ActionEffectAudit"], ns)
Audit = ns["ActionEffectAudit"]

def picture(level):
    output = io.BytesIO()
    Image.new("RGB", (64, 64), (level, level, level)).save(output, "PNG")
    return output.getvalue()
def obs(frame, level=0, receipt=None):
    return SimpleNamespace(frame=frame, image=picture(level), last_action=receipt, held={}, program=None, program_left_s=0)
def receipt(tool, start, effective):
    return dict(tool=tool, received_frame=start, frame=effective, ok=True)
action = lambda tool: SimpleNamespace(tool=tool)
rows = []

delayed = Audit(str(ROOT / "unused_probe_audit.jsonl"))
delayed.idle.extend([0.0, 0.0])
delayed.record(obs(0), action("press_key"))
delayed.record(obs(4, receipt=receipt("press_key", 0, 4)), action("skip"))
assert delayed.pending is not None
delayed.record(obs(8, receipt=receipt("skip", 4, 8)), action("skip"))
pending_after_four_frames = delayed.pending is not None
delayed.record(obs(12, 80, receipt("skip", 8, 12)), action("skip"))
assert delayed.counts.get("no_clear_visual_change") == 1
assert delayed.counts.get("visual_change_above_baseline", 0) == 0
rows.append(dict(probe="delayed_visible_onset", scope="synthetic_AST_only", effective_frame=4,
                 first_followup_frame=8, visible_onset_frame=12, pending_after_first_followup=pending_after_four_frames,
                 counts=delayed.counts, samples=delayed.samples))

background = Audit(str(ROOT / "unused_probe_audit.jsonl"))
background.idle.extend([0.0, 0.0])
background.record(obs(0), action("press_key"))
background.record(obs(4, receipt=receipt("press_key", 0, 4)), action("skip"))
background.record(obs(8, 80, receipt("skip", 4, 8)), action("skip"))
assert background.counts.get("visual_change_above_baseline") == 1
rows.append(dict(probe="unrelated_background_flash", scope="synthetic_AST_only", counts=background.counts,
                 interpretation="visual label behaves as named; this is not a causal effect detector"))

entered, release = threading.Event(), threading.Event()
old_convo = SimpleNamespace(messages=[])
class BlockingClient:
    def generate(self, convo):
        entered.set()
        if not release.wait(2):
            raise RuntimeError("test release missing")
        convo.messages.append("old session reply")
        return "SCREEN: old session"
coach = ns["BackgroundCoach"](BlockingClient())
future = coach.start((old_convo,))
assert entered.wait(1)
agent = ns["ReceiptAwareQwen"].__new__(ns["ReceiptAwareQwen"])
agent.pending_plan, agent.convo = future, old_convo
agent._new_game()
slot_blocked = not coach.available()
new_convo = agent.convo
assert slot_blocked and agent.pending_plan is None and new_convo is not old_convo
release.set()
future.result(timeout=2)
assert new_convo.messages == [] and old_convo.messages == ["old session reply"]
rows.append(dict(probe="running_coach_reset", scope="synthetic_AST_only", cancelled=future.cancelled(),
                 slot_blocked_after_reset=slot_blocked, slot_free_after_old_completion=coach.available(),
                 old_reply_wrote_new_conversation=False))
coach.pool.shutdown(wait=True)

repeated = Audit(str(ROOT / "unused_probe_audit.jsonl"))
repeated.record(obs(0), action("press_key"))
r = receipt("press_key", 0, 4)
repeated.record(obs(4, receipt=r), action("press_key"))
repeated.record(obs(8, receipt=r), action("skip"))
assert repeated.counts["accepted_non_skip"] == 1
rows.append(dict(probe="duplicate_receipt_monotonic_frames", scope="synthetic_AST_only", counts=repeated.counts,
                 interpretation="simple stale-receipt replay is rejected by existing frame ordering; no duplicate-dispatch bug proven"))

result = dict(source_sha=SOURCE_SHA, offline=True, model_calls=0, gpu_calls=0, real_games=0,
              numpy=np.__version__, pillow=Image.__version__, probes=rows)
(ROOT / "pr18_offline_probe_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=2))
