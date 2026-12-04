"""[提案] Exact notebook helpers without model-service construction."""
from __future__ import annotations
import ast
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_agent(baseline, sdk, starter, impl, enabled=False, outer=False):
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      GGA_RTC_PREFETCH='0', GGA_DEFEAT_MODAL_HANDOFF='0')
    sys.path[:0] = [str(Path(impl).resolve()), str(Path(starter).resolve()), str(Path(sdk).resolve())]
    spec = importlib.util.spec_from_file_location('snapshot_exact_notebook_loader', Path(impl)/'test_notebook.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nb, ns = module.load(Path(baseline), enabled)
    ns['MANAGER'] = SimpleNamespace(ready=lambda:False)
    # Pinned Cell 10 defines the true conversation and image serializer. Its only
    # constructor is guarded by `if 'MANAGER' not in globals()`; our CPU stub exists.
    source = ''.join(nb['cells'][10]['source'])
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.If) and any(isinstance(n, ast.Name) and n.id=='MANAGER' for n in ast.walk(node.test)):
            node.body = [ast.Pass()]
    exec(compile(ast.fix_missing_locations(tree), '<exact-cell10-no-server>', 'exec'), ns)
    ns['MANAGER'].timing = dict(ns['FlashNextBackend'].timing)
    ns['BACKGROUND_COACH'] = SimpleNamespace(available=lambda:False, invalidate=lambda:None)
    if outer:
        exec(compile(''.join(nb['cells'][19]['source']), '<exact-StartStep-cell19>', 'exec'), ns)
    return nb, ns


def insufficient(accepted=None, visual=None, complete=False, reason='BACKGROUND_NOT_CALIBRATED'):
    return dict(input_accepted=accepted, visual_response=visual,
                attributable_action_effect='INSUFFICIENT_EVIDENCE', score_or_progress_delta=None,
                window_aligned=False, view_aligned=False, unique_input_aligned=False,
                program_completed=complete, background_calibrated=False, insufficient_reasons=[reason])
