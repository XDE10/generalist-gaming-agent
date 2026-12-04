"""CPU-only R21 hotspot diagnostics, with untraced samples and line attribution.

All inputs are generated here; no game assets, GPU or network are consulted.
Line timings include trace overhead and are diagnostic, never acceptance timing.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tests"))
from runtime_loader import cleanup, load_notebook


def samples(fn, n=50):
    for _ in range(5):
        fn()
    raw = []
    for _ in range(n):
        start = time.perf_counter_ns()
        fn()
        raw.append(time.perf_counter_ns() - start)
    order = sorted(raw)
    return dict(raw_ns=raw, p50_ms=float(np.median(raw)) / 1e6,
                p95_ms=order[max(0, int(.95 * len(order)) - 1)] / 1e6)


def profile_lines(fn, filename, source, count=5):
    totals, hits, last = defaultdict(int), defaultdict(int), {}
    lines = source.splitlines()

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != filename:
            return None
        now = time.perf_counter_ns()
        key = id(frame)
        prior = last.get(key)
        if prior is not None and event in ("line", "return", "exception"):
            line, began, name = prior
            totals[(name, line)] += now - began
            hits[(name, line)] += 1
        if event == "line":
            last[key] = (frame.f_lineno, now, frame.f_code.co_name)
        elif event == "return":
            last.pop(key, None)
        return tracer

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        for _ in range(count):
            fn()
    finally:
        sys.settrace(old)
    return [dict(function=name, line=line, calls=hits[(name,line)],
                 inclusive_ms_per_invocation=duration / count / 1e6,
                 source=lines[line-1])
            for (name,line), duration in sorted(totals.items(), key=lambda x:-x[1])]


def generated_images():
    rng = np.random.default_rng(7)
    small = Image.new("RGB", (320,240), (30,30,30))
    ImageDraw.Draw(small).rectangle((80,70,240,170), fill=(210,215,230),
                                   outline=(250,250,250), width=3)
    return dict(small=small,
                legacy720=Image.fromarray(rng.integers(0,256,(720,1280,3),dtype=np.uint8)),
                worst1080=Image.fromarray(rng.integers(0,256,(1080,1920,3),dtype=np.uint8)))


def run(notebook, output, n=50):
    source = "".join(json.loads(notebook.read_bytes())["cells"][13]["source"])
    ns = load_notebook(notebook)
    report = dict(candidate_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  environment=dict(python=sys.version, numpy=np.__version__, pillow=PIL.__version__,
                                   platform=platform.platform()),
                  source_only=True, synthetic_only=True, gpu_used=False,
                  line_timing_warning="Inclusive trace overhead; use untraced raw_ns for latency",
                  functions={}, line_profile={})
    try:
        for name, image in generated_images().items():
            encoded = io.BytesIO(); image.save(encoded, format="JPEG", quality=85)
            raw = encoded.getvalue(); frame = ns["_decode_rgb"](raw)
            view = ns["ctl_view"](frame)
            tracker = ns["CtlTracker"](); tracker.update(view, 0, None)
            objects = tracker._objects(view)
            moved = np.roll(view,3,axis=1)
            def without_cache(fn, frame_attribute=None, tracker_geometry=False):
                def run():
                    attributes = (frame_attribute,) if isinstance(frame_attribute,str) else (frame_attribute or ())
                    for attribute in attributes:
                        if hasattr(frame,attribute):
                            delattr(frame,attribute)
                    if tracker_geometry:
                        tracker._r21_object_geometry = None
                    return fn()
                return run
            funcs = dict(
                decode_rgb=lambda:ns["_decode_rgb"](raw),
                PIL_to_NumPy_uint8=lambda:np.asarray(frame),
                PIL_to_NumPy_int16=lambda:np.asarray(frame,dtype=np.int16),
                small=lambda:ns["_small"](frame),
                small_original=lambda:np.asarray(frame.convert("L").resize((96,54),Image.Resampling.BILINEAR),dtype=np.float32)/255,
                content_box=lambda:ns["content_box"](frame),
                ctl_view=lambda:ns["ctl_view"](frame),
                objects=lambda:tracker._objects(view),
                match=lambda:tracker._match(objects,(0.,0.)),
                scene_shift_static=lambda:ns["ctl_scene_shift"](view,view),
                scene_shift_moving=lambda:ns["ctl_scene_shift"](view,moved))
            funcs.update(uncached_small=without_cache(funcs['small'],'_r21_small'),
                         uncached_content_box=without_cache(funcs['content_box'],'_r21_content_box'),
                         uncached_ctl_view=without_cache(funcs['ctl_view'],'_r21_ctl_views'),
                         uncached_ctl_view_and_RGB=without_cache(funcs['ctl_view'],('_r21_ctl_views','_r21_rgb')),
                         uncached_objects=without_cache(funcs['objects'],tracker_geometry=True))
            report["functions"][name] = {key:samples(fn,n) for key,fn in funcs.items()}
            report["line_profile"][name] = {}
            for key in ("uncached_small","uncached_content_box","uncached_ctl_view_and_RGB","uncached_objects","match","scene_shift_moving"):
                report["line_profile"][name][key] = profile_lines(funcs[key], str(notebook)+":cell13", source)
            print(json.dumps(dict(image=name, timings={k:{j:v for j,v in val.items() if j!="raw_ns"}
                                                      for k,val in report["functions"][name].items()})),flush=True)
    finally:
        cleanup(ns)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--samples",type=int,default=50)
    args=parser.parse_args()
    run(args.notebook.resolve(),args.out,args.samples)
