"""Uncached changing-frame tracker diagnostics with nested untraced boundaries."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from benchmark_r21 import generated_raw
from benchmark_full_perception import stats
from profile_r21_hotpath import profile_lines
from r21_performance_gate import sha
from runtime_loader import cleanup, load_notebook, new_agent


def run(notebook, output, samples=30):
    ns = load_notebook(notebook)
    source = ''.join(json.loads(notebook.read_bytes())['cells'][13]['source'])
    wrapper, info = new_agent(ns,start=0)
    tracker = wrapper.gemma.ctl_track
    timings, rows = {}, []
    clock = time.perf_counter_ns
    original_objects, original_match = tracker._objects, tracker._match
    original_shift = ns['ctl_scene_shift']
    def objects(view):
        begin=clock(); result=original_objects(view)
        timings['objects_ns']=clock()-begin
        timings['object_count']=len(result)
        return result
    def match(values,u):
        begin=clock(); result=original_match(values,u)
        timings['match_ns']=clock()-begin
        return result
    def shift(*args,**kwargs):
        begin=clock(); result=original_shift(*args,**kwargs)
        timings['scene_shift_ns']=clock()-begin
        return result
    tracker._objects, tracker._match, ns['ctl_scene_shift'] = objects, match, shift
    base = Image.new('RGB',(1920,1080))
    try:
        for i in range(samples+5):
            raw=generated_raw('worst',2000+i,base)
            frame=ns['_decode_rgb'](raw)
            timings.clear()
            begin=clock(); view=ns['ctl_view'](frame); viewed=clock()
            tracker.update(view,(i+1)/5,None)
            finished=clock()
            if i>=5:
                rows.append(dict(sample_id=i-5,jpeg_sha256=sha(raw),
                                 view_ns=viewed-begin,tracker_update_ns=finished-viewed,
                                 total_ns=finished-begin,track_count=len(tracker.tracks),**timings))
        frames=[ns['_decode_rgb'](generated_raw('worst',5000+i,base)) for i in range(5)]
        position=iter(enumerate(frames))
        def next_update():
            i, frame=next(position)
            tracker.update(ns['ctl_view'](frame),(samples+10+i)/5,None)
        lines=profile_lines(next_update,str(notebook)+':cell13',source,count=5)
        metrics=('view_ns','tracker_update_ns','total_ns','objects_ns','match_ns','scene_shift_ns')
        result=dict(candidate_sha256=sha(notebook.read_bytes()),script_sha256=sha(Path(__file__).read_bytes()),
                    decision='DIAGNOSTIC_ONLY',warmup=5,samples=samples,
                    note='Independent true1080p JPEGs; generation/decode outside this crop/view/tracker boundary; trace-inclusive lines are not acceptance timing',
                    raw_samples=rows,statistics={k:stats([r[k] for r in rows]) for k in metrics},
                    line_profile=lines)
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(statistics=result['statistics'],
                             object_counts=[r['object_count'] for r in rows],
                             track_counts=[r['track_count'] for r in rows]),indent=2))
        return result
    finally:
        cleanup(ns)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--samples',type=int,default=30)
    args=parser.parse_args()
    run(args.notebook.resolve(),args.out,args.samples)
