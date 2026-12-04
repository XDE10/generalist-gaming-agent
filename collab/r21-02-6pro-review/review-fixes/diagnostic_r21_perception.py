"""Retained static-cache and unseen-history diagnostics; never a timing PASS.

The main benchmark uses 270 independent images per mode and box. This file
separately shows the valid identical-byte best case and a reproducible history
endpoint that necessarily takes another exact decoding path in this code.
It makes no machine-independent lower-bound claim.
"""
from __future__ import annotations

import argparse
import io
import json
import platform
import sys
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw

from benchmark_r21 import generated_raw, make_registration, perception
from benchmark_full_perception import sample_obs, stats
from r21_performance_gate import require, sha
from runtime_loader import cleanup, load_notebook, new_agent


def run(notebook, legacy, out, samples=60):
    body, registration, images = make_registration(notebook, legacy)
    report = dict(schema='r21-perception-diagnostic-v1', decision='DIAGNOSTIC_ONLY',
                  candidate_sha256=sha(body), script_sha256=sha(Path(__file__).read_bytes()),
                  main_benchmark_sha256=registration['benchmark_sha256'],
                  samples_per_case=samples, boxes=list(images),
                  variants=['static_exact_bytes', 'independent_current', 'unseen_history_endpoint'],
                  limitations=['not the 270x4 acceptance run',
                               'generation and JPEG encoding excluded, as with delivered observations',
                               'decode-call instrumentation adds a counter and a short list append',
                               'unseen-history timings establish an empirical counterexample on this CPU, not a universal latency lower bound'],
                  environment=dict(python=sys.version, numpy=np.__version__, pillow=PIL.__version__,
                                   platform=platform.platform()), raw_samples=[], statistics={})
    for box, data in images.items():
        for variant in report['variants']:
            ns = load_notebook(notebook)
            try:
                ns['CROP'] = registration['crop_enabled']
                wrapper, info = new_agent(ns, start=0)
                info.update(width=data['image'].width, height=data['image'].height)
                opening = Image.new('RGB', data['image'].size, (4, 10, 18))
                w, h = opening.size
                draw = ImageDraw.Draw(opening)
                draw.rectangle((w//10,h//10,w//3,h//5), fill=(230,35,40))
                draw.rectangle((w//2,h//3,w*3//4,h//2), fill=(20,210,230))
                stream = io.BytesIO(); opening.save(stream,format='JPEG',quality=85)
                for frame in range(0,29,4):
                    raw = stream.getvalue() if frame < 8 else data['raw']
                    perception(ns,wrapper,sample_obs(raw,frame,info),cycles=True)
                actual_decode = ns['_decode_rgb']
                calls = []
                def counted_decode(raw):
                    calls.append(raw is current_raw)
                    return actual_decode(raw)
                ns['_decode_rgb'] = counted_decode
                case_rows = []
                for i in range(samples):
                    current_raw = (data['raw'] if variant == 'static_exact_bytes' else
                                   generated_raw(box,2000+i,data['image']))
                    frame = 32+4*i
                    obs = sample_obs(current_raw,frame,info)
                    history_raw = None
                    if variant == 'unseen_history_endpoint':
                        history_raw = generated_raw(box,10000+i,data['image'])
                        require(history_raw != current_raw, 'unseen endpoint equals current bytes')
                        require(history_raw != getattr(wrapper.gemma,'_prev_obs_bytes',None),
                                'unseen endpoint equals previous decision bytes')
                        obs.frames = ((frame/20-.15,history_raw),
                                      (frame/20-.10,history_raw),
                                      (frame/20-.05,current_raw),(frame/20,current_raw))
                    calls.clear()
                    value = perception(ns,wrapper,obs,cycles=True)
                    require(not value['scene_constructed'],'diagnostic must use real gameplay Scene guard')
                    expected = 2 if variant == 'unseen_history_endpoint' else 1
                    require(len(calls)==expected and calls.count(True)==1,
                            'current/history exact decode ownership mismatch')
                    if variant == 'static_exact_bytes':
                        require(value['motion']==0.,'identical history must have exact zero motion')
                    row = dict(box=box,variant=variant,sample_id=i,frame=frame,
                               jpeg_sha256=sha(current_raw),jpeg_size_bytes=len(current_raw),
                               history_jpeg_sha256=sha(history_raw) if history_raw else None,
                               current_full_decodes=calls.count(True),
                               history_full_decodes=calls.count(False), measurement=value)
                    case_rows.append(row)
                    report['raw_samples'].append(row)
                report['statistics'][box+'/'+variant] = dict(
                    full=stats([r['measurement']['total_ns'] for r in case_rows]),
                    eyes_r4=stats([r['measurement']['eyes_r4_ns'] for r in case_rows]),
                    decode_rgb=stats([r['measurement']['decode_rgb_ns'] for r in case_rows]),
                    stages={stage:stats([r['measurement']['stage_ns'][stage] for r in case_rows])
                            for stage in case_rows[0]['measurement']['stage_ns']},
                    full_RGB_decodes_per_observation=expected)
            finally:
                cleanup(ns)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(decision=report['decision'],statistics=report['statistics']),indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook',type=Path)
    parser.add_argument('--legacy-verifier',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--samples',type=int,default=60)
    args = parser.parse_args()
    run(args.notebook,args.legacy_verifier,args.out,args.samples)
