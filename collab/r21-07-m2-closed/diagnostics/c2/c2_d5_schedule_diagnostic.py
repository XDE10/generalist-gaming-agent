"""Scratch-only C2 scheduling experiment; neither a gate nor production code.

Bounded by a wall deadline. All evidence work remains in _be_observe. The
pixel-key diagnostic intentionally follows root's prototype, and is not an
assertion of the original JPEG-key cache protocol. No tasks survive a call.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
import hashlib, io, json, math, sys, time

import numpy as np
from PIL import Image

ROOT = Path('/workspace/scratch/e877fab8152f')
RF = ROOT / 'repo/collab/r21-02-6pro-review/review-fixes'
sys.path[:0] = [str(RF), str(RF / 'tests')]
import benchmark_r21_07 as b
from runtime_loader import load_notebook, cleanup


def install(ns, reduce_workers, ready_before_ui=False, hash_on_caller=False):
    pool = ThreadPoolExecutor(max_workers=reduce_workers + (not hash_on_caller),
                              thread_name_prefix='scratch-d5')
    traces = []

    def observe(self, obs, frame):
        origin = time.perf_counter_ns()
        trace, futures, started = {}, [], []
        self._be_obs = obs
        h = self._be_host
        self.ctl_track._be_host = h
        key = tuple(self.fbox) if self.fbox else None
        box = key or (0, 0, *frame.size)
        x0, y0, x1, y1 = box
        factor = max(1, min(x1-x0, y1-y0)//80)
        rows = (y1-y0+factor-1)//factor

        def submit(name, fn, *args, **kwargs):
            event = Event()
            started.append(event)
            def call():
                trace[name+'_start'] = time.perf_counter_ns()-origin
                event.set()
                try:
                    return fn(*args, **kwargs)
                finally:
                    trace[name+'_end'] = time.perf_counter_ns()-origin
            future = pool.submit(call)
            futures.append(future)
            return future

        try:
            hf = None if hash_on_caller else submit('hash', ns['be_frame_hashes'], obs)
            bounds = [min(y1, y0+(i*rows//reduce_workers)*factor)
                      for i in range(reduce_workers+1)]
            parts = [submit('reduce'+str(i), frame.reduce, factor,
                            box=(x0, bounds[i], x1, bounds[i+1]))
                     for i in range(reduce_workers) if bounds[i] < bounds[i+1]]
            if ready_before_ui:
                for event in started:
                    event.wait()
            if hash_on_caller:
                trace['hash_start'] = time.perf_counter_ns()-origin
                hashes = ns['be_frame_hashes'](obs)
                trace['hash_end'] = time.perf_counter_ns()-origin
            trace['ui_start'] = time.perf_counter_ns()-origin
            buttons = ns['_be_after_view'](self, obs, frame, {})
            trace['ui_end'] = time.perf_counter_ns()-origin
            reduced = Image.new('RGB', ((x1-x0+factor-1)//factor, rows))
            row = 0
            for future in parts:
                part = future.result()
                reduced.paste(part, (0, row))
                row += part.height
            trace['reduce_join_end'] = time.perf_counter_ns()-origin
            pixels = np.asarray(reduced.resize((112,80), Image.Resampling.BILINEAR),
                                dtype=np.int16)
            pixels.flags.writeable = False
            cache = getattr(frame, '_r21_evidence', {})
            if len(cache) >= 4:
                cache = {}
            cache[key] = pixels
            frame._r21_evidence = cache
            trace['pixels_end'] = time.perf_counter_ns()-origin
            if hf is not None:
                hashes = hf.result()
            trace['hash_join_end'] = time.perf_counter_ns()-origin
            tracker = self.ctl_track
            tracked = tracker.me_track()
            player = ((tracked['blob'].x, tracked['blob'].y, id(tracked))
                      if tracked and tracked['seen'] == tracker.t else None)
            prior_seq = h.result['seq'] if h.result else None
            h.observe(obs, pixels, box, player, tracker.shift, buttons, hashes)
            if h.result and h.result['seq'] != prior_seq:
                self.ctl_events.append('evidence '+json.dumps(h.result, separators=(',',':')))
            trace['ledger_end'] = time.perf_counter_ns()-origin
        finally:
            # Cancel only tasks that have not started; always drain running work.
            for future in futures:
                future.cancel()
            wait(futures)
            trace['drained_end'] = time.perf_counter_ns()-origin
            traces.append(trace)
    ns['QwenAgent']._be_observe = observe
    return pool, traces


def quantiles(values):
    values = sorted(values)
    if not values:
        return None
    return {'n':len(values), 'p50_ms':values[(len(values)-1)//2]/1e6,
            'p95_nearest_rank_ms':values[math.ceil(.95*len(values))-1]/1e6,
            'max_ms':values[-1]/1e6}


def main():
    start = time.monotonic()
    deadline = start+9.0
    notebook = RF/'eyes-r4-fix/entry.ipynb'
    image = Image.fromarray(np.random.default_rng(7).integers(0,256,(1080,1920,3),dtype=np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=85)
    raws = [b.generated_raw('worst', i, image) for i in range(18)]
    ns = load_notebook(notebook)
    original = ns['QwenAgent']._be_observe
    result = {'scope':'SCRATCH_DIAGNOSTIC_ONLY_NOT_ACCEPTANCE',
              'notebook_sha256':hashlib.sha256(notebook.read_bytes()).hexdigest(),
              'max_wall_seconds':9, 'rows':{}, 'traces':{}, 'summary':{}}
    modes = [('serial',None), ('futures_3_reduce_1_hash',(3,False,False)),
             ('ready_3_reduce_1_hash',(3,True,False)),
             ('ready_2_reduce_1_hash',(2,True,False)),
             ('reduce3_caller_hash_then_ui',(3,False,True))]
    try:
        for name, args in modes:
            if time.monotonic() > deadline-1.1:
                result['deadline_limited_before'] = name
                break
            pool = None
            traces = []
            ns['QwenAgent']._be_observe = original
            ns['_be_ui_cache'] = None
            ns['_be_frame_hash_cache'].clear()
            if args:
                pool, traces = install(ns, *args)
            try:
                wrapper, info = b.prepare(ns, notebook, image, buffer.getvalue(),
                                         'gameplay_scene_skipped')
                traces.clear()
                rows = []
                for i, raw in enumerate(raws):
                    if time.monotonic() > deadline-.10:
                        result['deadline_limited_in'] = name
                        break
                    r = b.perception(ns, wrapper, b.sample_obs(raw,32+4*i,info), cycles=False)
                    h = wrapper.gemma._be_host
                    r['evidence_sha'] = hashlib.sha256(h.previous[1].tobytes()).hexdigest()
                    r['buttons'] = h.buttons
                    r['hashes'] = dict(h._hashes)
                    rows.append(r)
                result['rows'][name] = rows
                result['traces'][name] = traces
                result['summary'][name] = {
                    'evidence_ui':quantiles([r['stage_ns']['evidence_ui'] for r in rows]),
                    'total':quantiles([r['total_ns'] for r in rows]),
                    'cache_hits':sum(r['ui_cache_hit'] for r in rows),
                    'total_computing_threads':1 if args is None else 1+args[0]+(not args[2])}
                print(name, result['summary'][name], flush=True)
            finally:
                if pool:
                    pool.shutdown(wait=True, cancel_futures=True)
        reference = result['rows']['serial']
        result['equivalence'] = {
            name:all(a[k]==z[k] for a,z in zip(reference, rows)
                     for k in ('evidence_sha','buttons','hashes'))
            for name, rows in result['rows'].items() if name != 'serial'}
    finally:
        ns['QwenAgent']._be_observe = original
        cleanup(ns)
    result['wall_seconds'] = time.monotonic()-start
    (ROOT/'c2_d5_schedule_diagnostic.json').write_text(json.dumps(result, indent=2))
    print('wall_seconds',result['wall_seconds'],'equivalence',result.get('equivalence'),flush=True)


if __name__ == '__main__':
    main()
