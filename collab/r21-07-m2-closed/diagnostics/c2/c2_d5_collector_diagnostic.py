"""Scratch-only: finish exact evidence pixels on the last reduction worker.

No production installation. The full reduce/resize/hash/UI/ledger boundary is
timed. Original C1 outputs are compared. All samples are retained. Queue order
and a finally drain ensure no task can survive a completed observe call.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
import hashlib, io, json, sys, time

import numpy as np
from PIL import Image

ROOT = Path('/workspace/scratch/e877fab8152f')
RF = ROOT/'repo/collab/r21-02-6pro-review/review-fixes'
sys.path[:0] = [str(RF), str(RF/'tests'), str(ROOT)]
import benchmark_r21_07 as b
from runtime_loader import load_notebook, cleanup
from c2_d5_schedule_diagnostic import quantiles


def install(ns, reduce_workers=3, ready_before_ui=False):
    original = ns['QwenAgent']._be_observe
    pool = ThreadPoolExecutor(max_workers=reduce_workers+1,
                              thread_name_prefix='scratch-collector')
    traces = []

    def observe(self, obs, frame):
        origin = time.perf_counter_ns()
        trace, futures, started = {}, [], []
        key = tuple(self.fbox) if self.fbox else None
        box = key or (0,0,*frame.size)
        valid = (getattr(frame, '_r21_decoded', False) and frame.mode == 'RGB'
                 and len(box)==4 and all(type(v) is int for v in box)
                 and 0 <= box[0] < box[2] <= frame.width
                 and 0 <= box[1] < box[3] <= frame.height)
        if not valid or key in getattr(frame, '_r21_evidence', {}):
            return original(self, obs, frame)
        x0,y0,x1,y1 = box
        factor = max(1, min(x1-x0,y1-y0)//80)
        if factor <= 1:
            return original(self, obs, frame)
        frame.load()  # The production frame is already decoded; no lazy shared load.
        rows, cols = (y1-y0+factor-1)//factor, (x1-x0+factor-1)//factor
        bounds = [min(y1,y0+(i*rows//reduce_workers)*factor)
                  for i in range(reduce_workers+1)]
        boxes = [(x0,bounds[i],x1,bounds[i+1]) for i in range(reduce_workers)
                 if bounds[i]<bounds[i+1]]
        self._be_obs = obs
        h = self._be_host
        self.ctl_track._be_host = h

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
            hash_future = submit('hash', ns['be_frame_hashes'], obs)
            # Dependencies are submitted before the collector and all have a
            # reserved worker slot. No nested submit occurs in the collector.
            parts = [submit('reduce'+str(i), frame.reduce, factor, box=part_box)
                     for i,part_box in enumerate(boxes[:-1])]

            def collect():
                final_part = frame.reduce(factor, box=boxes[-1])
                trace['collector_reduce_end'] = time.perf_counter_ns()-origin
                reduced = Image.new('RGB', (cols, rows))
                row = 0
                for future in parts:
                    part = future.result()
                    reduced.paste(part, (0,row))
                    row += part.height
                reduced.paste(final_part, (0,row))
                trace['assembled_end'] = time.perf_counter_ns()-origin
                resized = (reduced if reduced.size == (112,80) else
                           reduced.resize((112,80), Image.Resampling.BILINEAR))
                pixels = np.asarray(resized, dtype=np.int16)
                pixels.flags.writeable = False
                return pixels

            pixels_future = submit('collector', collect)
            if ready_before_ui:
                for event in started:
                    event.wait()
            trace['ui_start'] = time.perf_counter_ns()-origin
            buttons = ns['_be_after_view'](self, obs, frame, {})
            trace['ui_end'] = time.perf_counter_ns()-origin
            pixels = pixels_future.result()
            hashes = hash_future.result()
            trace['joined_end'] = time.perf_counter_ns()-origin
            # Only the synchronous owner publishes snapshots and ledger state.
            cache = getattr(frame, '_r21_evidence', {})
            if len(cache) >= 4:
                cache = {}
            cache[key] = pixels
            frame._r21_evidence = cache
            tracker = self.ctl_track
            tracked = tracker.me_track()
            player = ((tracked['blob'].x,tracked['blob'].y,id(tracked))
                      if tracked and tracked['seen']==tracker.t else None)
            prior_seq = h.result['seq'] if h.result else None
            h.observe(obs,pixels,box,player,tracker.shift,buttons,hashes)
            if h.result and h.result['seq'] != prior_seq:
                self.ctl_events.append('evidence '+json.dumps(h.result,separators=(',',':')))
            trace['ledger_end'] = time.perf_counter_ns()-origin
        finally:
            for future in futures:
                future.cancel()
            wait(futures)
            trace['drained_end'] = time.perf_counter_ns()-origin
            traces.append(trace)
    ns['QwenAgent']._be_observe = observe
    return pool,traces


def main():
    start = time.monotonic()
    deadline = start+9.0
    notebook = RF/'eyes-r4-fix/entry.ipynb'
    image = Image.fromarray(np.random.default_rng(7).integers(0,256,(1080,1920,3),dtype=np.uint8))
    buffer = io.BytesIO()
    image.save(buffer,format='JPEG',quality=85)
    raws = [b.generated_raw('worst',i,image) for i in range(24)]
    ns = load_notebook(notebook)
    original = ns['QwenAgent']._be_observe
    result = {'scope':'SCRATCH_DIAGNOSTIC_ONLY_NOT_ACCEPTANCE',
              'notebook_sha256':hashlib.sha256(notebook.read_bytes()).hexdigest(),
              'max_wall_seconds':9,'rows':{},'traces':{},'summary':{}}
    modes = [('serial',None),('collector3',(3,False)),
             ('ready_collector3',(3,True)),('collector2',(2,False))]
    try:
        for name,args in modes:
            if time.monotonic()>deadline-1.1:
                result['deadline_limited_before']=name
                break
            ns['QwenAgent']._be_observe=original
            ns['_be_ui_cache']=None
            ns['_be_frame_hash_cache'].clear()
            pool=None
            traces=[]
            if args:
                pool,traces=install(ns,*args)
            try:
                wrapper,info=b.prepare(ns,notebook,image,buffer.getvalue(),'gameplay_scene_skipped')
                traces.clear()
                rows=[]
                for i,raw in enumerate(raws):
                    if time.monotonic()>deadline-.10:
                        result['deadline_limited_in']=name
                        break
                    r=b.perception(ns,wrapper,b.sample_obs(raw,32+4*i,info),cycles=False)
                    h=wrapper.gemma._be_host
                    r['evidence_sha']=hashlib.sha256(h.previous[1].tobytes()).hexdigest()
                    r['buttons']=h.buttons
                    r['hashes']=dict(h._hashes)
                    rows.append(r)
                result['rows'][name]=rows
                result['traces'][name]=traces
                result['summary'][name]={
                    'evidence_ui':quantiles([r['stage_ns']['evidence_ui'] for r in rows]),
                    'total':quantiles([r['total_ns'] for r in rows]),
                    'cache_hits':sum(r['ui_cache_hit'] for r in rows),
                    'total_computing_threads':1 if args is None else args[0]+2}
                print(name,result['summary'][name],flush=True)
            finally:
                if pool:
                    pool.shutdown(wait=True,cancel_futures=True)
        reference=result['rows']['serial']
        result['equivalence']={
            name:all(a[k]==z[k] for a,z in zip(reference,rows)
                     for k in ('evidence_sha','buttons','hashes'))
            for name,rows in result['rows'].items() if name!='serial'}
    finally:
        ns['QwenAgent']._be_observe=original
        cleanup(ns)
    result['wall_seconds']=time.monotonic()-start
    (ROOT/'c2_d5_collector_diagnostic.json').write_text(json.dumps(result,indent=2))
    print('wall_seconds',result['wall_seconds'],'equivalence',result.get('equivalence'),flush=True)


if __name__ == '__main__':
    main()
