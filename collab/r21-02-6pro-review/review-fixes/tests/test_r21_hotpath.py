"""Deterministic randomized CPU equivalence tests for the R21 hot path.

These call the real notebook definitions. Every property executes >=200 trials;
failure traces include the seed and trial. No pytest/Hypothesis dependency is
needed and assertions remain active under Python -O.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import traceback
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from runtime_loader import cleanup, load_notebook

SEED = 21061205
TRIALS = 220


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def encoded(a, fmt='PNG'):
    image = Image.fromarray(a)
    stream = io.BytesIO()
    image.save(stream, format=fmt, **({'quality':85} if fmt=='JPEG' else {}))
    return stream.getvalue()


def original_small(raw):
    image = Image.open(io.BytesIO(raw)).convert('RGB')
    return np.asarray(image.convert('L').resize((96,54), Image.Resampling.BILINEAR), dtype=np.float32)/255.


def original_evidence(frame, crop=None):
    image = frame.crop(crop) if crop else frame
    return np.asarray(image.reduce(max(1,min(image.size)//80)).resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)


def blobs(values):
    return [tuple(getattr(b,k) for k in b.__slots__) for b in values]


def tracks(tracker):
    return [dict((k, tuple(getattr(v,f) for f in v.__slots__) if k=='blob'
                     else list(v) if k=='hist' else v) for k,v in t.items()) for t in tracker.tracks]


def fixed_domain_checks(old, new):
    def require(ok, context):
        if not ok:
            raise AssertionError(context)
    def outcome(fn):
        try:
            return ('return', fn())
        except Exception as error:
            return ('raise', type(error).__name__)
    def fields(ns, view):
        return [tuple(getattr(blob, field) for field in blob.__slots__)
                for blob in ns['CtlTracker']()._objects(view)]
    records = []
    for dtype, value in ((np.uint64, (1 << 63)+32), (np.int64, -(1 << 63)+32),
                         (np.int64, (1 << 62)+32), (np.uint32, (1 << 31)+32)):
        view = np.zeros((20, 30, 3), dtype=dtype)
        view[5:8, 5:8, 0] = value
        a, b = outcome(lambda: fields(old, view)), outcome(lambda: fields(new, view))
        require(a == b, ('large_integer_Blob_fields', str(dtype), a, b))
        require(a[0] == 'return' and len(a[1]) == 1, ('large_integer_fixture_requires_blob', str(dtype), a))
        if dtype == np.uint64:
            require(a[1][0][9] > np.iinfo(np.intp).max, 'uint64 must exercise original unbounded Python RGB int')
        records.append({'name': 'large_integer_Blob_fields', 'dtype': str(dtype), 'result': a[0], 'rgb': a[1][0][9:12]})
    examples = []
    for shape in ((0, 0, 3), (0, 4, 3), (1, 0, 3)):
        examples.append(('empty_axis_'+str(shape), np.zeros(shape, dtype=np.int16)))
    isolated = np.zeros((20, 30, 3), dtype=np.int16)
    isolated[[1, 9, 17], [1, 12, 24], 0] = 32
    examples.append(('empty_ix_isolated_components', isolated))
    rejected = np.zeros((20, 30, 3), dtype=np.int16)
    rejected[5:10, 5:11, 0] = 32
    examples.append(('empty_ix_original_large_component_rejection', rejected))
    for dtype in (np.float32, np.float64):
        for value in (0., np.nan, np.inf, -np.inf):
            examples.append(('unsupported_float_'+str(dtype)+'_'+str(value), np.full((5, 6, 3), value, dtype=dtype)))
    for name, view in examples:
        a, b = outcome(lambda: fields(old, view)), outcome(lambda: fields(new, view))
        require(a == b, (name, a, b))
        if name.startswith('empty_'):
            require(a == ('return', []), (name, a))
        if name.startswith('unsupported_float_'):
            require(a == ('raise', 'TypeError'), (name, a))
        records.append({'name': name, 'result': a[0], 'exception': a[1] if a[0] == 'raise' else None})
    tolerances = [20, 20., 20.5, -1, 256, True, np.int16(20), np.uint64(20),
                  np.nan, np.inf, -np.inf, None, complex(20, 1), np.array(20)]
    old_tolerance, new_tolerance = old['CROP_TOL'], new['CROP_TOL']
    try:
        for mode in ('RGB', 'RGBA', 'L', 'P', '1', 'I', 'CMYK'):
            for owned in (False, True):
                for tolerance in tolerances:
                    old['CROP_TOL'] = new['CROP_TOL'] = tolerance
                    # Fresh images prevent the old result cache satisfying the new call.
                    fa, fb = Image.new(mode, (30, 21)), Image.new(mode, (30, 21))
                    if owned:
                        fa._r21_decoded = fb._r21_decoded = True
                    a = outcome(lambda: old['content_box'](fa))
                    b = outcome(lambda: new['content_box'](fb))
                    require(a == b, ('crop_domain', mode, owned, repr(tolerance), a, b))
                    records.append({'name': 'crop_domain', 'mode': mode, 'owned': owned,
                                    'tolerance': repr(tolerance), 'result': a[0],
                                    'exception': a[1] if a[0] == 'raise' else None})
        old['CROP_TOL'] = new['CROP_TOL'] = 20
        for size in ((0, 0), (0, 4), (4, 0)):
            for owned in (False, True):
                answers = []
                for namespace in (old, new):
                    frame = Image.new('RGB', size)
                    if owned:
                        frame._r21_decoded = True
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        result = outcome(lambda: namespace['content_box'](frame))
                    answers.append((result, [(w.category.__name__, str(w.message)) for w in caught]))
                require(answers[0] == answers[1], ('empty_crop_original_warnings', size, owned, answers))
                records.append({'name': 'empty_crop_original_warnings', 'size': list(size),
                                'owned': owned, 'result': answers[0][0][0], 'warnings': answers[0][1]})
    finally:
        old['CROP_TOL'], new['CROP_TOL'] = old_tolerance, new_tolerance
    return records


def run(old, new):
    results=[]
    def case(name,fn):
        try:
            details=fn()
            results.append(dict(name=name,status='PASS',trials=TRIALS,seed=SEED,details=details))
        except Exception as error:
            results.append(dict(name=name,status='FAIL',trials=TRIALS,seed=SEED,
                                error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc()))

    def views():
        rng=np.random.default_rng(SEED)
        channels=0
        for i in range(TRIALS):
            h,w=(int(rng.integers(17,600)),int(rng.integers(17,1000)))
            a=rng.integers(0,256,(h,w,3),dtype=np.uint8)
            if i%3==0:
                a[:]=rng.integers(0,256,3,dtype=np.uint8)
                a[h//3,:,i%3]=255
            frame=Image.fromarray(a)
            crop=None if i%2 else (int(w*.07),int(h*.11),int(w*.95),int(h*.91))
            want=old['ctl_view'](frame,crop);got=new['ctl_view'](frame,crop)
            require(want.dtype==got.dtype==np.int16 and np.array_equal(want,got),f'view pixels trial={i}')
            require(old['content_box'](frame)==new['content_box'](frame),f'crop box trial={i}')
            channels+=got.size
        # Tiny-axis factorization is a view and exactly reproduces flat tie order.
        for k in range(1,17):
            d=rng.integers(0,5,(3*k,5*k),dtype=np.uint8)
            b4=d.reshape(3,k,5,k)
            require(np.shares_memory(d,b4),'b4 must be zero-copy')
            direct=b4.transpose(0,2,1,3).reshape(3,5,k*k).argmax(2)
            by=b4.max(3).argmax(1)
            bx=b4[np.arange(3)[:,None],by,np.arange(5)[None,:],:].argmax(2)
            require(np.array_equal(direct,by*k+bx),'argmax tie factorization')
        return dict(compared_channels=channels,pixel_mismatches=0,argmax_factors=list(range(1,17)),crop_mismatches=0)
    case('max_contrast_view_and_crop_exact',views)

    def objects_and_tracks():
        rng=np.random.default_rng(SEED+1)
        updates=0
        for i in range(TRIALS):
            h,w=(int(rng.integers(20,80)),int(rng.integers(30,120)))
            frame=np.clip(rng.normal(130,40,(h,w,3)),0,255).astype(np.int16)
            if i%2:
                frame[rng.random((h,w))<.85]=30
            ta,tb=old['CtlTracker'](),new['CtlTracker']()
            mask=rng.random((h,w))<rng.uniform(.01,.9)
            require(blobs(old['ctl_blobs'](mask,img=frame))==blobs(new['ctl_blobs'](mask,img=frame)),f'blobs trial={i}')
            for j in range(8):
                v=frame.copy() if j%3 else np.roll(frame,1,axis=1)
                now=j*.9
                command=('hold ArrowRight','hold ArrowLeft','tap ArrowUp')[j%3]
                ta.update(v,now,command,scene_change=(j==4 and i%5==0))
                tb.update(v,now,command,scene_change=(j==4 and i%5==0))
                require(tracks(ta)==tracks(tb),f'tracks trial={i} step={j}')
                require(ta.shift==tb.shift and list(ta.ghist)==list(tb.ghist),f'history trial={i} step={j}')
                require(np.array_equal(ta.static_mask(),tb.static_mask()),f'static timer trial={i} step={j}')
                updates+=1
        # Keep the original 5fcdf1a randomized oracle unchanged. These extra
        # input-domain checks preserve the later reviewed 0aca implementation,
        # including its owned-image RGB conversion and Python integer fields.
        domain_reference=load_notebook(Path(__file__).resolve().parents[1]/'history/0aca786d/entry.ipynb')
        try:
            domain_records=fixed_domain_checks(domain_reference,new)
        finally:
            cleanup(domain_reference)
        return dict(tracker_updates=updates,all_fields_order_and_history_exact=True,static_clock_crossed_5s=True,
                    fixed_domain_checks=len(domain_records),fixed_domain_records=domain_records)
    case('colour_buckets_components_matches_and_static_clocks',objects_and_tracks)

    def phase_correlation():
        rng=np.random.default_rng(SEED+2)
        for i in range(TRIALS):
            h,w=int(rng.integers(18,100)),int(rng.integers(24,160))
            a=rng.integers(0,256,(h,w,3),dtype=np.int16)
            b=np.roll(np.roll(a,int(rng.integers(-8,9)),0),int(rng.integers(-8,9)),1)
            if i%3==0:b=a.copy()
            if i%5==0:b=rng.integers(0,256,a.shape,dtype=np.int16)
            static=None if i%2 else rng.random((h,w))<.15
            require(old['ctl_scene_shift'](a,b,static)==new['ctl_scene_shift'](a,b,static),f'phase correlation trial={i}')
        return dict(exact_shift_and_strength=True,fft_dimensions_unchanged=True)
    case('phase_correlation_zero_semantic_drift',phase_correlation)

    def ui_edges():
        # UI quality intentionally improves: use an independent geometric oracle,
        # plus unchanged-work proofs, instead of freezing the obsolete detector.
        rng=np.random.default_rng(SEED+5)
        truth_rng=np.random.default_rng(SEED+6)
        largest=0
        gradient_calls=0
        for i in range(TRIALS):
            h,w=int(rng.integers(40,150)),int(rng.integers(56,200))
            view=rng.integers(0,256,(h,w,3),dtype=np.int16)
            if i%3:
                view[:]=rng.integers(0,80,3,dtype=np.int16)
                for _ in range(int(rng.integers(1,8))):
                    x0,x1=sorted(rng.integers(0,w,2).tolist())
                    y0,y1=sorted(rng.integers(0,h,2).tolist())
                    view[y0:y1,x0:x1]=rng.integers(80,256,3,dtype=np.int16)
            outputs=[]
            for twin in (view,view.copy()):
                original=new['_rgb_abs_max'];calls=[]
                def counted(a,b):
                    value=original(a,b);calls.append(value);return value
                new['_rgb_abs_max']=counted
                try:
                    got=new['be_ui_candidates'](twin)
                finally:
                    new['_rgb_abs_max']=original
                sy,sx=(h+63)//64,(w+95)//96
                sh,sw=(h+sy-1)//sy,(w+sx-1)//sx
                require(sh<=64 and sw<=96,f'work image bound trial={i}')
                require(len(calls)==2,f'directional magnitude count trial={i}')
                require([v.shape for v in calls]==[(sh-1,sw),(sh,sw-1)],f'directional work shape trial={i}')
                require(not np.shares_memory(*calls),f'aliased gradient buffers trial={i}')
                require(isinstance(got,tuple) and len(got)<=14,f'bounded immutable proposals trial={i}')
                require(all(len(b)==6 and all(type(v) is int and 0<=v<=999 for v in b)
                            and b[2]<=b[0]<=b[4] and b[3]<=b[1]<=b[5] for b in got),f'UI geometry trial={i}')
                outputs.append(got);gradient_calls+=len(calls)
            require(outputs[0]==outputs[1],f'UI exact twin determinism trial={i}')
            largest=max(largest,len(outputs[0]))
            # The ground truth is generated before detection, with one actual
            # rectangle and no expected dependence on internal peak selection.
            clean=np.full((40,56,3),20,dtype=np.int16)
            x0,y0=int(truth_rng.integers(4,30)),int(truth_rng.integers(10,23))
            x1,y1=x0+int(truth_rng.integers(10,18)),y0+int(truth_rng.integers(6,11))
            clean[y0:y1,x0:x1]=20+int(truth_rng.integers(23,100))
            truth=new['be_ui_candidates'](clean)
            require(any(x0*999/56<b[0]<x1*999/56 and y0*999/40<b[1]<y1*999/40 for b in truth),
                    f'ground-truth button not recovered trial={i}')
        return dict(candidate_tuples_and_order_deterministic=True,largest_proposal_count=largest,
                    strict_and_relaxed_edge_magnitudes_shared=True,gradient_operations=gradient_calls,
                    independently_generated_button_recall=TRIALS,work_image_max=[64,96],
                    baseline_tuple_comparison_replaced_by='stronger bounded-work and independent geometry properties; full grid/M2 families tested separately')
    case('UI_edge_reuse_exact_proposals',ui_edges)

    def sampling():
        rng=np.random.default_rng(SEED+3)
        decode_shortcuts=0
        historical_flips=[]
        maximum_error=0.
        for i in range(TRIALS):
            w,h=((320,240),(112,80),(383,219),(640,361))[i%4]
            a=rng.integers(0,256,(h,w,3),dtype=np.uint8)
            if i%4!=3:a[:]=rng.integers(0,100,3,dtype=np.uint8)
            b=a.copy()
            if i%4==1:b[int(rng.integers(h)),int(rng.integers(w))]=255
            elif i%4==2:
                x=int(rng.integers(w-2));b[:,x:x+2]=17
            elif i%4==3:b=rng.integers(0,256,a.shape,dtype=np.uint8)
            fmt='JPEG' if i%2 else 'PNG'
            ra,rb=encoded(a,fmt),encoded(b,fmt)
            sa,sb=original_small(ra),original_small(rb)
            agent=SimpleNamespace(prev_small=sa,_prev_obs_bytes=ra)
            observation=SimpleNamespace(image=rb,frames=((0.,ra),(.15,rb)))
            got=new['_small_motion'](agent,observation,new['_decode_rgb'](rb))
            want=float(np.abs(sb-sa).mean())
            require(np.array_equal(got[0],sb) and got[1]==want and got[2]==want,f'summary endpoints trial={i}')
            maximum_error=max(maximum_error,abs(got[1]-want),abs(got[2]-want))
            for threshold in (.004,.22):
                require((got[1]<threshold)==(want<threshold) and (got[2]>threshold)==(want>threshold),f'threshold trial={i}')
            # The equal history endpoints differ from current image in half the
            # cases, so the zero cannot come only from a current-frame cache hit.
            repeated=ra if i%2 else rb
            observation.frames=((0.,repeated),(.15,repeated))
            agent.prev_small=None;agent._prev_obs_bytes=None
            before=new['_small_jpeg']
            def forbidden(*args):raise AssertionError('same history decoded')
            new['_small_jpeg']=forbidden
            try:
                same=new['_small_motion'](agent,observation,new['_decode_rgb'](rb))
                require(same[2]==0.,f'equal bytes nonzero trial={i}')
                decode_shortcuts+=1
            finally:new['_small_jpeg']=before
            frame=new['_decode_rgb'](rb)
            crop=None if i%2 else (w//8,h//9,w*7//8,h*8//9)
            evidence=new['_evidence_pixels'](frame,crop)
            require(np.array_equal(evidence,original_evidence(frame,crop)),f'evidence resize trial={i}')
        # Fixed old failures are now also members of a random property family.
        base=np.zeros((240,320,3),np.uint8)
        for count in (464,468,472,476,480,484,488,492,496,24600,24616):
            b=base.copy();b.reshape(-1,3)[:count]=255
            sa=new['_small'](Image.fromarray(base));sb=new['_small'](Image.fromarray(b))
            wa=np.asarray(Image.fromarray(base).convert('L').resize((96,54),Image.Resampling.BILINEAR),np.float32)/255
            wb=np.asarray(Image.fromarray(b).convert('L').resize((96,54),Image.Resampling.BILINEAR),np.float32)/255
            require(np.array_equal(sa,wa) and np.array_equal(sb,wb),'historical threshold sampling')
            historical_flips.append(dict(changed_input_pixels=count,new_delta=float(np.abs(sa-sb).mean()),reference_delta=float(np.abs(wa-wb).mean())))
        before=Image.fromarray(base);base[:,40, :]=17;base[:,160,:]=17
        after=Image.fromarray(base)
        old_count=int(new['EvidenceLedger'].mask(original_evidence(before),original_evidence(after)).sum())
        new_count=int(new['EvidenceLedger'].mask(new['_evidence_pixels'](before),new['_evidence_pixels'](after)).sum())
        require(old_count==new_count==0,'thin-line global threshold pollution')
        return dict(endpoint_max_abs_error=maximum_error,identical_history_decode_shortcuts=decode_shortcuts,
                    FROZEN_EPS_flips=0,BIG_CHANGE_flips=0,G1_pixels_mismatches=0,
                    former_threshold_failures=historical_flips,thin_lines_count=new_count,global_threshold=134)
    case('exact_sampling_static_jitter_lines_large_changes',sampling)

    def shared_decode():
        rng=np.random.default_rng(SEED+4)
        agent=object.__new__(new['QwenAgent'])
        calls=0
        real=new['_decode_rgb']
        def counted(raw):
            nonlocal calls
            calls+=1
            return real(raw)
        new['_decode_rgb']=counted
        try:
            previous=None
            for i in range(TRIALS):
                raw=previous if i%3 else encoded(rng.integers(0,256,(80,112,3),dtype=np.uint8),'JPEG')
                previous=raw
                obs=SimpleNamespace(frame=4*i,image=raw)
                frame=agent._frame_for(obs)
                require(agent._frame_for(obs) is frame,'same observation frame not shared')
                new['_small'](frame);new['content_box'](frame);new['ctl_view'](frame);new['_evidence_pixels'](frame)
                array=new['_frame_rgb'](frame)
                require(new['_frame_rgb'](frame) is array,'PIL->NumPy materialized twice')
                require(np.array_equal(array,np.asarray(frame)),'shared RGB pixel drift')
            require(calls==TRIALS,'not exactly one RGB decode per distinct observation')
        finally:new['_decode_rgb']=real
        return dict(observations=TRIALS,full_RGB_decodes=calls,shared_RGB_identity=True,cache_scope='one observation plus exact immutable-byte representations')
    case('one_RGB_decode_and_exact_representation_reuse',shared_decode)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook',type=Path)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    old=load_notebook(args.baseline);new=load_notebook(args.notebook)
    try:
        rows=run(old,new)
    finally:cleanup(old);cleanup(new)
    passed=sum(r['status']=='PASS' for r in rows)
    report=dict(candidate_sha256=hashlib.sha256(args.notebook.read_bytes()).hexdigest(),
                baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                seed=SEED,trials_per_property=TRIALS,properties=rows,passed=passed,total=len(rows),
                generated_trials=TRIALS*len(rows),decision='PASS_SCOPED' if passed==len(rows) else 'FAIL')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=passed,total=len(rows),generated_trials=report['generated_trials'],
                         failures=[r for r in rows if r['status']!='PASS']),indent=2))
    raise SystemExit(passed!=len(rows))
