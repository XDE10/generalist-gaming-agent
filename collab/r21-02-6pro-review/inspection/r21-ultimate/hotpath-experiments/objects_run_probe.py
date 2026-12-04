"""Independent exact connected-component kernel comparison; no repository edits."""
import sys
import io
import json
import time
import importlib.util
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path('/workspace/scratch/3dadeb32525d/gga-r21/collab/r21-02-6pro-review/review-fixes')
sys.path.insert(0, str(ROOT / 'tests'))
from runtime_loader import load_notebook, cleanup


def run_components(cm, dedup=True):
    starts = cm.copy()
    starts[:, :, 1:] &= ~cm[:, :, :-1]
    lab = np.cumsum(starts, dtype=np.int32).reshape(cm.shape)
    size = int(lab.flat[-1])
    lab *= cm
    left, right = [], []
    for a, b in ((lab[:, :-1], lab[:, 1:]),
                 (lab[:, :-1, :-1], lab[:, 1:, 1:]),
                 (lab[:, :-1, 1:], lab[:, 1:, :-1])):
        joined = (a != 0) & (b != 0)
        left.append(a[joined]); right.append(b[joined])
    ea, eb = np.concatenate(left), np.concatenate(right)
    if dedup and len(ea):
        # Each next-row run has a larger ID than the previous-row run.
        pairs = np.unique((ea.astype(np.uint64) << 32) | eb.astype(np.uint64))
        ea, eb = (pairs >> 32).astype(np.int32), (pairs & 0xffffffff).astype(np.int32)
    parent = np.arange(size + 1, dtype=np.int32)
    while len(ea):
        a, b = parent[ea], parent[eb]
        different = a != b
        if not different.any():
            break
        a, b = a[different], b[different]
        np.minimum.at(parent, np.maximum(a,b), np.minimum(a,b))
        while True:
            compressed = parent[parent]
            if np.array_equal(compressed,parent):
                break
            parent = compressed
    return parent[lab], size


def run_components_compress_edges(cm, dedup=True):
    starts = cm.copy()
    starts[:, :, 1:] &= ~cm[:, :, :-1]
    lab = np.cumsum(starts, dtype=np.int32).reshape(cm.shape)
    size = int(lab.flat[-1])
    lab *= cm
    left, right = [], []
    for a, b in ((lab[:, :-1], lab[:, 1:]),
                 (lab[:, :-1, :-1], lab[:, 1:, 1:]),
                 (lab[:, :-1, 1:], lab[:, 1:, :-1])):
        joined = (a != 0) & (b != 0)
        left.append(a[joined]); right.append(b[joined])
    ea, eb = np.concatenate(left), np.concatenate(right)
    if dedup and len(ea):
        pairs = np.unique((ea.astype(np.uint64) << 32) | eb.astype(np.uint64))
        ea, eb = (pairs >> 32).astype(np.int32), (pairs & 0xffffffff).astype(np.int32)
    parent = np.arange(size + 1, dtype=np.int32)
    while len(ea):
        a, b = parent[ea], parent[eb]
        different = a != b
        ea, eb = a[different], b[different]
        if not len(ea):
            break
        np.minimum.at(parent, np.maximum(ea,eb), np.minimum(ea,eb))
        while True:
            compressed = parent[parent]
            if np.array_equal(compressed,parent):
                break
            parent = compressed
    return parent[lab], size


def run_components_adjacent(cm, compressed=True):
    starts = cm.copy()
    starts[:, :, 1:] &= ~cm[:, :, :-1]
    lab = np.cumsum(starts, dtype=np.int32).reshape(cm.shape)
    size = int(lab.flat[-1])
    lab *= cm
    left, right = [], []
    for a, b in ((lab[:, :-1], lab[:, 1:]),
                 (lab[:, :-1, :-1], lab[:, 1:, 1:]),
                 (lab[:, :-1, 1:], lab[:, 1:, :-1])):
        joined = (a != 0) & (b != 0)
        joined[:, :, 1:] &= (a[:, :, 1:] != a[:, :, :-1]) | (b[:, :, 1:] != b[:, :, :-1])
        left.append(a[joined]); right.append(b[joined])
    ea, eb = np.concatenate(left), np.concatenate(right)
    parent = np.arange(size + 1, dtype=np.int32)
    while len(ea):
        a, b = parent[ea], parent[eb]
        different = a != b
        if not different.any():break
        a, b = a[different], b[different]
        if compressed:ea,eb=a,b
        np.minimum.at(parent,np.maximum(a,b),np.minimum(a,b))
        while True:
            compressed_parent=parent[parent]
            if np.array_equal(compressed_parent,parent):break
            parent=compressed_parent
    return parent[lab],size


def canon(lab):
    return np.unique(lab, return_inverse=True)[1]


def timing(fn, cm, repeat=60):
    samples=[]
    for i in range(repeat + 5):
        begin=time.perf_counter_ns(); fn(cm); elapsed=time.perf_counter_ns()-begin
        if i>=5: samples.append(elapsed)
    return dict(p50_ms=float(np.median(samples))/1e6, p95_ms=sorted(samples)[int(.95*len(samples))-1]/1e6,
                raw_ns=samples)


def main():
    ns=load_notebook(Path('/workspace/scratch/3dadeb32525d/contracts-integration-latest/entry.ipynb'),eyes=False)
    module_spec=importlib.util.spec_from_file_location('current_hotpath',ROOT/'patches/r21_hotpath.py')
    patch=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(patch)
    exec(patch.RUNTIME,ns)
    baseline=ns['_ctl_all_colour_components']
    rng=np.random.default_rng(21022026)
    cases={}
    for name,p in [('dense',.65),('highfreq',.5),('sparse',.08),('mostlyfull',.95)]:
        cases[name]=rng.random((24,30,54)) < p
    cases['thin_zeros']=np.ones((24,30,54),bool)
    cases['thin_zeros'][:,:,::3]=False
    cases['thin_zeros'][:,1::4,::3]=True
    cases['empty']=np.zeros((24,30,54),bool)
    pixels=rng.integers(0,256,(1080,1920,3),dtype=np.uint8)
    out=io.BytesIO();Image.fromarray(pixels).save(out,format='JPEG',quality=85)
    view=ns['ctl_view'](ns['_decode_rgb'](out.getvalue()))
    q=view >> 5; code=((q[...,0]<<6)|(q[...,1]<<3)|q[...,2]).ravel()
    counts=np.bincount(code,minlength=512);h,w=view.shape[:2]
    order=[int(c) for c in np.argsort(-counts,kind='stable')[:24] if 3<=counts[c]<=.2*h*w]
    cm=np.zeros((len(order),-(-h//ns['CTL_CELL']),-(-w//ns['CTL_CELL'])),bool)
    for i,c in enumerate(order):
        y,x=np.nonzero(code.reshape(h,w)==c);cm[i,y//ns['CTL_CELL'],x//ns['CTL_CELL']]=True
    cases['jpeg1080']=cm
    checks=0
    for _ in range(400):
        shape=(int(rng.integers(1,9)),int(rng.integers(1,45)),int(rng.integers(1,60)))
        test=rng.random(shape)<rng.random()
        target=canon(baseline(test)[0])
        for fn in (run_components,run_components_compress_edges,run_components_adjacent):
            actual=canon(fn(test)[0])
            if not np.array_equal(target,actual):
                raise RuntimeError(('component drift',shape))
        checks+=1
    result={'fuzz_equivalence':checks,'cases':{}}
    for name,cm in cases.items():
        ref=canon(baseline(cm)[0])
        for fn in (run_components,run_components_compress_edges,run_components_adjacent):
            if not np.array_equal(ref,canon(fn(cm)[0])):raise RuntimeError(('named drift',name))
        result['cases'][name]={'shape':cm.shape,'active_cells':int(cm.sum()),'run_nodes':run_components(cm)[1],
                             'baseline':timing(baseline,cm),
                             'runs_unique':timing(run_components,cm),
                             'runs_no_unique':timing(lambda x:run_components(x,False),cm),
                             'runs_compressed_edges':timing(run_components_compress_edges,cm),
                             'runs_adjacent':timing(run_components_adjacent,cm),
                             'runs_adjacent_fixed_edges':timing(lambda x:run_components_adjacent(x,False),cm)}
    cleanup(ns)
    Path('/workspace/scratch/3dadeb32525d/objects_run_probe.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:({'fuzz_equivalence':v} if k=='fuzz_equivalence' else {n:{m:({q:z[q] for q in ('p50_ms','p95_ms')} if isinstance(z,dict) else z) for m,z in c.items()} for n,c in v.items()}) for k,v in result.items()},indent=2))


if __name__=='__main__':main()
