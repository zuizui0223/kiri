"""Join DEM windows before ERA5 access, then extract only each render group's arrays."""
import numpy as np
from kiri import mci
import argparse
from pathlib import Path

def load(path):
    with np.load(path,allow_pickle=False) as d:
        return mci.Columns(d['ids'],d['lo'],d['hi'])

def union(groups):
    bounds={}
    for g in groups:
        for k,l,h in zip(g.ids,g.lo,g.hi):
            a,b=bounds.get(k,(l,h))
            bounds[k]=min(l,a),max(h,b)
    if not bounds: raise ValueError("no input columns")
    return mci.Columns(list(bounds),*[list(x) for x in zip(*bounds.values())])

def extract(acc, target):
    source=acc.cols
    j=np.searchsorted(source.ids,target.ids)
    if (j>=len(source)).any() or not np.array_equal(source.ids[j],target.ids):
        raise ValueError("missing column")
    if (source.lo[j]>target.lo).any() or (source.hi[j]<target.hi).any():
        raise ValueError("requested levels out of bounds")
    shift=source.offset[j]+target.lo-source.lo[j]-target.offset[:-1]
    rows=np.arange(target.offset[-1])+shift[target.row]
    assert np.array_equal(source.z[rows],target.z)
    out=mci.Accumulator(target)
    for k in out.FIELDS:
        ind=j if k in ('n_all','n_dry','n_missing') else rows
        getattr(out,k)[...]=getattr(acc,k)[...,ind]
    out.meta=dict(acc.meta)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['join','extract'])
    parser.add_argument('output',type=Path)
    parser.add_argument('inputs',nargs='+',type=Path)
    a=parser.parse_args()
    if a.mode=='join':
        c=union(map(load,a.inputs))
        np.savez_compressed(a.output,**c.to_dict())
        print(len(c),c.offset[-1])
    else:
        target=load(a.inputs[0])
        if len(a.inputs)<2: parser.error('need target and monthly files')
        a.output.mkdir(exist_ok=True,parents=True)
        for p in a.inputs[1:]:
            result=extract(mci.Accumulator.load(p),target)
            result.save(a.output/p.name)
