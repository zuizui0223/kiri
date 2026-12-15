import numpy as np, pandas as pd, json, time, sys, resource
from kiri import mci
from scripts.mci_sweep import Sweep
from pathlib import Path

def run(real=False):
    if real:
        from scripts.mci_era5 import Source
        src=Source()
    x=np.load('new/columns.npz')
    rng=np.random.default_rng(492)
    records=[]
    for ratio in (1,20,80):
        n=ratio*len(x['ids'])
        ids=x['ids'] if ratio==1 else np.sort(rng.choice(np.arange(120*1440,690*1440),n,replace=False))
        cols=mci.Columns(ids,np.tile(x['lo'],ratio),np.tile(x['hi'],ratio))
        ref=mci.Accumulator(cols)
        fast=Sweep(cols)
        for t in pd.date_range('2015-07-01',periods=6,freq='3h'):
            start=time.perf_counter()
            if real:
                h,c,p=src.fetch(t,cols.ids)
            else:
                h=np.arange(9800,-1,-200,dtype='f4')[:,None]+rng.integers(-500,4500,n).astype('f4')
                c=rng.random(h.shape,dtype='f4')
                p=rng.random(n,dtype='f4')
                h[:,0]=np.nan; c[0,1]=np.nan; p[2]=np.nan; h[0,3]=h[1,3]
                h[:,4]-=12000
                h[:,5]=np.arange(9800,-1,-200)
            read=time.perf_counter()-start
            times=[]
            for a in (ref,fast):
                start=time.perf_counter()
                a.add(t,h,c,p)
                times.append(time.perf_counter()-start)
            for k in ref.FIELDS:
                np.testing.assert_array_equal(getattr(ref,k),getattr(fast,k))
            rec=dict(n=n,entries=len(cols.z),slot=t.isoformat(),read=read,baseline=times[0],sweep=times[1],rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,missing=int(ref.n_missing.sum()))
            print(rec,flush=True)
            records.append(rec)
            Path('result.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':run('--real' in sys.argv)
