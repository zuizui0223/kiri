"""Paired within-km replication. All frequencies in percentage points."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd

def tile(t):
    from s2_cloud import read_scl
    from pyproj import Transformer
    d=pd.read_csv('inv/scenes.csv')
    d=d[d.tile==t].copy()
    d['dt']=pd.to_datetime(d.datetime,utc=True,format='ISO8601')
    _,p=read_scl(d.scl.iloc[0])
    tr=p['transform']
    assert tr.a==20 and tr.e==-20
    d0=pd.read_csv(f'out/{t}.csv.gz')
    g=d0[(d0['mode']=='monthly')&(d0.scale=='20_within_100')]
    x,y=g.x.to_numpy(),g.y.to_numpy()
    i=((tr.f-y)/20).round().astype(int)[:,None,None]+np.arange(50)[None,:,None]
    j=((x-tr.c)/20).round().astype(int)[:,None,None]+np.arange(50)[None,None,:]
    assert i.min(initial=0)>=0 and j.min(initial=0)>=0 and i.max(initial=0)<p['height'] and j.max(initial=0)<p['width']
    n=np.zeros((2,12,len(x)),int)
    counts=np.zeros((*n.shape,50,50),np.uint16)
    snow=np.zeros_like(counts)
    def read(row):
        try: a,q=read_scl(row.scl)
        except Exception as e:
            print(row.id,str(e)[:150],flush=True)
            return None
        assert q['transform']==tr and q['crs']==p['crs']
        return a[i,j]
    failures=[]
    with ThreadPoolExecutor(8) as pool:
        for z,(row,a) in enumerate(zip(d.itertuples(),pool.map(read,d.itertuples()))):
            if a is None:
                failures.append(row.id)
                continue
            h=int(row.dt.year>=2022)
            m=row.dt.month-1
            good=((a>=2)&(a<=11)).all((1,2))
            n[h,m]+=good
            counts[h,m]+=((a==8)|(a==9))&good[:,None,None]
            snow[h,m]+=(a==11)&good[:,None,None]

            if z%100==0: print(t,z,len(d),flush=True)
    assert not failures, failures
    assert n.min()>=3
    assert np.array_equal(n.sum(1).T,g[['early','late']].values)
    v=n[...,None,None]
    f=(counts/v).mean(1)*100
    def center(z):
        b=z.reshape(2,len(x),10,5,10,5)
        return (b-b.mean((3,5),keepdims=True)).reshape(2,len(x),-1)
    a,b=center(f)
    np.testing.assert_allclose(g[['u','v','c']],np.stack([(a*a).mean(1),(b*b).mean(1),(a*b).mean(1)],1),atol=1e-9)
    Path('pixels').mkdir(exist_ok=True)
    np.savez_compressed(f'pixels/{t}.npz',x=x,y=y,f=f.astype('f'),snow=((snow/v).mean(1)*100).astype('f'),summer=((counts[:,5:9]/v[:,5:9]).mean(1)*100).astype('f'))
    print('Validated',t,len(x),len(d))

tile(sys.argv[1])
