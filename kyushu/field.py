import numpy as np,pandas as pd
from pathlib import Path
def longest(state):
    # longest consecutive True run, including censored ends
    current=np.zeros(state.shape[1],int)
    peak=current.copy()
    for v in state:
        current=(1+current)*v
        peak=np.maximum(current,peak)
    return peak
def fields(path,d):
    with np.load(path) as a:
        a_solar=a['solar'];ids=a['ids'];z=a['height_gpm'];cf=a['cf'];liq=a['clwc_kgkg']
        t=a['T'];q=a['q'];sp=a['sp'];pv=a['pv'];utc=a['utc']
        assert np.array_equal(a['level'],np.arange(91,138))
    assert a_solar.min()>-0.001
    a_solar=np.maximum(a_solar,0)
    assert len(set(ids))==221 and np.all(np.diff(z,axis=2)<0)
    assert np.all((t>150)&(t<350)) and np.all((q>=0)&(q<.1))
    assert np.all((sp>20000)&(sp<110000)) and np.all(liq>=0)
    ph=pv[0]+sp[...,None]*pv[1]
    assert np.all(np.diff(ph,axis=-1)>0) and np.allclose(ph[...,-1],sp)
    rho=(ph[...,1:]+ph[...,:-1])/(2*287.05*t*(1+.6077*q))
    lw=1e6*liq*rho
    x=d.x.to_numpy()*4;y=(d.y.to_numpy()+90)*4
    u=x%1;v=y%1
    corners=(y.astype(int)*1440+x.astype(int))[:,None]+[0,1,1440,1441]
    weights=np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],axis=1)
    assert np.isin(corners,ids).all()
    height=d.z.to_numpy()
    p=(ph[...,1:]+ph[...,:-1])/2
    temp=t.astype(float)-273.15
    es=.6108*np.exp(17.27*temp/(temp+237.3))
    ea=q*p/(.622+.378*q)/1000
    vpd=np.maximum(es-ea,0.)
    out=np.zeros((len(utc),len(d),5))
    for k,n in enumerate(ids):
        w=(weights*(corners==n)).sum(1)
        use=w>0
        if not use.any():continue
        assert height[use].max()<z[:,k,0].min()
        out[:,use,4]+=w[use]*a_solar[:,k,None]
        out[:,use,2]+=w[use]*(height[use]<z[:,k,-1,None])
        for idx,arr in zip([0,1,3],[cf,lw,vpd]):
            out[:,use,idx]+=w[use]*np.array([np.interp(height[use],z[j,k,::-1],arr[j,k,::-1]) for j in range(len(utc))])
    assert np.isfinite(out).all() and out.min()>=0 and out[:,:,0].max()<=1.000001
    return utc,out
d=pd.read_csv('points.csv.gz')
d=d[(d.region!='other')&(d.quality!='coarse')].drop_duplicates(['x','y']).reset_index(drop=True)
d[['x','y']].to_csv('sites.csv',index=False)
b=[fields(f'07_{k}.npz',d) for k in range(8)]
assert np.array_equal(np.concatenate([u for u,a in b]),np.datetime64('2020-07-01T00','h')+np.arange(744))
cf,lw,sub,vpd,solar=np.concatenate([a for u,a in b]).transpose(2,0,1)
assert solar.max()<1500
np.savez_compressed('july.npz',cf=cf,sub=sub,vpd=vpd,solar=solar)
