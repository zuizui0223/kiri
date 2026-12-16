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
        ids=a['ids'];z=a['height_gpm'];cf=a['cf'];liq=a['clwc_kgkg']
        t=a['T'];q=a['q'];sp=a['sp'];pv=a['pv'];utc=a['utc']
        assert np.array_equal(a['level'],np.arange(91,138))
    assert len(set(ids))==25 and np.all(np.diff(z,axis=2)<0)
    assert np.all((t>150)&(t<350)) and np.all((q>=0)&(q<.1))
    assert np.all((sp>20000)&(sp<110000)) and np.all(liq>=0)
    ph=pv[0]+sp[...,None]*pv[1]
    assert np.all(np.diff(ph,axis=-1)>0) and np.allclose(ph[...,-1],sp)
    rho=(ph[...,1:]+ph[...,:-1])/(2*287.05*t*(1+.6077*q))
    lw=1e6*liq*rho
    r,c=np.array([list(map(int,v.split('_')[1:])) for v in d.cell]).T
    x=(120+(c+.5)/1200)*4;y=(114-(r+.5)/1200)*4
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
    out=np.zeros((len(utc),len(d),4))
    for k,n in enumerate(ids):
        w=(weights*(corners==n)).sum(1)
        use=w>0
        if not use.any():continue
        assert height[use].max()<z[:,k,0].min()
        out[:,use,2]+=w[use]*(height[use]<z[:,k,-1,None])
        for idx,arr in zip([0,1,3],[cf,lw,vpd]):
            out[:,use,idx]+=w[use]*np.array([np.interp(height[use],z[j,k,::-1],arr[j,k,::-1]) for j in range(len(utc))])
    assert np.isfinite(out).all() and out.min()>=0 and out[:,:,0].max()<=1.000001
    return utc,out
if __name__=='__main__':
 d=pd.read_csv('records.csv').drop_duplicates('cell').reset_index(drop=True)
 batches=[fields(f'../files/06_{k}.npz',d) for k in range(24)]
 utc=np.concatenate([b[0] for b in batches])
 cf,lw,sub,vpd=np.concatenate([b[1] for b in batches]).transpose(2,0,1)
 assert np.array_equal(utc,np.datetime64('2020-06-01T00','h')+np.arange(2208))
 if Path('../series.npz').exists():
  prev=np.load('../series.npz')
  for name,x in [('cf',cf),('lw',lw),('sub',sub)]:
   assert np.array_equal(prev[name],x)
 print(vpd.shape,np.percentile(vpd,[0,10,50,90,100]))
 np.savez_compressed('../vpd.npz',cf=cf,lw=lw,sub=sub,vpd=vpd,utc=utc,cell=d.cell.to_numpy(str))
