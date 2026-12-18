import numpy as np,pandas as pd
from pathlib import Path
raw=pd.read_csv('probabilities.csv.gz',dtype={'STATION':str},parse_dates=['slot'])
dem=np.load('flow_dem.npz')
lookup=dict(zip(raw.loc[dem['idx'],['STATION','year']].itertuples(index=False,name=None),dem['z']))
def extract(path):
    f=np.load(path)
    p=raw.loc[f['idx']]
    assert p.slot.nunique()==1 and p.slot.iloc[0].strftime('flow%Y%m%d%H')==path.stem
    g=9.80665
    h,T,q,u,v=f['data'][:,:,::-1]
    h=h/g
    assert (np.diff(h)>0).all() and (h[:,-1]-h[:,0]>600).all()
    def layer(x):
        return np.array([np.interp(np.arange(100,601,100),z-z[0]+10,y) for z,y in zip(h,x)])
    U,V=layer(u).mean(1),layer(v).mean(1)
    speed=np.hypot(U,V)
    angle=np.arctan2(-V,-U)
    ix=np.rint(np.degrees(angle)/5).astype(int)%72
    profiles=np.stack([lookup[k] for k in p[['STATION','year']].itertuples(index=False,name=None)])
    line=profiles[np.arange(len(ix))[:,None],(ix[:,None]+np.arange(-3,4))%72].mean(1)
    foot=line[:,20:].mean(1)
    H=np.maximum(p.dem.to_numpy(),line[:,:20].max(1))-foot
    lift=speed*np.maximum(p.dem.to_numpy()-line[:,7:16].mean(1),0)/3000
    dx,dy,m=f['dx'],f['dy'],f['mask']
    r=np.hypot(dx,dy)
    cos=(dx*np.cos(angle[:,None,None])+dy*np.sin(angle[:,None,None]))/np.maximum(r,1)
    def sector(sign):
        ok=(sign*cos>=np.sqrt(.5))&(r>=3000)&(r<=10000)&np.isfinite(m)
        return np.nanmean(np.where(ok,m,np.nan),axis=(1,2))
    temp,hum=layer(T),layer(q)
    pres=101325*np.exp(-(h[:,0,None]-10+np.arange(100,601,100))/8300)
    e=hum*pres/(.622+.378*hum)
    def es(t):return 611.2*np.exp(17.67*(t-273.15)/(t-29.65))
    loge=np.log(np.maximum(e[:,0],1)/611.2)
    td=273.15+243.5*loge/(17.67-loge)
    lcl=125*np.maximum(temp[:,0]-td,0)
    t=temp.mean(1)
    rs=.622*es(t)/(pres.mean(1)-es(t))
    dry=g/1004
    moist=dry*(1+2.5e6*rs/(287*t))/(1+2.5e6**2*rs/(461.5*1004*t*t))
    lapse=(temp[:,0]-temp[:,-1])/500
    nd=g/t*(dry-lapse)
    ns=g/t*(moist-lapse)*(1+2.5e6*rs/(287*t))
    frac=np.clip(1-lcl/np.maximum(H,1),0,1)
    nm=(1-frac)*nd+frac*ns
    def gate(n2):
        # Fr/(1+Fr), no diagnosed blocking for nonpositive relief or N^2
        return speed/(np.maximum(speed,1e-8)+np.maximum(H,0)*np.sqrt(np.maximum(n2,0)))
    return pd.DataFrame(dict(up=sector(1),down=sector(-1),lift=lift,speed=speed,H=H,lcl=lcl,frac=frac,
        moist=gate(nm),dry=gate(nd),satgate=gate(ns),nm2=nm,nd2=nd,rh=e[:,0]/es(temp[:,0]),
        mask_check=np.nanmean(m,axis=(1,2)),source=str(f['key'])),index=p.index)
a=pd.concat([extract(path) for path in sorted(Path('.').glob('flow2*.npz'))])
assert a.index.is_unique
a.sort_index().to_csv('derived.csv',index_label='idx')

