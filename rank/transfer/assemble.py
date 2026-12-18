import numpy as np,pandas as pd
from pathlib import Path
from ground_core import profile_at
sites=pd.read_csv('sites.csv',dtype={'STATION':str})
dem=np.load('flow_dem.npz')
assert np.array_equal(sites.index,dem['idx'])
sites['dem']=dem['dem']
sites['relief']=np.ptp(dem['z'],axis=(1,2))
raw=sites
lookup=dict(zip(raw[['STATION','year']].itertuples(index=False,name=None),dem['z']))
def extract(path):
    f=np.load(path)
    p=raw.loc[f['idx']]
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
        mask3=np.nanmean(m[:,4:7,4:7],axis=(1,2)),mask_check=np.nanmean(m,axis=(1,2)),source=str(f['key'])),index=p.index)
def evaluate(path):
    t=pd.to_datetime(path.stem[4:],format='%Y%m%d%H',utc=True)
    f=np.load(path)
    p=sites.loc[f['idx']].copy()
    assert (p.year==t.year).all()
    p['slot']=t
    h,c,w=f['h'],f['c'],f['w']
    z=p.dem.to_numpy()
    lo=np.floor(z/50)*50
    low,below,_=profile_at(h.reshape(50,-1),c.reshape(50,-1),np.tile(lo,4))
    high=profile_at(h.reshape(50,-1),c.reshape(50,-1),np.tile(lo+50,4))[0]
    v=low.reshape(w.shape)+(high-low).reshape(w.shape)*(z-lo)/50
    p['mci']=(v*w).sum(0)
    p['below']=(below.reshape(w.shape)*w).sum(0)
    return p.join(extract(path))
data=pd.concat([evaluate(path) for path in sorted(Path('.').glob('flow2*.npz'))],ignore_index=True)
obs=pd.read_csv('observations.csv',dtype={'STATION':str},parse_dates=['slot'])
data=data.merge(obs[['STATION','slot','fog','visibility_m']],on=['STATION','slot'],validate='one_to_one')
print(len(data),data.slot.nunique(),data[['mci','up','fog']].isna().sum())
data.to_csv('panel.csv.gz',index=False)

