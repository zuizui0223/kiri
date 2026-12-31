"""Fixed stage 36 model on the Kyushu highlands. No regional retraining."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from rasterio.warp import reproject,Resampling
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter,map_coordinates,label
from scipy.spatial import cKDTree
from pyproj import Transformer
from scipy.special import expit
from itertools import product
out=Path('check38')
out.mkdir(exist_ok=True)
low=pd.read_csv('low38/sites.csv')
rows=[]
for lo,hi in [(0,200),(200,600)]:
    d=low[(low.e<hi)&((lo==0)|(low.e>=lo))]
    for name in ['p','full']:
        rows.append([lo,hi,name,len(d),100*abs(d[name]-d.obs).mean(),d[name].corr(d.obs,method='spearman')])
pd.DataFrame(rows,columns='lo hi model n mae_pp rho'.split()).to_csv(out/'low.csv',index=False)
with rio.open('test37/kyushu37.tif') as ds,rio.open('gr/Kuju.tif') as g:
    T=ds.transform
    top,left=round((T.f-g.transform.f)/100),round((g.transform.c-T.c)/100)
    A=ds.read(window=rio.windows.Window(left,top,201,201)).astype(float)
    lon,lat=Transformer.from_crs(32652,4326,always_xy=True).transform(*(g.transform*(100.5,100.5)))
r,c=np.where(A[4]==4)
base,h=A[1,r,c],A[3,r,c]
rr,cc=r+25,c+25
z=np.load('input37/terrain.npz')['z'][top-25:top+226,left-25:left+226]
assert np.allclose(z[rr,cc],h)
Z=gaussian_filter(np.nan_to_num(z),1)/np.maximum(gaussian_filter(np.isfinite(z).astype('f'),1),1e-6)
gy,gx=np.gradient(Z,100)
groups=[np.where(h//50==v)[0] for v in np.unique(h//50)]
mu=np.empty_like(h)
for k in groups:mu[k]=base[k].mean()
def anchor(x):
    y=mu.copy()
    for k in groups:
        d=x[k]-x[k].mean()
        m=mu[k[0]]
        y[k]+=d*min(1,m/max(-d.min(),1e-12),(1-m)/max(d.max(),1e-12))
        assert abs(y[k].mean()-m)<1e-9
    return y
coef=pd.read_csv('ref36/coefficients.csv')
def params(site,model):
    v=coef[coef['1']==model].set_index('0').drop(columns='1').dropna(axis=1)
    return (v.loc[site] if site in v.index else v.mean()).to_numpy()
paths=np.array(list(product([0.,1.],repeat=3)))
prev=np.column_stack([np.zeros(8),paths[:,:2]])
birth=(1-prev)*paths
stay=prev*paths
loss=prev*(1-paths)
def forecast(E,a,b):
    f=E@a[:8]
    p=E@a[8:]
    # Same unnormalised path weights as prior() plus features() in stage 36.
    rh,gap,lift,dry,shelter,cloud,missing=E[:,:,1:].transpose(2,0,1)
    change=np.diff(cloud,axis=1,prepend=cloud[:,:1])
    reward=(rh*b[0]+lift*b[1]+change*b[4])@birth.T
    reward+=(shelter*b[2]+cloud*b[6]+b[8])@stay.T
    reward+=(-dry*b[3]-change*b[5])@loss.T+(missing*b[7])@paths.T
    reward+=f@birth.T+p@stay.T+(np.logaddexp(0,f)-np.logaddexp(0,p))@prev.T
    P=np.exp(reward-reward.max(1,keepdims=True))
    return (P@paths.mean(1))/P.sum(1)
a,b=params('average','M2_sat'),params('average','M3_maxent')
lv=np.array([500,550,600,650,700,750,800,850,875,900,925,950,975,1000])
weather={}
for fn in sorted(Path('era').rglob('box*.npz')):
    with np.load(fn) as x:
        times=pd.DatetimeIndex(pd.to_datetime(x['t'].astype(str)))
        idx=np.flatnonzero((times.year>=2015)&(times.year<=2018)&(times.month>=5)&(times.month<=10)&(times.hour<=6))
        if not len(idx):continue
        i,j=abs(x['la']-lat).argmin(),abs(x['lo']-lon).argmin()
        W=[x['e_'+k][idx,...,i,j].astype(float) for k in 'z t q sp t2m d2m u10 v10'.split()]
        for t,row in zip(times[idx],zip(*W)):
            assert t not in weather
            weather[t]=row
print('DATA',len(weather),lat,lon,len(h))
def features(t):
    H,temp,q,sp,T,D,Vx,Vy=weather[t]
    H=H/9.80665
    tc=temp-273.15
    RH=100*q*lv/(.622+.378*q)/(6.112*np.exp(17.67*tc/(tc+243.5)))
    rh=np.interp(h,H[::-1],RH[::-1])
    lcl=np.interp(sp/100,lv,H)+125*max(T-D,0)
    gap=(h-lcl)/500
    speed=np.hypot(Vx,Vy)
    e,n=Vx/max(speed,.01),Vy/max(speed,.01)
    barrier=np.maximum.reduce([np.maximum(0,(map_coordinates(Z,[rr+n*j,cc-e*j],order=1,mode='nearest')-Z[rr,cc])/(100*j)) for j in [3,6,12,20]])
    access=np.exp(-4*barrier)
    lift=np.maximum(0,Vx*gx[rr,cc]-Vy*gy[rr,cc])*access
    wet=expit((rh-90)/4)*expit(gap*5)
    dry=expit((80-rh)/5)*expit(-gap*5)
    return np.stack([np.ones_like(h),np.clip((rh-85)/10,-3,2),np.clip(gap,-2,2),wet*lift,-dry*speed*access/5,1-access,np.zeros_like(h),np.ones_like(h)],axis=-1)
years=range(2015,2019)
annual={}
for year in years:
    days=[t for t in sorted(weather) if t.year==year and t.hour==0]
    print('DATA year',year,len(days))
    assert len(days)>=40
    v=np.zeros_like(h)
    for day in days:
        E=np.stack([features(day+pd.Timedelta(hours=k)) for k in (0,3,6)],axis=1)
        v+=forecast(E,a,b)/len(days)
    annual[year]=anchor(v)
avg=np.mean(list(annual.values()),0)
pred=pd.read_csv('test37/predictions.csv')
rows=[];bias=[];stability=[]
for year in years:
    d=pred[(pred.site=='Kuju')&(pred.period.astype(str)==str(year))&(pred.model=='v12')].sort_values('cell')
    k=np.searchsorted(r*201+c,d.cell.values)
    assert len(k)==109 and np.allclose(base[k],d.pred)
    obs=d.obs.values
    ht=d.height.values
    i,j=np.triu_indices(len(k),1)
    same=ht[i]//50==ht[j]//50
    truth=obs[i]-obs[j]
    for name,x in [('v12',base),('area_band',mu),('map37',A[0,r,c]),('era',annual[year]),('era_mean',avg)]:
        v=x[k]
        delta=v[i]-v[j]
        hit=np.where(abs(delta)<1e-8,.5,delta*truth>0)
        keep=same&(abs(truth)>1e-10)
        strict=keep&(abs(ht[i]-ht[j])<=10)
        rows.append([year,name,100*abs(v-obs).mean(),100*(v-obs).mean(),100*hit[keep].mean(),100*hit[strict].mean()])
        bias.append([year,name,100*(base[k]-obs).mean(),100*(mu[k]-base[k]).mean(),100*(v-mu[k]).mean()])
    for other in years:
        if other<=year:continue
        v,w=annual[year][k],annual[other][k]
        stability.append([year,other,100*np.mean(((v[i]-v[j])*(w[i]-w[j])>0)[same])])
s=pd.DataFrame(rows,columns='year model mae_pp bias_pp rank_pct strict_pct'.split())
s.to_csv(out/'scores.csv',index=False)
pd.DataFrame(bias,columns='year model base_bias to_area_mean local'.split()).to_csv(out/'bias.csv',index=False)
pd.DataFrame(stability,columns='year other agreement_pct'.split()).to_csv(out/'stability.csv',index=False)
print(s.groupby('model').mean())
