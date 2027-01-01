"""Kuju mountain contact screen. No camera outcomes used in this calculation."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from pyproj import Transformer
out=Path('layer45');out.mkdir(exist_ok=True)
with rio.open('units44/Kuju.tif') as ds,rio.open('map42/Kuju.tif') as ref:
    assert ds.transform==ref.transform and ds.descriptions[:2]==('v12','mountain')
    T=ds.transform;profile=ds.profile.copy()
    z=ref.read(5).astype(float)
    ok=z>=600
    r,c=np.where(ok)
    h=z[ok];peak=h.max()
    base,mountain=ds.read([1,2])[:,ok].astype(float)
lon,lat=Transformer.from_crs(32652,4326,always_xy=True).transform(T.c+100*c+50,T.f-100*r-50)
parts=[]
for path in sorted(Path('era').rglob('box_*.npz')):
    with np.load(path) as x:
        la,lo=x['la'],x['lo']
        dt=pd.DatetimeIndex(pd.to_datetime(x['t'].astype(str)))
        take=(dt.year>=2007)&(dt.year<=2014)&(dt.month>=5)&(dt.month<=10)&(dt.hour<=6)
        if not take.any():continue
        parts.append({**{k:x['e_'+k][take] for k in ['z','t','cc','cbh','sp']},'time':dt[take].to_numpy()})
W={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
assert len(np.unique(W['time']))==len(W['time'])==1104
del parts
code=np.rint((la[0]-lat)*4).astype(int)*100+np.rint((lon-lo[0])*4).astype(int)
p=np.array([500,550,600,650,700,750,800,850,875,900,925,950,975,1000])
stats=[];tables=[]
below,above,inv,cloudy=np.zeros((4,len(h)))
for key in np.unique(code):
    i,j=divmod(int(key),100)
    ids=np.where(code==key)[0]
    layers=[]
    for dt,H,T,C,cb,sp in zip(W['time'],W['z'][...,i,j]/9.80665,W['t'][...,i,j],W['cc'][...,i,j],W['cbh'][:,i,j],W['sp'][:,i,j]/100):
        zs=np.interp(sp,p,H)-max(0,sp-1000)*8.3
        valid=(H>=zs)&np.isfinite(T+C)
        H,T,C=[v[valid][::-1] for v in (H,T,C)]
        if len(H)<2 or not np.all(np.diff(H)>0):continue
        cloud=np.flatnonzero(C>=.10)
        if not len(cloud):continue
        start=cloud[0]
        end=start
        while end+1<len(C) and C[end+1]>=.10:end+=1
        top=(H[end]+H[end+1])/2 if end+1<len(H) else H[end]
        proxy=(H[start]+H[start-1])/2 if start else zs
        bottom=zs+cb if np.isfinite(cb) and 0<=cb<=12000 and zs+cb<top else proxy
        # A resolved inversion inside the lowest deck caps the effective contact layer.
        mid=(H[:-1]+H[1:])/2
        inside=mid[(np.diff(T)>=.5)&(mid>bottom)&(mid<top)]
        cap=inside[0] if len(inside) else top
        layers.append([dt,bottom,top,cap,len(inside)>0,bottom>peak,top<peak,cap<peak])
    l=pd.DataFrame(layers,columns='time base top cap inversion base_over_peak top_below_peak cap_below_peak'.split())
    l['grid']=key
    tables.append(l)
    stats.append([key,len(ids),len(l),peak,l.inversion.mean(),l.base_over_peak.mean(),l.top_below_peak.mean(),l.cap_below_peak.mean()])
    assert len(l)>0
    for k in np.array_split(ids,1+len(ids)//1024):
        Z=h[k][None,:]
        # Cloud base above local terrain, cloud deck below the slope,
        # or an inversion cutting the layer below that slope.
        below[k]=(Z<l.base.to_numpy()[:,None]).mean(0)
        above[k]=(Z>l.top.to_numpy()[:,None]).mean(0)
        inv[k]=((Z>l.cap.to_numpy()[:,None])&(Z<=l.top.to_numpy()[:,None])).mean(0)
        cloudy[k]=len(l)/len(W['time'])
miss=below+above+inv
assert np.all((miss>=0)&(miss<=1+1e-10))
q=mountain*(1-.5*miss)
lock=q.copy()
for b in np.unique(h//50):
    k=h//50==b
    lock[k]*=base[k].mean()/max(1e-15,q[k].mean())
    assert abs(lock[k].mean()-base[k].mean())<1e-7
maps=dict(v12=base,mountain=mountain,screen=q,base_only=mountain*(1-.5*below),no_inversion=mountain*(1-.5*(below+above)),locked=lock,v12_screen=base*(1-.5*miss),uniform=mountain*(q.sum()/mountain.sum()))
assert all(np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in maps.values())
M={**maps,'conditional_miss':miss,'below_base':below,'above_top':above,'inversion_only':inv,'all_time_miss':miss*cloudy,'cloudy':cloudy,'height':h}
profile.update(count=len(M))
with rio.open(out/'Kuju.tif','w',**profile) as ds:
    for n,(name,v) in enumerate(M.items(),1):
        a=np.full(z.shape,-9999,'f');a[ok]=v
        ds.write(a,n);ds.set_band_description(n,name)
pd.concat(tables).to_csv(out/'layers.csv',index=False)
pd.DataFrame(stats,columns='grid cells cloudy_times peak inversion base_above_peak top_below_peak cap_below_peak'.split()).to_csv(out/'grid.csv',index=False)
with rio.open(out/'Kuju.tif') as ds:
    m=pd.DataFrame(ds.read()[:,ok].T,columns=ds.descriptions)
m['cell']=r*201+c
m.to_csv(out/'map.csv',index=False)
print('DATA',len(h),peak,m.mean().round(5).to_dict())
