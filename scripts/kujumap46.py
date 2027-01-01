"""Kuju mountain contact screen. No camera outcomes used in this calculation."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from pyproj import Transformer
out=Path('maps46');out.mkdir(exist_ok=True)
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
        take=(dt.year>=2007)&(dt.year<=2019)&(dt.month>=5)&(dt.month<=10)&(dt.hour<=6)
        if not take.any():continue
        parts.append({**{k:x['e_'+k][take] for k in ['z','t','cc','cbh','sp','u10','v10','q']},'time':dt[take].to_numpy()})
W={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
assert len(np.unique(W['time']))==len(W['time'])>1700
del parts
code=np.rint((la[0]-lat)*4).astype(int)*100+np.rint((lon-lo[0])*4).astype(int)
p=np.array([500,550,600,650,700,750,800,850,875,900,925,950,975,1000])
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.special import expit
terrain=np.load('input37/terrain.npz')['z']
top,left=round((3780000-T.f)/100),round((T.c-440000)/100)
Z=terrain[top-25:top+226,left-25:left+226]
rr,cc=r+25,c+25
assert np.allclose(Z[rr,cc],h)
Z=gaussian_filter(np.nan_to_num(Z),1)/np.maximum(gaussian_filter(np.isfinite(Z).astype(float),1),1e-8)
gy,gx=np.gradient(Z,100)
annual=np.zeros(13)
dates=pd.DatetimeIndex(W['time'])
total=np.bincount(dates.year-2007)
assert len(total)==13 and min(total)>120
wet,openwind=np.zeros((2,len(h)))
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
    # Integrate terrain within each effective cloud layer, including zero contact for clear times.
    hh=np.sort(h[ids])
    cells=np.searchsorted(hh,l.cap,'right')-np.searchsorted(hh,l.base,'left')
    annual+=np.bincount(pd.DatetimeIndex(l.time).year-2007,weights=cells,minlength=13)
    for n in np.flatnonzero(dates.year<=2012):
        H=W['z'][n,:,i,j]/9.80665
        tc=W['t'][n,:,i,j]-273.15
        q=W['q'][n,:,i,j]
        rh=100*(q*p/(.622+.378*q))/(6.112*np.exp(17.67*tc/(tc+243.5)))
        moist=expit((np.interp(h[ids],H[::-1],rh[::-1])-90)/4)
        u,v=W['u10'][n,i,j],W['v10'][n,i,j]
        speed=max(.01,np.hypot(u,v))
        R,C=rr[ids],cc[ids]
        barrier=np.maximum.reduce([np.maximum(0,(map_coordinates(Z,[R+v*j0/speed,C-u*j0/speed],order=1,mode='nearest')-Z[R,C])/(100*j0)) for j0 in [3,6,12,20]])
        lift=np.maximum(0,u*gx[R,C]-v*gy[R,C])
        openwind[ids]+=moist*lift
        wet[ids]+=moist*lift*np.exp(-4*barrier)
assert np.isfinite(wet+openwind).all()
contact=annual/len(h)/total
scale=contact/(annual[:6].sum()/len(h)/total[:6].sum())
old=pd.read_csv('layer45/map.csv').set_index('cell').loc[r*201+c]
ratio=old.screen.mean()/base.mean()
def local(score):
    y=base.copy()
    for b in np.unique(h//50):
        k=np.flatnonzero(h//50==b)
        _,ix,n=np.unique(score[k],return_inverse=True,return_counts=True)
        y[k]=(np.add.reduceat(np.sort(base[k]),np.r_[0,np.cumsum(n)[:-1]])/n)[ix]
        assert abs(y[k].mean()-base[k].mean())<1e-10
    return (y+base)/2
localwet=local(wet)
m=dict(v12=base,mountain=mountain,screen=old.screen.values,uniform=old.uniform.values,
       fixed=localwet*ratio,unshielded=local(openwind)*ratio)
for year in range(2014,2020):
    m['annual'+str(year)]=localwet*ratio*scale[year-2007]
    assert np.isclose(m['annual'+str(year)].mean(),old.screen.mean()*scale[year-2007])
profile.update(count=len(m))
with rio.open(out/'Kuju.tif','w',**profile) as ds:
    for n,(name,v) in enumerate(m.items(),1):
        assert v.min()>=0 and v.max()<=1
        a=np.full(z.shape,-9999,'f');a[ok]=v
        ds.write(a,n);ds.set_band_description(n,name)
pd.DataFrame(m,index=r*201+c).rename_axis('cell').to_csv(out/'pred.csv')
pd.DataFrame(dict(year=np.arange(2007,2020),slots=total,contact=contact,scale=scale,mean=old.screen.mean()*scale)).to_csv(out/'annual.csv',index=False)
print('DATA',len(h),contact.round(4),scale.round(4))
