"""Sample ERA5 profiles only for site-hours with matched photographs."""
import sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,xarray as xr
import realfog9 as r,cloudline as c

part=int(sys.argv[1])
d=pd.read_pickle('r9/train.pkl')
d=d[d.t0.dt.month.between(5,10)][['cam','t0']].drop_duplicates()
times=sorted(d.t0.unique())[part::16]
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
lv=np.array([1000,975,950,925,900,875,850,825,800,775,750,700,650,600,550,500])
L=[list(ds.level.values).index(k) for k in lv]
P=np.array([r.centre(k,c.POS) for k in r.NAME])
y=(ds.latitude.values[0]-P[:,0])*4
x=(P[:,1]-ds.longitude.values[0])*4
i,j=np.floor(y).astype(int),np.floor(x).astype(int)
u,v=y-i,x-j
V=['geopotential','temperature','specific_humidity','specific_cloud_liquid_water_content','surface_pressure']
print('PROFILE',len(times),[ds[q].encoding.get('chunks') for q in V],flush=True)
def get(name):
    for attempt in range(5):
        try:
            z=np.asarray(ds[name].sel(time=utc).values)
            if name=='surface_pressure':z=z[None,:,:]
            a=sum(w*z[:,i+di,j+dj] for w,di,dj in [((1-u)*(1-v),0,0),(u*(1-v),1,0),((1-u)*v,0,1),(u*v,1,1)])
            return a[L].T if name!='surface_pressure' else a[0]
        except Exception as e:
            print('retry',utc,name,str(e)[:100],flush=True)
            time.sleep(2**attempt)
    raise RuntimeError((name,utc))
out=Path('prof')
out.mkdir(exist_ok=True)
frames=[]
with ThreadPoolExecutor(5) as pool:
    for step,t in enumerate(times):
        utc=np.datetime64(pd.Timestamp(t)-pd.Timedelta(hours=9))
        z,T,q,w,sp=list(pool.map(get,V))
        for k,n in enumerate(r.NAME):
            if n not in set(d.loc[d.t0==t,'cam']):continue
            frames.append(pd.DataFrame(dict(cam=n,t0=t,z=z[k]/9.80665,T=T[k],q=q[k],lw=w[k],sp=sp[k],p=lv)))
        if step%20==0:print('PROFILE',step,len(times),flush=True)
m=pd.concat(frames,ignore_index=True)
assert np.isfinite(m[['z','T','q','lw','sp']]).all().all()
m.to_pickle(out/f'part{part}.pkl')
print('PROFILE complete',len(m))
