import xarray as xr,numpy as np,pandas as pd,requests,time
from pathlib import Path
from rasterio.io import MemoryFile
from concurrent.futures import ThreadPoolExecutor
out=Path('out');out.mkdir(exist_ok=True)
st=pd.read_csv('st/stations.csv',dtype={'sid':str})
import sys
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={'token':'anon'})
vars=['specific_cloud_liquid_water_content','specific_humidity','geopotential','temperature','u_component_of_wind','v_component_of_wind']
print([(v,ds[v].dims,ds[v].encoding.get('chunks')) for v in vars if v in ds])
print([k for k in ds if 'cloud' in k or 'humidity' in k])
print(ds.level.values)
ix=[np.abs(ds.latitude.values-lat).argmin() for lat in st.lat]
jx=[np.abs(ds.longitude.values-lon).argmin() for lon in st.lon]
def slot(t):
 a={}
 for v in vars[:4]:
  t0=time.time()
  for trial in range(4):
   try:
    b=ds[v].sel(time=np.datetime64(t)).transpose('level','latitude','longitude').values
    break
   except Exception:
    if trial==3:raise
    time.sleep(4)
  a[v]=b[:,ix,jx].T.ravel()
  print(t,v,time.time()-t0,flush=True)
 a=pd.DataFrame(a);a['sid']=np.repeat(st.sid.values,len(ds.level));a['level']=np.tile(ds.level.values,len(st));a['t']=t
 return a[a.level>=500]
import sys
idx=int(sys.argv[1])
inp=Path('in');truth=Path('truth');stations='st/stations.csv'
out=Path('results');out.mkdir(exist_ok=True)
st = pd.read_csv(stations, dtype={"sid": str, "code": str})
f = pd.concat([pd.read_csv(x, dtype={"sid": str}) for x in sorted(inp.rglob("features_*.csv.gz"))])
f["t"] = pd.to_datetime(f.t, utc=True)
g = pd.concat([pd.read_csv(x, dtype={"sid": str}) for x in sorted(Path(truth).glob("truth_*.csv.gz"))])
g["t"] = pd.to_datetime(g.t, utc=True, errors="coerce")
g = g.dropna(subset=["t"]).sort_values("t")
m = pd.merge_asof(f.sort_values("t"), g, on="t", by="sid", direction="nearest", tolerance=pd.Timedelta("30min"))
m = m.merge(st[["sid", "name", "country", "elev"]], on="sid")
m = m[(m.l2 == 1) & (m.l1 == 1) & m.CloudMask.notna()].reset_index(drop=True)

assert len(m)==12040 and m.fog.count()==7113 and m.fog.sum()==112

from sat_contact import stages
m['old']=stages(m).S2.astype(int)
a=m[m.fog==1].sort_values(['sid','t'])
pairs=[]
used=set()
for row in a.itertuples():
 b=m[(m.sid==row.sid)&(m.t.dt.hour==row.t.hour)&(m.fog==0)&(~m.t.isin([t for s,t in used if s==row.sid]))].copy()
 if b.empty:continue
 b['dt']=(b.t-row.t).abs().dt.days
 z=b.sort_values(['dt','t']).iloc[0]
 used.add((row.sid,z.t))
 pairs.append((row.sid,row.t,z.t))
pairs=pd.DataFrame(pairs,columns=['sid','event','control'])
print('pairs',len(pairs))

times=sorted(set(a.t)|set(pairs.control))
times=[t.strftime('%Y-%m-%dT%H:%M:%S') for t in times]
if idx==0:
 pairs.to_csv('out/pairs.csv',index=False)
 m[m.t.isin(set(a.t)|set(pairs.control))][['sid','t','fog','elev','old','zsfc_era5','cbh_era5','CldTopHght','CloudMask','country']].to_csv('out/labels.csv',index=False)
out=Path('out')
a=pd.concat([slot(t) for t in times[idx::12]],ignore_index=True)
T=a.temperature-273.15
q=a.specific_humidity
a['rh']=100*a.level*q/(.622+.378*q)/(6.112*np.exp(17.67*T/(T+243.5)))
a['z']=a.geopotential/9.80665
assert a.rh.notna().all() and a.z.notna().all()
a.to_csv(out/f'profile{idx}.csv',index=False)
