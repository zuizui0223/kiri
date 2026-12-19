import numpy as np,pandas as pd, glob,sys,time,xarray as xr
from pathlib import Path
part=int(sys.argv[1])
d=pd.read_csv('in/index.csv',parse_dates=['utc'])
times=sorted(d.utc.unique())[part::15]
print('times',len(times),len(d),flush=True)
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1',chunks=None,storage_options={'token':'anon'})
cols=sorted({(int((y+90)*4)+i,int((x%360)*4)+j) for x,y in zip(d.x,d.y) for i in [-1,0,1,2] for j in [-1,0,1,2]})
iy,ix=np.array(cols).T
iy=np.array([np.argmin(abs(ds.latitude.values-y)) for y in iy/4-90])
ix=np.array([np.argmin(abs(ds.longitude.values-x)) for x in ix/4])
arr=[]
for t in times:
 for retry in range(5):
  try:
   def extract(k):
    a=ds[k].sel(time=t,hybrid=slice(88,137)).transpose('hybrid','latitude','longitude').values
    assert a.shape[0]==50
    return a[:,iy,ix].copy()
   v=np.stack([extract('geopotential')/9.80665,extract('fraction_of_cloud_cover'),extract('temperature')])
   assert np.isfinite(v).all()
   arr.append(v);break
  except Exception as e:
   print(str(e)[:150])
   if retry==4:raise
   time.sleep(2)
 print(t,flush=True)
np.savez_compressed('prof%d.npz'%part,t=np.array(times,dtype="datetime64[h]"),col=cols,val=arr)
