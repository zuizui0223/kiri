import numpy as np,pandas as pd, glob,sys,time,xarray as xr
from pathlib import Path
part=int(sys.argv[1])
rows=[]
for f in sorted(glob.glob('pts/*/*_point.csv')+glob.glob('maps/*/grid.csv')):
 p=Path(f); grid=p.name=='grid.csv'
 key=p.parent.name.split('-')[1] if grid else p.name.split('_')[0]
 t=pd.read_csv(p)
 if grid:t=t.iloc[::8]
 pre=p.parent/('S' if grid else key+'S')
 a=pd.read_csv(str(pre)+'.csv.gz')
 cat=pd.read_csv(str(pre)+'catalog.csv').set_index('date')
 for date in a.columns:
  dateid=cat.loc[date,'id'].split('_')[2]
  utc=pd.to_datetime(dateid,format='%Y%m%dT%H%M%S').round('h')
  rows.append([key,utc,date,t.x.mean(),t.y.mean()])
d=pd.DataFrame(rows,columns=['key','utc','date','x','y'])
d.to_csv('index.csv',index=False)
times=sorted(d.utc.unique())[part::10]
print('times',len(times),len(d),flush=True)
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1',chunks=None,storage_options={'token':'anon'})
cols=sorted({(int((y+90)*4)+i,int((x%360)*4)+j) for x,y in zip(d.x,d.y) for i in [-1,0,1,2] for j in [-1,0,1,2]})
iy,ix=np.array(cols).T
iy=np.array([np.argmin(abs(ds.latitude.values-y)) for y in iy/4-90])
ix=np.array([np.argmin(abs(ds.longitude.values-x)) for x in ix/4])
arr=[]
for t in times:
 for retry in range(3):
  try:
   def extract(k):
    a=ds[k].sel(time=t,hybrid=slice(88,137)).transpose('hybrid','latitude','longitude').values
    assert a.shape[0]==50
    return a[:,iy,ix].copy()
   v=np.stack([extract('geopotential')/9.80665,extract('fraction_of_cloud_cover')])
   assert np.isfinite(v).all()
   arr.append(v);break
  except Exception as e:
   print(str(e)[:150])
   if retry==2:raise
   time.sleep(2)
 print(t,flush=True)
np.savez_compressed('prof%d.npz'%part,t=times,col=cols,val=arr)
