import pandas as pd,numpy as np,requests,time
from pathlib import Path
out=Path("out");out.mkdir(exist_ok=True)
s=pd.read_csv("ext/sites.csv").merge(pd.read_csv("airport/meta.csv")[["station","lat","lon"]],on='station',validate='1:1')
assert len(s)==61
s.to_csv(out/'sites.csv',index=False)
from concurrent.futures import ThreadPoolExecutor
from rasterio.io import MemoryFile
az=np.arange(0,360,15)
p=[]
for r in s.itertuples():
 for dist in [1,3,6,12]:
  for d in az:
   lat=r.lat+dist*np.cos(np.deg2rad(d))/111.2
   lon=r.lon+dist*np.sin(np.deg2rad(d))/(111.2*np.cos(np.deg2rad(r.lat)))
   p.append((r.station,dist,d,lat,lon,int(lat),int(lon)))
q=pd.DataFrame(p,columns=['station','dist','az','lat','lon','i','j'])
def get(x):
 (i,j),a=x
 k=f'Copernicus_DSM_COG_30_N{i:02}_00_E{j:03}_00_DEM'
 for trial in range(3):
  try:
   r=requests.get(f'https://copernicus-dem-90m.s3.amazonaws.com/{k}/{k}.tif',timeout=60)
   if r.status_code==404:
    return a.assign(z=0.,missing=True)
   r.raise_for_status()
   with MemoryFile(r.content) as f,f.open() as ds:
    z=np.array(list(ds.sample(a[['lon','lat']].values)))[:,0]
   return a.assign(z=np.maximum(0,z),missing=False)
  except Exception as e:print(str(e)[:100]);time.sleep(2)
 raise RuntimeError(k)
with ThreadPoolExecutor(6) as pool:q=pd.concat(pool.map(get,q.groupby(['i','j'])))
print(q.missing.mean(),q.z.describe())
assert q.missing.mean()<.15 and q.z.max()>500
q.to_csv(out/'terrain.csv',index=False)
