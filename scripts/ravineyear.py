import numpy as np,pandas as pd,sys,time,requests
from pathlib import Path
q=np.load('lay16/layers.npz')
d=pd.read_csv('precision/points.csv')
d=d[d.g==1]
p=np.unique(np.floor((46-d.lat)*200+1e-9).astype(int)*5000+np.floor((d.lon-122)*200+1e-9).astype(int))
p=np.intersect1d(p,q['i'].astype(int)*5000+q['j'])
lat=46-(p//5000+.5)/200
lon=122+(p%5000+.5)/200
cells=sorted(set(zip(np.rint(lat*4).astype(int),np.rint(lon*4).astype(int))))
V=['temperature_2m','relative_humidity_2m','precipitation','shortwave_radiation','wind_speed_10m','wind_direction_10m']
T=pd.date_range('2023-11-01 00:00','2024-10-31 23:00',freq='h')
print('coarse cells',len(cells))
def fetch(part):
 for k in range(4):
  try:
   r=requests.get('https://archive-api.open-meteo.com/v1/archive',params=dict(latitude=','.join(str(i/4) for i,j in part),longitude=','.join(str(j/4) for i,j in part),start_date='2023-11-01',end_date='2024-10-31',timezone='Asia/Tokyo',hourly=','.join(V),models='era5',wind_speed_unit='ms',cell_selection='nearest',elevation=','.join(['nan']*len(part))),timeout=90)
   if not r.ok:
    print(r.status_code,r.text[:140]);time.sleep(25 if r.status_code==429 else 3)
    if r.status_code in [400,403]:break
    continue
   data=r.json()
   if isinstance(data,dict):data=[data]
   assert len(data)==len(part)
   for (i,j),x in zip(part,data):
    assert abs(x['latitude']-i/4)<.15 and abs(x['longitude']-j/4)<.15
    assert np.array_equal(pd.to_datetime(x['hourly']['time']),T)
    a=np.array([x['hourly'][v] for v in V],dtype='f4')
    assert np.isfinite(a).all()
    np.savez_compressed(f'year/{i}_{j}.npz',X=a,z=x['elevation'] if x['elevation'] is not None else np.nan)
   return True
  except Exception as e:print(type(e).__name__);time.sleep(3)
 return False
Path('year').mkdir(exist_ok=True)
for k in range(0,len(cells),5):
 if not fetch(cells[k:k+5]):raise ValueError('annual retrieval failed')
 print('complete',k+len(cells[k:k+5]))
 time.sleep(2)
