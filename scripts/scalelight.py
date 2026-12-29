import pandas as pd,numpy as np,time,requests
from pathlib import Path
d=pd.read_csv('match/sites.csv')
cells=sorted(set(zip(d.la,d.lo)))
V=['direct_radiation']
T=pd.date_range('2024-06-01 00:00','2024-08-31 23:00',freq='h')
print('coarse cells',len(cells))
def fetch(part):
 for k in range(4):
  try:
   r=requests.get('https://archive-api.open-meteo.com/v1/archive',params=dict(latitude=','.join(str(i/4) for i,j in part),longitude=','.join(str(j/4) for i,j in part),start_date='2024-06-01',end_date='2024-08-31',timezone='Asia/Tokyo',hourly=','.join(V),models='era5',wind_speed_unit='ms',cell_selection='nearest',elevation=','.join(['nan']*len(part))),timeout=90)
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
    np.savez_compressed(f'light/{i}_{j}.npz',X=a,z=x['elevation'] if x['elevation'] is not None else np.nan)
   return True
  except Exception as e:print(type(e).__name__);time.sleep(3)
 return False
Path('light').mkdir(exist_ok=True)
for i,j in cells:
 p=Path(f'jja/{i}_{j}.npz')
 if p.exists():np.savez_compressed(f'light/{i}_{j}.npz',X=np.load(p)['X'][1:2])
cells=[(i,j) for i,j in cells if not Path(f'light/{i}_{j}.npz').exists()]
print('additional cells',len(cells))
for k in range(0,len(cells),5):
 if not fetch(cells[k:k+5]):print('missing batch')
 print('complete',k+len(cells[k:k+5]))
 time.sleep(2)

print('ready',len(list(Path('light').glob('*.npz'))))
