import sys,requests,pandas as pd,numpy as np,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scripts import global_visibility as gv
from scripts.ground_core import slots
out=Path('source');out.mkdir(exist_ok=True)
s=pd.read_csv('lag/liquid_features.csv',dtype={'STATION':str})
kind=sys.argv[1]
logs=[]
for year,g in s.groupby('year'):
 gv.YEAR=int(year)
 hours=pd.date_range(str(year),str(year+1),freq='h',inclusive='left',tz='UTC')
 keep=[t for t in slots([int(year)]) if t.hour==12 or (t.hour in [9,18] and t.day<=14)]
 pd.DataFrame({'time':hours,'old':hours.isin(keep)}).to_csv(out/f'calendar{year}.csv',index=False)
 if kind=='obs':
  def fetch(k):
   try:
    a=gv.process((f'{year}/{k}.csv',0))[0].set_index('slot').fog.reindex(hours)
    return a.rename(k)
   except Exception as ex:logs.append([k,str(ex)[:200]])
  with ThreadPoolExecutor(5) as pool:
   df=pd.concat([x for x in pool.map(fetch,g.STATION) if x is not None],axis=1)
  df.to_csv(out/f'obs{year}.csv.gz')
 else:
  data={}
  for start in range(0,len(g),10):
   b=g.iloc[start:start+10]
   params=dict(latitude=','.join(b.lat.round(5).astype(str)),longitude=','.join(b.lon.round(5).astype(str)),elevation=','.join(b.z.round(1).astype(str)),start_date=f'{year}-01-01',end_date=f'{year}-12-31',models='era5',hourly='relative_humidity_2m,cloud_cover_low,wind_speed_10m,temperature_2m,dew_point_2m',wind_speed_unit='ms',cell_selection='nearest')
   for retry in range(2):
    try:
     r=requests.get('https://archive-api.open-meteo.com/v1/archive',params=params,timeout=75)
     if not r.ok:raise ValueError((r.status_code,r.text[:180]))
     js=r.json()
     if isinstance(js,dict):js=[js]
     assert len(js)==len(b)
     for k,row in zip(b.STATION,js):
      h=row['hourly']
      assert (pd.to_datetime(h['time'],utc=True)==hours).all()
      data[k]=np.array([h[x] for x in params['hourly'].split(',')],dtype=np.float32)
     print(year,len(data),flush=True);break
    except Exception as ex:
     logs.append([start,str(ex)[:250]])
     if retry==0:time.sleep(5)
   if not data:break
   time.sleep(3)
  np.savez_compressed(out/f'weather{year}.npz',**data)
 print(year,logs,flush=True)
(out/(kind+'.txt')).write_text(str(logs))
