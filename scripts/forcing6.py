import pandas as pd,numpy as np,requests,time
from pathlib import Path
out=Path("out");out.mkdir(exist_ok=True)
import sys
year=int(sys.argv[1])
s=pd.read_csv('wx/sites.csv')
assert len(s)==61

weather=[]
for i in range(0,len(s),5):
 g=s.iloc[i:i+5]
 def coords(k):return ','.join(g[k].astype(str))
 params=dict(latitude=coords('lat'),longitude=coords('lon'),elevation=coords('elev'),models='era5',start_date=f'{year}-04-30',end_date=f'{year}-10-31',timezone='Asia/Tokyo',wind_speed_unit='ms',hourly='temperature_2m,dew_point_2m,wind_speed_10m,wind_direction_10m,shortwave_radiation,surface_pressure')
 for trial in range(5):
  try:
   r=requests.get("https://archive-api.open-meteo.com/v1/archive",params=params,timeout=180)
   if not r.ok:print(r.status_code,r.text[:180],flush=True)
   r.raise_for_status()
   data=r.json()
   if isinstance(data,dict):data=[data]
   assert len(data)==len(g)
   a=pd.concat([pd.DataFrame(x['hourly']).assign(station=k) for k,x in zip(g.station,data)])
   assert a.temperature_2m.notna().mean()>.95
   weather.append(a);print(i,len(a),flush=True);break
  except Exception as e:
   print(str(e)[:100],flush=True);time.sleep(5*(trial+1))
 else:raise RuntimeError(i)
 time.sleep(1)
pd.concat(weather).to_csv(out/f'weather{year}.csv.gz',index=False)
