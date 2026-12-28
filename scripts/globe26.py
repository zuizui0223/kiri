"""Upper bounds on external Japanese GLOBE paired days (even allowing all cloud reports)."""
import requests, pandas as pd, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def year(y):
 url='https://api.globe.gov/search/v1/measurement/protocol/measureddate/'
 params=dict(protocols='sky_conditions',startdate=f'{y}-05-01',enddate=f'{y}-10-31',geojson='TRUE',sample='FALSE')
 for attempt in range(2):
  try:
   r=requests.get(url,params=params,timeout=100)
   r.raise_for_status()
   a=r.json()['features']
   assert len(a)>0
   print(y,len(a),list(a[0]['properties'])[:15],flush=True)
   rows=[]
   for f in a:
    lon,lat=f['geometry']['coordinates'][:2]
    if 122<=lon<=147 and 24<=lat<=46:
     p=f['properties']
     ts=next((v for k,v in p.items() if 'measuredat' in k.lower() or 'measurementdate' in k.lower()),None)
     rows.append([lat,lon,ts])
   return rows
  except Exception as e:print(y,str(e)[:140],flush=True)
 return None
with ThreadPoolExecutor(2) as pool: data=list(pool.map(year,range(2017,2027)))
d=pd.DataFrame([r for a in data if a for r in a],columns=['lat','lon','ts'])
print(len(d),d.ts.notna().sum())
d['t']=pd.to_datetime(d.ts,utc=True,errors='coerce',format='mixed')+pd.Timedelta(hours=9)
assert d.t.notna().any()
d['m']=d.t.dt.month
d['h']=d.t.dt.round('h').dt.hour
d['date']=d.t.dt.date
d=d[d.h.isin([9,15])]
rows=[]
for deg in [2,1,0]:
 p=d.groupby([d.lat.round(deg),d.lon.round(deg),'m','date']).h.nunique()
 n=p[p==2].groupby(level=[0,1,2]).size().unstack(fill_value=0).reindex(columns=range(5,11),fill_value=0)
 rows.append(dict(years=len([a for a in data if a is not None]),digits=deg,records=len(d),pairs=int((p==2).sum()),sites=len(n),eligible=int((n.min(axis=1)>=15).sum())))
print(rows)
Path('obs').mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv('obs/globe.csv',index=False)
