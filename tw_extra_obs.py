import requests,time
s=requests.Session()
base='https://codis.cwa.gov.tw'
s.headers.update({'Referer':base+'/StationData','Origin':base})

def get(code,start,end):
 payload=dict(type=kind,date=start+'T00:00:00+08:00',start=start+'T00:00:00',end=end+'T23:59:59',stn_ID=code,stn_type='cwb',more='',item='')
 time.sleep(1)
 return s.post(base+'/api/station',data=payload,timeout=45)

import re
kind='report_date'
import pandas as pd,calendar
from pathlib import Path
Path('tw').mkdir(exist_ok=True)
rows=[]
def collect(st,y,m,k):
 end=m+k-1
 for i in range(3):
  try:
   r=get(st,f'{y}-{m:02d}-01',f'{y}-{end:02d}-{calendar.monthrange(y,end)[1]}')
   r.raise_for_status()
   a=r.json()['data'][0]
   assert a['StationID']==st
   q=a['dts']
   if k>1 and len(q)<24*(k-1)*28:raise ValueError('short')
   for b in q:
    t=pd.Timestamp(b['DataTime'])
    if t.hour in [2,8,14,20] and t.year==y and m<=t.month<=end:
     rows.append([st,t,b['Visibility']['Instantaneous'],b['Visibility']['Instantaneousf'],b['RelativeHumidity']['Instantaneous'],b['Precipitation']['Accumulation'],b['Precipitation']['Accumulationf']])
   return
  except Exception as e:
   print(st,y,m,k,str(e)[:120])
   if k>1:
    for mm in range(m,m+k):collect(st,y,mm,1)
    return
   time.sleep(2+i)
for st in ['467530','467550','467650','466910','466930','467620']:
 for y in [2024]:
  for m in range(1,13):collect(st,y,m,1)
  d=pd.DataFrame(rows,columns='station local vis flag rh rain rf'.split()).drop_duplicates(['station','local'])
  d.to_csv('tw/obs.csv.gz',index=False)
  print(st,y,len(d))
print(d.groupby('station').agg({'vis':['count','min','median','max'],'rh':'count','rain':'count'}))
print(d.flag.value_counts(dropna=False),d.rf.value_counts(dropna=False))

d['station']='C'+d.station
d['utc']=pd.to_datetime(d.local).dt.tz_localize(None)-pd.Timedelta(hours=8)
d=d[d.utc.dt.year==2024]
d.vis=pd.to_numeric(d.vis,errors='coerce')
d.rh=pd.to_numeric(d.rh,errors='coerce')
d=d[d.vis.between(0,100)&d.rh.between(0,100)].copy()
d['fog']=((d.vis<1)&(d.rh>=95)).astype(float)
d.vis*=1000
d['gap']=0
d['met']=False
d=d.merge(pd.read_csv('sites/sites.csv')[['station','lat','lon']])
print('CWA',d.groupby('station').fog.agg(['size','sum']).to_dict())
assert len(d)
d.to_csv('out/obs.csv.gz',index=False)
