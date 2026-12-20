import pandas as pd,numpy as np,requests,io,os,concurrent.futures as cf
os.makedirs('out',exist_ok=True)
h=pd.read_csv('sites/sites.csv',dtype={'key':str}).rename(columns={'station':'ICAO'})
def read(b):
 for url in ['https://noaa-global-hourly-pds.s3.amazonaws.com/','https://www.ncei.noaa.gov/data/global-hourly/access/']:
  try:
   a=requests.get(url+'2024/'+b.key+'.csv',timeout=40)
   a.raise_for_status()
   d=pd.read_csv(io.BytesIO(a.content),dtype=str,low_memory=False)
   d=d[d.REPORT_TYPE.str.strip().isin(['FM-15','FM-12'])].copy()
   met=d.REPORT_TYPE.str.strip().eq('FM-15')
   mw=d.get('MW1',pd.Series('',index=d.index)).fillna('').str[:2]
   if d.empty:return
   t=pd.to_datetime(d.DATE)
   utc=t.dt.round('h');gap=(t-utc).abs().dt.total_seconds()
   v=d.VIS.str.split(',',expand=True)
   vis=pd.to_numeric(v[0],errors='coerce')
   q=d.get('REM',pd.Series('',index=d.index)).fillna('').str.split(' RMK').str[0]
   fog=q.str.contains(r'\b(?:FZ)?FG\b')
   near=q.str.contains(r'\b[A-Z]*FG[A-Z]*\b')
   fog=np.where(met,fog,mw.isin([str(i) for i in range(42,50)]))
   near=np.where(met,near,mw.isin([str(i) for i in range(40,50)]))
   good=v[1].isin(list('01459'))&vis.between(0,999998)&(gap<=600)&(utc.dt.year==2024)&utc.dt.hour.isin([0,6,12,18])
   y=np.select([fog&(vis<1000),~near&(vis>=1000)],[1.,0.],default=np.nan)
   z=pd.DataFrame(dict(station=b.ICAO,utc=utc,lat=pd.to_numeric(d.LATITUDE),lon=pd.to_numeric(d.LONGITUDE),elevation=d.ELEVATION,fog=y,gap=gap,met=met,vis=vis,raw=(~met|q.str.contains(r'\b[A-Z][A-Z0-9]{3}\s+\d{6}Z\b')),area=b.area,unused=b.unused))
   z=z[good&z.raw&((z.lat-b.lat).abs()<.01)&((z.lon-b.lon).abs()<.01)].copy()
   print('N',b.area,b.ICAO,len(z),z.met.sum())
   return z
  except Exception as e:err=str(e)[:120]
 print('missing',b.ICAO,err)
with cf.ThreadPoolExecutor(9) as p:
 d=pd.concat(p.map(read,h.itertuples()),ignore_index=True)
d=d.sort_values(['gap','met'],ascending=[True,False]).drop_duplicates(['station','utc','met'])
print('REPORTS',d.groupby(['area','unused','met']).station.nunique().to_dict())
print(d.groupby(d.utc.dt.month).fog.agg(['size','count','sum']))
assert len(d)>0
d.to_csv('out/obs.csv.gz',index=False)
