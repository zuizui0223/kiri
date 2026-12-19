import pandas as pd,numpy as np,requests,io,os,concurrent.futures as cf
os.makedirs('out',exist_ok=True)
a=requests.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=90)
a.raise_for_status()
h=pd.read_csv(io.BytesIO(a.content),dtype=str)
h=h[(h.CTRY=='JA')&(h.BEGIN<'20251231')&(h.END>='20250101')&h.ICAO.str.match('^R[JO][A-Z]{2}$',na=False)].copy()
h['key']=h.USAF+h.WBAN
print(len(h),h.ICAO.tolist())
h[['key','ICAO','LAT','LON']].to_csv('out/list.csv',index=False)
def read(b):
 for url in ['https://noaa-global-hourly-pds.s3.amazonaws.com/','https://www.ncei.noaa.gov/data/global-hourly/access/']:
  try:
   a=requests.get(url+'2025/'+b.key+'.csv',timeout=40)
   a.raise_for_status()
   d=pd.read_csv(io.BytesIO(a.content),dtype=str,low_memory=False)
   d=d[d.REPORT_TYPE.str.strip().eq('FM-15')].copy()
   if d.empty:return
   t=pd.to_datetime(d.DATE)
   utc=t.dt.round('h');gap=(t-utc).abs().dt.total_seconds()
   v=d.VIS.str.split(',',expand=True)
   vis=pd.to_numeric(v[0],errors='coerce')
   q=d.REM.fillna('').str.split(' RMK').str[0]
   fog=q.str.contains(r'\b(?:FZ)?FG\b')
   near=q.str.contains(r'\b[A-Z]*FG[A-Z]*\b')
   good=v[1].isin(list('01459'))&vis.between(0,999998)&(gap<=600)&((utc+pd.Timedelta(hours=9)).dt.year==2025)
   y=np.select([fog&(vis<1000),~near&(vis>=1000)],[1.,0.],default=np.nan)
   z=pd.DataFrame(dict(station=b.ICAO,utc=utc,lat=pd.to_numeric(d.LATITUDE),lon=pd.to_numeric(d.LONGITUDE),elevation=d.ELEVATION,fog=y,gap=gap,raw=q.str.contains(b.ICAO)))
   z=z[good&z.raw&z.lat.between(24,46)&z.lon.between(122,146)].copy()
   print(b.ICAO,len(z),z.fog.sum(),utc.max())
   return z
  except Exception as e:err=str(e)[:120]
 print('missing',b.ICAO,err)
with cf.ThreadPoolExecutor(9) as p:
 d=pd.concat(p.map(read,h.itertuples()),ignore_index=True)
d=d.sort_values('gap').drop_duplicates(['station','utc'])
print(d.groupby(d.utc.dt.month).fog.agg(['size','count','sum']))
assert len(d)>0
d.to_csv('out/obs.csv.gz',index=False)
