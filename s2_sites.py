import concurrent.futures as cf,requests as r
import requests,pandas as pd,numpy as np,io,os
os.makedirs('out',exist_ok=True)
old=pd.read_csv('results/thermal_sites.csv',dtype={'key':str}).query("period=='all'").copy()
old['source']='ISD'
old['ox']=old.x;old['oy']=old.y
try:
 a=requests.get('https://oscar.wmo.int/surface/rest/api/search/station?territory=ROU',timeout=65)
 w={s['wigosId']:s for s in a.json()['stationSearchResults'] if s.get('wigosId')}
 for i,b in old.iterrows():
  s=w.get('0-20000-0-'+b.key[:5])
  if not s or b.key[5]!='0':continue
  x,y=s.get('longitude'),s.get('latitude')
  if None in (x,y,s.get('elevation')):continue
  if np.hypot((x-b.x)*80,(y-b.y)*111)<5 and abs(s['elevation']-b.z)<80:
   old.loc[i,['x','y','source']]=[x,y,'OSCAR']
 print(old.source.value_counts())
except Exception as e:print(e)
def csv(url):
 a=requests.get(url,timeout=100);a.raise_for_status()
 return pd.read_csv(io.BytesIO(a.content),dtype=str,low_memory=False)
h=csv('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv')
h=h[(h.CTRY=='US')&(h.BEGIN<'20230101')&(h.END>'20241230')&h.ICAO.str.startswith('K',na=False)].copy()
h['key']=h.USAF+h.WBAN
h=h.rename(columns={'LON':'ox','LAT':'oy','ELEV(M)':'z','STATION NAME':'name'})
air=csv('https://davidmegginson.github.io/ourairports-data/airports.csv')
air=air.rename(columns={'longitude_deg':'x','latitude_deg':'y','elevation_ft':'feet'})
h=h.merge(air[['ident','x','y','feet']],left_on='ICAO',right_on='ident')
for k in ['x','y','z','ox','oy','feet']:h[k]=pd.to_numeric(h[k],errors='coerce')
h=h[(abs(h.z-h.feet*.3048)<40)&(np.hypot((h.x-h.ox)*85,(h.y-h.oy)*111)<2)&(h.z>=350)&(h.WBAN!='99999')].drop_duplicates('ICAO')
h['source']='OurAirports'
p=[]
for name,x1,x2,y1,y2 in [('BlueRidge',-84.7,-80,34.3,37.8),('Colorado',-108,-104.7,37,41),('Sierra',-121.8,-117.5,36,40.8),('Cascades',-123,-119.6,42,48.8)]:
 g=h[h.x.between(x1,x2)&h.y.between(y1,y2)].sort_values('z',ascending=False).head(12).copy()
 print(name,len(g),g.ICAO.tolist())
 g['area']=name;p.append(g)
d=pd.concat(p)
ids=d.key.tolist()

def read(pair):
 i,year=pair
 for url in ['https://noaa-global-hourly-pds.s3.amazonaws.com/','https://www.ncei.noaa.gov/data/global-hourly/access/']:
  try:
   a=r.get(f'{url}{year}/{i}.csv',timeout=35)
   a.raise_for_status()
   df=pd.read_csv(io.BytesIO(a.content),dtype=str)
   v=df.VIS.str.split(',',expand=True)
   vis=pd.to_numeric(v[0],errors='coerce')
   d=pd.to_datetime(df.DATE).dt.floor('h')
   mw=df.get('MW1',pd.Series('',index=df.index)).str[:2]
   fg=mw.isin([str(k) for k in range(42,50)])|df.get('REM',pd.Series('',index=df.index)).fillna('').str.contains(r'\b(?:FZ)?FG\b')
   def temp(name):
    p=df[name].str.split(',',expand=True)
    z=pd.to_numeric(p[0],errors='coerce')/10
    return z.where(z.between(-90,60)&p[1].isin(list('01459')))
   dep=temp('TMP')-temp('DEW')
   rem=df.get('REM',pd.Series('',index=df.index)).fillna('')
   rain=rem.str.contains(r'\b[-+]?(?:SH|TS|FZ)?(?:RA|DZ|SN|PL|GR|GS|SG)\b')|pd.to_numeric(mw,errors='coerce').between(50,99)
   for key in ['AA1','AA2','AA3','AA4']:
    if key in df:
     parts=df[key].str.split(',',expand=True)
     if 1 in parts:rain |= (parts[0]=='01')&pd.to_numeric(parts[1],errors='coerce').between(1,9998)
   b=pd.DataFrame(dict(t=d,vis=vis,fg=fg,dep=dep,rain=rain))[v[1].isin(list('01459')) & vis.between(0,999998)].groupby('t').agg({'vis':'median','fg':'max','dep':'median','rain':'max'}).reset_index()
   for key in ['LATITUDE','LONGITUDE','ELEVATION']:b[key]=float(df[key].iloc[0])
   b['id']=i
   return b
  except Exception as e:err=str(e)[:60]
 print(i,year,err)
with cf.ThreadPoolExecutor(7) as pool:
 a=pd.concat(list(pool.map(read,[(i,y) for i in ids for y in (2023,2024)])),ignore_index=True)
a.to_csv('out/hourly.csv.gz',index=False)
a=a[a.dep.notna() & ~a.rain].copy()
a['low']=a.vis<1000
a['fog']=a.low&a.fg
a['humid']=a.low&a.dep.between(-0.5,1)
a['hour']=(a.t.dt.hour+(a.LONGITUDE/15).round())%24
a['month']=a.t.dt.to_period('M')
b=a[a.hour.between(9,11)]
c=b.groupby('id').agg(n=('low','size'),months=('month','nunique'),zobs=('ELEVATION','median'),xobs=('LONGITUDE','median'),yobs=('LATITUDE','median'),low=('low','mean'),fog=('fog','mean'),humid=('humid','mean'))
z=d.merge(c,left_on='key',right_index=True)
z=z[(z.n>=200)&(z.months>=20)&(abs(z.z-z.zobs)<50)&(np.hypot((z.x-z.xobs)*90,(z.y-z.yobs)*111)<2)]
print(z.groupby('area').key.size())
print(z[['area','key','name','n','z']].to_string(index=False))
k=['key','area','x','y','z','ox','oy','name','source','fog','humid','n']
pd.concat([old[k],z[k]]).to_csv('out/sites.csv',index=False)
