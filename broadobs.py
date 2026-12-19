import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)
d=pd.read_csv('in/baseline.csv',dtype={'key':str})
d=d[d.cif_day.notna()].sort_values(['area','z'],ascending=[True,False])
d=d[d.groupby('area').key.transform('size')>=3].groupby('area').head(60)
d=d[d.area.isin(sorted(d.area.unique())[int(sys.argv[1])::5])]
if d.empty:
 open('out/empty','w').write('empty')
 sys.exit()
ids=d.key.tolist()
print(d.groupby('area').size())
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
 good=[x for x in pool.map(read,[(i,y) for i in ids for y in (2023,2024)]) if x is not None and len(x)]
 if not good:
  open('out/empty','w').write('no usable hours')
  sys.exit()
 a=pd.concat(good,ignore_index=True)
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
z.to_csv('out/eligible.csv',index=False)
z=z[z.groupby('area').key.transform('size')>=3]
z.to_csv('external.csv',index=False)
