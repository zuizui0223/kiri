import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)
region=sys.argv[1]
ids=dict(Taiwan='466860 466960 467400 467403 467430 467700 589680 591580 593580 595590 595620 595670',Tenerife='600100 600150 600180 600200 600250',Japan='475570 475970 476100 476170 476180 476200 476220 476370 476390 476400 476435 476900 477090 476240 476380 476290 476480 476510 476550 476570')[region].split()
def read(pair):
 i,year=pair
 for url in ['https://noaa-global-hourly-pds.s3.amazonaws.com/','https://www.ncei.noaa.gov/data/global-hourly/access/']:
  try:
   a=r.get(f'{url}{year}/{i}99999.csv',timeout=35)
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
with cf.ThreadPoolExecutor(5) as pool:
 a=pd.concat(list(pool.map(read,[(i,y) for i in ids for y in (2023,2024)])),ignore_index=True)
a.to_csv('out/hourly.csv.gz',index=False)
a=a[a.dep.notna() & ~a.rain].copy()
a['low']=a.vis<1000
a['fog']=a.low&a.fg
a['humid']=a.low&a.dep.between(-0.5,1)
a['hour']=(a.t.dt.hour+dict(Taiwan=8,Tenerife=0,Japan=9)[region])%24
a['month']=a.t.dt.to_period('M')
for label,b in [('all',a),('morning',a[a.hour.between(9,11)])]:
 c=b.groupby('id').agg(n=('low','size'),months=('month','nunique'),z=('ELEVATION','median'),x=('LONGITUDE','median'),y=('LATITUDE','median'),low=('low','mean'),fog=('fog','mean'),humid=('humid','mean'))
 print(label,c.round(5).to_string())
 c.to_csv('out/'+label+'.csv')
