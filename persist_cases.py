import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)
d=pd.read_csv('in/baseline.csv',dtype={'key':str})
d=d.dropna(subset=["cif_day","cif_night"]).sort_values(['area','z'],ascending=[True,False])
d=d[d.groupby('area').key.transform('size')>=3].groupby('area').head(30)
d=d[d.area.isin(sorted(d.area.unique())[int(sys.argv[1])::12])]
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
with cf.ThreadPoolExecutor(4) as pool:
 parts=[p for p in pool.map(read,[(i,y) for i in ids for y in (2023,2024)]) if p is not None]
 if not parts:
  open('out/empty','w').write('none');sys.exit()
 a=pd.concat(parts,ignore_index=True)
a.to_csv('out/hourly.csv.gz',index=False)
a=a[a.dep.notna() & ~a.rain].copy()
a['low']=a.vis<1000
a['fog']=a.low&a.fg
a['humid']=a.low&a.dep.between(-0.5,1)
a=a.sort_values(['id','t'])
def prior(k):
 g=a.shift(k)
 valid=(g.id==a.id)&(a.t-g.t==pd.Timedelta(hours=k))
 return valid,g.fog.eq(True)
v,f=prior(1)
u,h=prior(2)
a['longfog']=(a.fog&f&h).where(v&u)
a['continuefog']=a.fog.where(v&f)
a['hour']=(a.t.dt.hour+(a.LONGITUDE/15).round())%24
a['month']=a.t.dt.to_period('M')

g=2*np.pi/365*(a.t.dt.dayofyear-1+(a.t.dt.hour-12)/24)
eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
lat=np.radians(a.LATITUDE)
ha=np.radians((a.t.dt.hour*60+eq+4*a.LONGITUDE)/4-180)
a['period']=np.where(np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha)>0,'day','night')
c=a.groupby(['id','period']).agg(n=('fog','size'),longfog=('longfog','mean'),n3=('longfog','count'),cont=('continuefog','mean'),ncont=('continuefog','count'),months=('month','nunique'),zobs=('ELEVATION','median'),xobs=('LONGITUDE','median'),yobs=('LATITUDE','median'),low=('low','mean'),fog=('fog','mean'),humid=('humid','mean')).reset_index()
z=d.merge(c,left_on='key',right_on='id')
z=z[(z.n>=200)&(z.months>=20)&(abs(z.z-z.zobs)<50)&(np.hypot((z.x-z.xobs)*111*np.cos(np.radians(z.y)),(z.y-z.yobs)*111)<2)]
z=z[z.groupby('key').period.transform('size')==2]
z.to_csv('out/eligible.csv',index=False)
d=z.drop_duplicates('key').rename(columns={'key':'station','x':'lon','y':'lat'})
if d.empty:sys.exit()
import rasterio as rio,requests
from global_land_mask import globe
theta=np.arange(0,360,5)*np.pi/180
pts=[]
for b in d.itertuples():
 x,y=b.lon,b.lat
 dx=1/(111*np.cos(np.radians(y)));dy=1/111
 X=x-np.outer(np.cos(theta),np.arange(1,51)/10)*dx
 Y=y-np.outer(np.sin(theta),np.arange(1,51)/10)*dy
 pts.append(pd.DataFrame(dict(station=b.station,x=np.r_[x,X.ravel()],y=np.r_[y,Y.ravel()])))
a=pd.concat(pts,ignore_index=True)
def sample(item):
 (i,j),b=item
 name=f"Copernicus_DSM_COG_10_{'N' if j>=0 else 'S'}{abs(j):02}_00_{'E' if i>=0 else 'W'}{abs(i):03}_00_DEM"
 url=f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
 for k in range(4):
  try:
   r=requests.get(url,timeout=45)
   if r.status_code==404:
    if not globe.is_ocean(b.y.values,b.x.values).all():
     print('unavailable',name)
     return pd.Series(np.nan,index=b.index)
    return pd.Series(0.,index=b.index)
   r.raise_for_status()
   with rio.MemoryFile(r.content) as m,m.open() as ds:
    iy,ix=rio.transform.rowcol(ds.transform,b.x.values,b.y.values)
    z=ds.read(1)[np.clip(iy,0,ds.height-1),np.clip(ix,0,ds.width-1)]
    return pd.Series(z,index=b.index)
  except Exception:
   if k==3:raise
import concurrent.futures as cf
with cf.ThreadPoolExecutor(3) as p:
 a['z']=pd.concat(p.map(sample,a.groupby([np.floor(a.x).astype(int),np.floor(a.y).astype(int)])))
bad=a.loc[~a.z.between(-500,9000),'station'].unique()
print('Excluded incomplete DEM',bad)
a=a[~a.station.isin(bad)]
z=z[~z.key.isin(bad)]
z.to_csv('out/eligible.csv',index=False)
if a.empty:sys.exit()
rows=[]
for key,g in a.groupby('station'):
 z=g.z.values
 h=z[1:].reshape(len(theta),50)
 path=np.c_[h[:,::-1],np.repeat(z[0],len(theta))]
 climb=np.maximum(0,np.diff(path,axis=1)).sum(axis=1)
 rows.append(pd.DataFrame(dict(station=key,angle30=np.arange(0,360,5),h30=z[0],relief=np.ptp(z),net=z[0]-h[:,9::10].mean(axis=1),climb=climb,ridge=path.max(axis=1)-z[0])))
pd.concat(rows).to_csv('out/paths.csv',index=False)
print(len(rows))
