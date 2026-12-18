from new_era import boxes,mci
from scripts import global_visibility as gv
from scripts.global_visibility import *
from rasterio.io import MemoryFile
from pathlib import Path
s=session()
gv.YEAR=2024
h=pd.read_csv(io.BytesIO(get(s,HISTORY).content),dtype=str)
h['id']=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
for c in ['LAT','LON','BEGIN','END']:h[c]=pd.to_numeric(h[c],errors='coerce')
region=list(boxes)[int(__import__('sys').argv[1])]
lo,hi,left,right=boxes[region]
q=h[h.LAT.between(lo,hi)&h.LON.between(left,right)&(h.BEGIN<=20241231)&(h.END>=20240101)]
ts=[t for t in mci.slots([2024]) if t.hour==12 or (t.hour in [9,18] and t.day<=14)]
days={t.date() for t in ts}
def fetch(k):
 try:
  b=process(('2024/'+k+'.csv',region))[0].dropna(subset=['fog'])
  if len(b)<500:return
  b=b[b.slot.dt.hour.isin([9,12,18])]
  lat,lon,z=b[['LATITUDE','LONGITUDE','ELEVATION']].median()
  if not (lo<=lat<=hi and left<=lon<=right and 0<z<4400):return
  a=b[~b.slot.dt.date.isin(days)]
  v=a.groupby([a.slot.dt.month,a.slot.dt.hour]).fog.mean()
  if len(v)!=36:return
  return dict(STATION=k,region=region,lat=lat,lon=lon,z=z,matched=np.average(v,weights=np.tile([1,2,1],12)),known=len(a),times=' '.join(b.loc[b.slot.dt.date.isin(days),'slot'].dt.strftime('%Y%m%d%H')))
 except Exception as e:print(k,str(e)[:120])
with concurrent.futures.ThreadPoolExecutor(5) as pool:
 rows=[x for x in pool.map(fetch,q.id.unique()) if x]
print(region,len(q),len(rows),flush=True)
cache={}
def sample(lat,lon):
    z=np.full(lat.shape,np.nan,np.float32)
    tiles=np.floor(lat).astype(int)*1000+np.floor(lon).astype(int)
    for code in np.unique(tiles):
        south=int(np.ceil(code/1000))
        west=int(code-1000*south)
        name=f"Copernicus_DSM_COG_30_N{south:02d}_00_W{-west:03d}_00_DEM"
        sel=tiles==code
        if sel.sum()<1:continue
        if code not in cache:
            raw=get(s,f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif").content
            with MemoryFile(raw) as f,f.open() as src:
                cache[code]=(src.read(1,masked=True).filled(np.nan),~src.transform)
        a,inv=cache[code]
        col,row=inv*(lon[sel],lat[sel])
        z[sel]=a[row.astype(int).clip(0,a.shape[0]-1),col.astype(int).clip(0,a.shape[1]-1)]
    assert np.isfinite(z).all() and z.min()>-100 and z.max()<5500
    return z
out=Path('out');out.mkdir(exist_ok=True)
a=np.arange(0,360,5)[:,None]*np.pi/180
r=np.arange(250,10250,250)
good=[]
for row in rows:
 lat=row['lat'];lon=row['lon']
 try:
  if len(cache)>15:cache.clear()
  z=sample(lat+np.sin(a)*r/111200,lon+np.cos(a)*r/(111200*np.cos(np.radians(lat))))
  row['dem']=float(sample(np.array([lat]),np.array([lon]))[0])
  row['relief']=float(np.ptp(z))
  for j in [1,3,10]:row['v'+str(j)]=float(z[:,:4*j].mean()-row['dem'])
  np.save(out/(row['STATION']+'.npy'),z[:,7:16].mean(1))
  good.append(row)
 except Exception as e:print(row['STATION'],repr(e)[:120])
pd.DataFrame(good).to_csv(out/(region+'.csv'),index=False)
print(len(good))
