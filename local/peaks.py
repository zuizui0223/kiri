"""Independent mountain check. Use same-time upstream fields under steady winds."""
from parcel import es,move,mix,test
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.ndimage import map_coordinates
"""Backtrack in time-varying ERA5 10 m winds, sample GLO-90 along each path."""
from pathlib import Path
import pandas as pd
import numpy as np
import rasterio as rio
from global_land_mask import globe
tiles={}

def terrain(x,y,ix=None,iy=None):
 if ix is None:ix,iy=np.floor(x).astype(int),np.floor(y).astype(int)
 z=np.zeros(x.shape)
 for i,j in set(zip(ix,iy)):
  take=(ix==i)&(iy==j)
  if (i,j) not in tiles:
   name=f'Copernicus_DSM_COG_30_N{j:02}_00_E{i:03}_00_DEM'
   import requests
   url=f'https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif'
   for k in range(4):
    r=requests.get(url,timeout=45)
    if r.ok or r.status_code==404:break
   if r.status_code==404:
     assert globe.is_ocean(y[take],x[take]).all(),name
     tiles[i,j]=None
   else:
    r.raise_for_status()
    with rio.MemoryFile(r.content) as m,m.open() as ds:tiles[i,j]=(ds.read(1),ds.transform)
  if tiles[i,j] is not None:
   a,tr=tiles[i,j]
   rr,cc=map(np.asarray,rio.transform.rowcol(tr,x[take],y[take]))
   di=(cc>=a.shape[1]).astype(int)-(cc<0).astype(int)
   dj=(rr<0).astype(int)-(rr>=a.shape[0]).astype(int)
   outside=(di!=0)|(dj!=0)
   values=np.zeros(len(rr))
   values[~outside]=a[rr[~outside],cc[~outside]]
   if outside.any():
    values[outside]=terrain(x[take][outside],y[take][outside],i+di[outside],j+dj[outside])
   z[take]=values
 return z



sites={47818:('Unzen',32.737,130.262),47821:('Aso',32.880,131.073),47814:('Hita',33.32167,130.92833),47824:('Hitoyoshi',32.21667,130.755),47829:('Miyakonojo',31.73,131.08167)}
frames=[]
for year in [2008,2013]:
 for station,(name,lat,lon) in sites.items():
  a=pd.read_csv(f'in/{station}-{year}.csv',low_memory=False)
  a=a[(a.REPORT_TYPE=='FM-12')&a.DATE.str[11:16].isin(['00:00','06:00'])].copy()
  vis=a.VIS.str.split(',')
  aw=a.AW1.str.split(',')
  metres=pd.to_numeric(vis.str[0],errors='coerce')
  valid=metres.lt(999999)&~vis.str[1].isin(['2','3','6','7'])
  ww=pd.to_numeric(aw.str[0],errors='coerce')
  fog=ww.between(30,35)&~aw.str[1].isin(['2','3','6','7'])
  print(name,year,len(a),ww[valid&(metres<1000)].value_counts(dropna=False).to_dict())
  b=pd.DataFrame(dict(station=name,utc=pd.to_datetime(a.DATE),lat=lat,lon=lon,
        fog=np.where(valid&(metres<1000)&fog,1.,np.where(valid&(metres>=1000)&~fog,0.,np.nan)),
        low=np.where(valid,(metres<1000).astype(float),np.nan),ww=ww,metres=metres))
  assert not b.utc.duplicated().any()
  frames.append(b)

test()
d=pd.concat(frames,ignore_index=True)
for path in ["in","repeat"]:
 for part in range(8):
  with np.load(f'{path}/profile{part}.npz') as f,np.load(f'{path}/surface{part}.npz') as s:
   times=f['t']
   assert np.array_equal(times,s['t'])
   g=d[d.utc.isin(pd.DatetimeIndex(times))]
   t=times.searchsorted(g.utc.to_numpy('datetime64[h]'))
   assert np.array_equal(times[t],g.utc.to_numpy('datetime64[h]'))
   y=(g.lat.values-f["lat"][0])*4
   x=(g.lon.values-f["lon"][0])*4
   def interp(k,y,x):
    a=s["v"+str(k)]
    assert y.min()>=0 and x.min()>=0 and y.max()<a.shape[1]-1 and x.max()<a.shape[2]-1
    return map_coordinates(a,[t,y,x],order=1,output=np.float64)
   T,D,U,V=[interp(k,y,x) for k in range(4)]
   v=np.hypot(U,V).clip(.01)
   d.loc[g.index,"raw"]=np.minimum(100,100*es(D)/es(T))
   d.loc[g.index,"speed"]=v
   for km in [5,10,30]:
    dy=-km*V/v/111
    dx=-km*U/v/(111*np.cos(np.radians(g.lat.values)))
    for a,b in zip(["dx","dy","t","d"],[dx,dy,interp(0,y+4*dy,x+4*dx),interp(1,y+4*dy,x+4*dx)]):
     d.loc[g.index,a+str(km)]=b
assert d.raw.notna().all()
out=Path("out")
out.mkdir(exist_ok=True)
rows=[]
for km in [10,5,30]:
 a=d.copy()
 s=str(km)
 f=np.linspace(1,0,int(np.ceil(km/.09))+1)
 X=a.lon.values+np.outer(f,a["dx"+s])
 Y=a.lat.values+np.outer(f,a["dy"+s])
 z=terrain(X.ravel(),Y.ravel()).reshape(X.shape)
 z[globe.is_ocean(Y,X)]=0
 assert np.isfinite(z).all() and z.min()>-100
 T,D=a["t"+s].values,a["d"+s].values
 p=101325*np.exp(-z[0]/8430)
 a["flat"]=np.minimum(100,100*es(D)/es(T))
 a["net"]=z[-1]-z[0]
 a["height"]=z[-1]
 a["vapor"]=1000*mix(np.minimum(T,D),p)
 tau=1800*3600*a.speed.to_numpy(dtype=np.float64)/(km*1000)
 assert np.isfinite([T,D,p,tau]).all() and tau.min()>0
 print(km,T.dtype,tau.dtype,T.min(),T.max())
 for col,v in zip(["parcel","water","formed","lost","peak","endT"],move(z,T,D,p,tau)):
  a[col]=v
 a["combined"]=(a.raw+a.parcel)/2
 a["liquid"]=a.water>=.05
 a["up"]=(a.net>=30)&(a.speed>=2)
 a.to_csv(out/f"tracks{s}.csv",index=False)
 for panel,siteset in [("peaks",["Unzen","Aso"]),("five",list(a.station.unique()))]:
  for target in ["fog","low"]:
   b=a[a.station.isin(siteset)].dropna(subset=[target])
   b=b[b.groupby("utc").station.transform("size")==len(siteset)]
   if target=="fog" and panel=="peaks":assert len(b)==2484
   for year,g in [("all",b),("up",b[b.up]),*b.groupby(b.utc.dt.year)]:
    y=g[target].eq(1)
    n,p=(~y).sum(),y.sum()
    if not n or not p:continue
    budget=((g.raw>=95)&~y).sum()
    for key in ["raw","flat","parcel","combined","liquid"]:
     flag=g[key].ge(95) if key!="liquid" else g.liquid
     v=g[key] if key!="liquid" else g.water
     t=(flag&y).sum()
     fp=(flag&~y).sum()
     m=g.assign(hit=flag).groupby("station")[[target,"hit"]].mean()
     rho=m.hit.rank().corr(m[target].rank()) if m.nunique().min()>1 else np.nan
     cut=v[~y].nlargest(budget+1).iloc[-1]
     rows.append(dict(km=km,panel=panel,target=target,year=year,model=key,N=len(y),pos=p,tp=t,fp=fp,
       AP=average_precision_score(y,v),AUC=roc_auc_score(y,v),BA=(t/p+1-fp/n)/2,
       rho=rho,mae_pp=100*(m.hit-m[target]).abs().mean(),btp=((v>cut)&y).sum(),bfp=((v>cut)&~y).sum()))
r=pd.DataFrame(rows)
print(r.query("year=='all' and target=='fog'").to_string(index=False))
r.to_csv(out/"mountains.csv",index=False)
