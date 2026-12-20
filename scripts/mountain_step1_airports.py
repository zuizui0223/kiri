"""Stage 1a: spatial transfer on airport-only labels. No mountain truth read."""
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import rasterio as rio
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import LeaveOneGroupOut
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

OUT=Path("out"); OUT.mkdir(exist_ok=True)
AIRPORTS=set("RJFF RJFO RJFR RJFS RJFT RJFU RJFK RJFM RJFC RJFG RJFE RJDB RJDT RJFY RJFZ RJFN RJFA".split())
d=pd.read_csv("air/sample.csv.gz",parse_dates=["utc"])
assert set(d.station)<=AIRPORTS and len(d)>0
assert not d.duplicated(["station","utc"]).any()
assert set(d.fog)=={0,1}
s=requests.Session()
s.mount("https://",HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
tiles={}
def terrain(x,y):
    x,y=np.broadcast_arrays(x,y)
    shape=x.shape
    x,y=x.ravel(),y.ravel()
    out=np.full(len(x),np.nan)
    ix,iy=np.floor(x).astype(int),np.floor(y).astype(int)
    for i,j in set(zip(ix,iy)):
        take=(ix==i)&(iy==j)
        if (i,j) not in tiles:
            name=f"Copernicus_DSM_COG_30_N{j:02}_00_E{i:03}_00_DEM"
            r=s.get(f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif",timeout=(15,90))
            if r.status_code==404:
                tiles[i,j]=None
            else:
                r.raise_for_status()
                with rio.MemoryFile(r.content) as mf,mf.open() as ds:
                    tiles[i,j]=(ds.read(1).astype(float),ds.transform,ds.nodata)
        tile=tiles[i,j]
        if tile is None:
            continue # missing DEM is not a measured zero
        a,tr,nodata=tile
        rr,cc=rio.transform.rowcol(tr,x[take],y[take])
        rr,cc=np.asarray(rr),np.asarray(cc)
        valid=(rr>=0)&(rr<a.shape[0])&(cc>=0)&(cc<a.shape[1])
        vals=np.full(rr.shape,np.nan)
        vals[valid]=a[rr[valid],cc[valid]]
        if nodata is not None: vals[vals==nodata]=np.nan
        out[take]=vals
    return out.reshape(shape)

rows=[]
theta=np.arange(32)*2*np.pi/32
for st,g in d.groupby("station"):
    lon,lat=g.iloc[0][["lon","lat"]].astype(float)
    z=float(terrain(lon,lat))
    if not np.isfinite(z): raise ValueError(f"missing centre DEM: {st}")
    row={"station":st,"dem":z}
    for radius in (1,5,15):
        ring=terrain(lon+radius*np.cos(theta)/(111.2*np.cos(np.deg2rad(lat))),lat+radius*np.sin(theta)/111.2)
        q=ring[np.isfinite(ring)]
        if len(q)<16: raise ValueError(f"insufficient DEM coverage: {st} {radius}km")
        row[f"tpi{radius}"]=z-np.median(q)
        row[f"relief{radius}"]=np.percentile(q,90)-np.percentile(q,10)
        row[f"coverage{radius}"]=len(q)/len(ring)
    rows.append(row)
sites=pd.DataFrame(rows)
sites.to_csv(OUT/"terrain_support.csv",index=False)
d=d.merge(sites,on="station",validate="m:1")
d["tpi5_cloud"]=np.arcsinh(d.tpi5/100)*d.wetcloud
d["tpi15_cloud"]=np.arcsinh(d.tpi15/100)*d.wetcloud
d["relief5_cloud"]=np.log1p(d.relief5/100)*d.wetcloud
base=["mci","early"]
weather=base+["lcc","dep","speed","logblh","lograin","sat","wetcloud"]
models={"mci":base,"weather":weather,"terrain":weather+["valley","marine","lift"],"ridge_valley":weather+["valley","marine","lift","tpi5_cloud","tpi15_cloud","relief5_cloud"]}
assert d[list(set(sum(models.values(),[])))].notna().all().all()
for tr,te in LeaveOneGroupOut().split(d,d.fog,d.station):
    assert d.iloc[tr].fog.nunique()==2
    d.loc[te,"constant"]=d.iloc[tr].fog.mean()
    for name,cols in models.items():
        sc=StandardScaler().fit(d.iloc[tr][cols])
        fit=LogisticRegression(C=.1,max_iter=1000).fit(sc.transform(d.iloc[tr][cols]),d.iloc[tr].fog)
        d.loc[te,name]=fit.predict_proba(sc.transform(d.iloc[te][cols]))[:,1]
preds=["constant",*models]
assert d[preds].notna().all().all()
rows=[]
for panel,g in [("all",d),("day",d[d.early.eq(0)]),("night_early",d[d.early.eq(1)])]:
    if g.fog.nunique()<2:continue
    f=g.groupby("station")[["fog",*preds]].mean()
    for name in preds:
        rows.append(dict(panel=panel,model=name,n=len(g),events=int(g.fog.sum()),stations=len(f),
                         auc=roc_auc_score(g.fog,g[name]),ap=average_precision_score(g.fog,g[name]),
                         logloss=log_loss(g.fog,g[name],labels=[0,1]),
                         mae_pp=100*(f.fog-f[name]).abs().mean(),rho=spearmanr(f.fog,f[name]).statistic))
    f.to_csv(OUT/f"sites_{panel}.csv")
result=pd.DataFrame(rows)
result.to_csv(OUT/"metrics.csv",index=False)
print(result.to_string(index=False))
d[["station","utc","fog",*preds]].to_csv(OUT/"predictions.csv.gz",index=False)
