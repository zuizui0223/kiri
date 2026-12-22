from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import zipfile,re,time
import numpy as np,pandas as pd,xarray as xr
from scipy.optimize import least_squares
out=Path("out");out.mkdir(exist_ok=True)
for p in Path("source").glob("*.zip"):
    with zipfile.ZipFile(p) as z:z.extractall("raw")
rows=[];profiles={}
for p in sorted(Path("raw").rglob("*.nc")):
    m=re.fullmatch(r"(LOWI|PATSCH)_(\d{8})_(\d{4})\.nc",p.name)
    if not m:continue
    site,day,hm=m.groups();t=pd.to_datetime(day+hm,format="%Y%m%d%H%M")
    with xr.open_dataset(p) as d:
        h=d.zsl.values-d.site_zsl.item()
        T=d.ta.values
        sp=d.wspeed.values;di=d.wdir.values
        lat=d.site_lat.item();lon=d.site_lon.item()
    ok=np.isfinite(h)&np.isfinite(T)&(h>=-10)&(h<=1500)&(T>-80)&(T<50)
    if ok.sum()<5:continue
    hh=h[ok];TT=T[ok];i=np.argsort(hh);hh=hh[i];TT=TT[i]
    # Surface temperature reference from 0–10 m (allow launch height uncertainty).
    surf=(hh>=-5)&(hh<=10)
    if not surf.any():continue
    t0=np.median(TT[surf])
    # Observed inversion top in 20 m bins; stop at first sustained decline.
    obsdepth=0.;obsstrength=0.;prev=t0
    for j in range(10,710,20):
        b=(hh>=j)&(hh<j+20)
        if not b.any():break
        v=np.median(TT[b])
        if v<=t0 or v<prev-.15:break
        obsdepth=j+10;obsstrength=max(obsstrength,v-t0);prev=v
    w=np.isfinite(sp)&np.isfinite(di)&(sp>=0)&(sp<80)&(di>=0)&(di<=360)
    wind=[]
    for lo,hi in [(10,40),(40,100),(300,500)]:
        q=w&(h>=lo)&(h<=hi)
        wind += [np.mean(-sp[q]*np.sin(np.deg2rad(di[q]))) if q.sum()>=2 else np.nan,np.mean(-sp[q]*np.cos(np.deg2rad(di[q]))) if q.sum()>=2 else np.nan,int(q.sum())]
    rows.append([site,t,lat,lon,t0,obsdepth,obsstrength,*wind])
    profiles[(site,t)]=(hh,TT)
d=pd.DataFrame(rows,columns="site time lat lon obs_t0 obs_depth obs_strength u10 v10 n10 u40 v40 n40 u300 v300 n300".split())
assert len(d)>80
d["hour"]=d.time.dt.round("h")
d["night"]=d.time.dt.hour.isin([18,19,20,21,22,23,0,1,2,3,4,5])
d.to_csv(out/"observations.csv",index=False)
print(d.groupby("site")[["n10","n40","n300","obs_depth"]].agg(["count","median"]).to_string(),flush=True)
surf=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
model=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
sites=d[["site","lat","lon"]].drop_duplicates("site").set_index("site")
def nearest(ds):
    return np.abs(ds.latitude.values[:,None]-sites.lat.values).argmin(0),np.abs(ds.longitude.values[:,None]-sites.lon.values).argmin(0)
si=nearest(surf);mi=nearest(model)
levels=[137,136,135,133,130,126,122]
def field(ds,k,t,indices,lev=None):
    for attempt in range(5):
        try:
            a=ds[k].sel(time=np.datetime64(t))
            if lev is not None:a=a.sel(hybrid=lev)
            return a.transpose("latitude","longitude").values[indices]
        except Exception:
            if attempt==4:raise
            time.sleep(2)
def run(t):
    t2=field(surf,"2m_temperature",t,si)-273.15
    u=field(surf,"10m_u_component_of_wind",t,si);v=field(surf,"10m_v_component_of_wind",t,si)
    T=np.array([field(model,"temperature",t,mi,lev)-273.15 for lev in levels])
    H=np.array([field(model,"geopotential",t,mi,lev)/9.80665 for lev in levels]);H=H-H[0]+10.
    assert np.all(np.diff(H,axis=0)>0)
    depth=np.zeros(len(sites));strength=depth.copy();on=T[0]>t2
    for k in range(len(levels)):
        if k:on=on&(T[k]>T[k-1]-.05)&(T[k]>t2)
        depth=np.where(on,H[k],depth);strength=np.where(on,np.maximum(T[k]-t2,strength),strength)
    return pd.DataFrame(dict(site=sites.index,hour=t,era_u=u,era_v=v,era_t0=t2,era_depth=depth,era_strength=strength))
with ThreadPoolExecutor(8) as pool:
    vals=[]
    for i,a in enumerate(pool.map(run,sorted(d.hour.unique()))):
        vals.append(a)
        if i%10==0:print(i,len(d.hour.unique()),flush=True)
z=d.merge(pd.concat(vals),on=["site","hour"],validate="m:1")
z["date"]=z.time.dt.date
# No use of Japanese fog labels in calibration. Train on opposite site and exclude
# same UTC day as each test record to limit synchronous weather leakage.
z["obs_speed"]=np.hypot(z.u10,z.v10);z["era_speed"]=np.hypot(z.era_u,z.era_v)
z=z[z.night&z[["u10","v10","era_u","era_v","era_strength"]].notna().all(axis=1)].copy()
assert z.site.nunique()==2 and len(z)>=20
def estimate(g,mode):
    U=g[["era_u","era_v"]].to_numpy();Y=g[["u10","v10"]].to_numpy()
    S=g.era_strength.to_numpy()
    if mode=="constant":
        a=np.clip((U*Y).sum()/max((U*U).sum(),1e-9),0,2);return a,0.
    def err(p):return (U*(p[0]/(1+p[1]*S))[:,None]-Y).ravel()
    return least_squares(err,[.6,.2],bounds=([0,0],[2,5])).x
params=[]
for (site,date),g in z.groupby(["site","date"]):
    train=z[(z.site!=site)&(z.date!=date)]
    assert len(train)>=5
    for mode in ["constant","stable"]:
        a,b=estimate(train,mode);factor=a/(1+b*g.era_strength)
        for c in ["u","v"]:z.loc[g.index,mode+"_"+c]=g["era_"+c]*factor
        params.append([site,date,mode,len(train),a,b])
pd.DataFrame(params,columns="site date model n a b".split()).to_csv(out/"fold_parameters.csv",index=False)
scores=[]
for site,g in [("all",z),*z.groupby("site")]:
    for m in ["era","constant","stable"]:
        u,v=g[m+"_u"],g[m+"_v"];sp=np.hypot(u,v)
        scores.append([site,m,len(g),np.sqrt(((u-g.u10)**2+(v-g.v10)**2).mean()),np.abs(sp-g.obs_speed).mean(),sp.mean(),g.obs_speed.mean()])
pd.DataFrame(scores,columns="site model n vector_RMSE speed_MAE pred_mean_speed obs_mean_speed".split()).to_csv(out/"scores.csv",index=False)
invs=[]
for site,g in [("all",z),*z.groupby("site")]:
    invs.append([site,len(g),int((g.obs_depth>0).sum()),int((g.era_depth>0).sum()),int(((g.obs_depth>0)&(g.era_depth>0)).sum()),g.obs_depth.mean(),g.era_depth.mean(),g.obs_strength.mean(),g.era_strength.mean()])
pd.DataFrame(invs,columns="site n obs_inv era_inv both obs_depth_mean era_depth_mean obs_strength_mean era_strength_mean".split()).to_csv(out/"inversion.csv",index=False)
z.to_csv(out/"matched.csv",index=False)
print(pd.read_csv(out/"scores.csv").to_string(index=False))
print(pd.read_csv(out/"inversion.csv").to_string(index=False))
