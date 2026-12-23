from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import subprocess,zipfile,re
import numpy as np,pandas as pd,xarray as xr,rasterio
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
out=Path("out");out.mkdir(exist_ok=True)
def grab(url,path):
    subprocess.run(["curl","-fsSL","--retry","3","--max-time","180",url,"-o",str(path)],check=True)
zlevels=np.array([0.,30,60,100,200,350,500])
for p in Path("piano").glob("*.zip"):
    with zipfile.ZipFile(p) as f:f.extractall("raw")
rows=[];stations={}
for p in sorted(Path("raw").rglob("*.nc")):
    m=re.fullmatch(r"(LOWI|PATSCH)_(\d{8})_(\d{4})\.nc",p.name)
    if not m:continue
    site,day,hm=m.groups();t=pd.to_datetime(day+hm,format="%Y%m%d%H%M")
    if t.hour not in [18,19,20,21,22,23,0,1,2,3,4,5]:continue
    with xr.open_dataset(p) as d:
        h=d.zsl.values-float(d.site_zsl.item())
        T=d.ta.values+273.15
        stations[site]=[site,site,float(d.site_lat.item()),float(d.site_lon.item()),float(d.site_zsl.item())]
    ok=np.isfinite(h)&np.isfinite(T)&(h>=-10)&(h<=1500)&(T>193)&(T<323)
    h=h[ok];T=T[ok];i=np.argsort(h);h=h[i];T=T[i]
    q=(h>=-5)&(h<=10)
    if not q.any() or h.max()<500:continue
    t0=np.median(T[q])
    q=h>10;h=np.r_[0,h[q]];T=np.r_[t0,T[q]]
    k=np.searchsorted(h,zlevels,side="left").clip(1,len(h)-1)
    if np.any((h[k]-h[k-1])[1:]>500):continue
    rows.append([site,t.round("h"),*np.interp(zlevels,h,T)])
obs=pd.DataFrame(rows,columns=["site","hour",*[f"obs_{int(h)}" for h in zlevels]]).groupby(["site","hour"],as_index=False).mean()
s=pd.DataFrame(stations.values(),columns=["site","name","lat","lon","elev"])
assert obs.site.nunique()==2 and len(obs)>=50
print("PIANO",obs.groupby("site").size(),flush=True)
@lru_cache(None)
def tile(i,j):
    ns=f"N{i:02d}" if i>=0 else f"S{-i:02d}";ew=f"E{j:03d}" if j>=0 else f"W{-j:03d}"
    name=f"Copernicus_DSM_COG_30_{ns}_00_{ew}_00_DEM"
    p=Path(name+".tif")
    if not p.exists():grab(f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif",p)
    with rasterio.open(p) as d:return d.read(1),~d.transform
def relief(r,radius=1980,spacing=90):
    xy=np.arange(-radius,radius+1,spacing);X,Y=np.meshgrid(xy,xy);sel=np.hypot(X,Y)<=radius
    x=r.lon+X[sel]/(111320*np.cos(np.radians(r.lat)));y=r.lat+Y[sel]/111320
    h=np.full(x.shape,np.nan)
    for i,j in set(zip(np.floor(y).astype(int),np.floor(x).astype(int))):
        q=(np.floor(y)==i)&(np.floor(x)==j);a,inv=tile(i,j);c,k=inv*(x[q],y[q]);h[q]=a[k.astype(int).clip(0,a.shape[0]-1),c.astype(int).clip(0,a.shape[1]-1)]
    assert np.isfinite(h).all()
    return np.quantile(h,.9)-np.quantile(h,.1),max(0,np.quantile(h,.75)-r.elev)

surf=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
model=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
def nearest(ds):
    return np.abs(ds.latitude.values[:,None]-s.lat.values).argmin(0),np.abs((ds.longitude.values[:,None]-s.lon.values+180)%360-180).argmin(0)
si=nearest(surf);mi=nearest(model)
assert np.max(np.abs((surf.longitude.values[si[1]]-s.lon.values+180)%360-180))<=.126
print('matched longitude',surf.longitude.values[si[1]],flush=True)
lev=[137,136,135,133,130,126,122,118,114]
def field(ds,k,t,indices,l=None):
    for attempt in range(4):
        try:
            a=ds[k].sel(time=np.datetime64(t))
            if l is not None:a=a.sel(hybrid=l)
            return a.transpose("latitude","longitude").values[indices]
        except Exception:
            if attempt==3:raise
def extrap(h,T,target):
    v=np.interp(target,h,T)
    v=np.where(target<h[0],T[0]-.0065*(target-h[0]),v)
    return v
def weather(t):
    T=np.array([field(model,"temperature",t,mi,l) for l in lev])
    H=np.array([field(model,"geopotential",t,mi,l)/9.80665 for l in lev])
    t2=field(surf,"2m_temperature",t,si)
    u=field(surf,"10m_u_component_of_wind",t,si);v=field(surf,"10m_v_component_of_wind",t,si)
    radiation=np.sum([np.maximum(0,-field(surf,"surface_net_thermal_radiation",t-pd.Timedelta(hours=k),si))/1e6 for k in range(6)],axis=0)
    rows=[]
    for i,r in enumerate(s.itertuples()):
        h=np.r_[H[0,i]-8,H[:,i]];tt=np.r_[t2[i],T[:,i]]
        assert np.all(np.diff(h)>0)
        raw=extrap(h,tt,h[0]+zlevels)
        alt=extrap(h,tt,r.elev+zlevels)
        rows.append([r.site,t,h[0]-2,radiation[i],np.hypot(u[i],v[i]),*raw,*alt])
    return rows
with ThreadPoolExecutor(8) as pool:
    vals=[]
    for i,r in enumerate(pool.map(weather,sorted(obs.hour.unique()))):
        vals+=r
        if i%5==0:print("ERA5",i,len(obs.hour.unique()),flush=True)
e=pd.DataFrame(vals,columns=["site","hour","era_elev","radiation","wind",*[f"raw_{int(h)}" for h in zlevels],*[f"alt_{int(h)}" for h in zlevels]])

a=obs.merge(e,on=["site","hour"],validate="1:1").merge(s,on="site",validate="m:1")
a["campaign"]="PIANO"
u=pd.read_csv("igra/matched.csv");u["campaign"]="IGRA";u["hour"]=pd.to_datetime(u.hour,format="mixed")
z=pd.concat([u,a],ignore_index=True)
assert len(u)==193 and z.site.nunique()==6
def sample(x,y):
    h=np.full(x.shape,np.nan)
    for i,j in set(zip(np.floor(y).astype(int).ravel(),np.floor(x).astype(int).ravel())):
        q=(np.floor(y)==i)&(np.floor(x)==j);a,inv=tile(i,j);c,k=inv*(x[q],y[q]);h[q]=a[k.astype(int).clip(0,a.shape[0]-1),c.astype(int).clip(0,a.shape[1]-1)]
    assert np.isfinite(h).all()
    return h
def outlet(r,radius):
    d=np.arange(270,radius+1,90);theta=np.radians(np.arange(0,360,5))
    X=d[None,:]*np.sin(theta[:,None]);Y=d[None,:]*np.cos(theta[:,None])
    x=r.lon+X/(111320*np.cos(np.radians(r.lat)));y=r.lat+Y/111320
    h=sample(x,y)
    sill=np.maximum(0,h.max(axis=1)-r.elev)
    return np.quantile(sill,.1),np.min(sill),np.median(sill)
rows=[]
for r in z[["site","name","lat","lon","elev"]].drop_duplicates("site").itertuples():
    rel2,dep2=relief(r);rel15,dep15=relief(r,15000,270)
    rows.append([r.site,rel2,dep2,rel15,dep15,*outlet(r,1980),*outlet(r,4950),*outlet(r,14940)])
geo=pd.DataFrame(rows,columns="site rel2 dep2 rel15 dep15 sill2 min2 median2 sill5 min5 median5 sill15 min15 median15".split())
geo.to_csv(out/"terrain.csv",index=False)
z=z.merge(geo,on="site",validate="m:1")
def inv(P):
    D=P-P[:,[0]];k=D.argmax(1);st=D[np.arange(len(P)),k]
    return st,np.where(st>=.5,zlevels[k],0)
for m in ["obs","raw","alt"]:
    P=z[[f"{m}_{int(h)}" for h in zlevels]].values
    z[m+"_s"],z[m+"_h"]=inv(P)
    # Upper potential-temperature difference proxy (K), local 200–500 m
    z[m+"_stability"]=P[:,-1]-P[:,4]+9.80665/1004*300
z["dz"]=z.elev-z.era_elev
z["cool"]=z.radiation/(1+z.wind/3)*(1-np.exp(-z.dep15/100))
z["raw_gradient"]=z.raw_100-z.raw_0
z["alt_gradient"]=z.alt_100-z.alt_0
assert np.isfinite(z[["obs_s","obs_h","raw_s","raw_h","alt_s","alt_h","alt_stability","cool","sill5"]]).all().all()
sf=["raw_s","alt_s","raw_gradient","alt_gradient","radiation","wind","cool","dz"]
basic=["raw_h","alt_h","raw_s","alt_s"]
metf=basic+["raw_stability","alt_stability","radiation","wind"]
geof=metf+["sill2","sill5","sill15","rel15","dep15"]
# Prespecified regularized linear regression, station-balanced; no validation-driven tuning.
def fit(x,y,w,xt):
    mean=np.average(x,axis=0,weights=w);sd=np.sqrt(np.average((x-mean)**2,axis=0,weights=w))
    sd=np.where(sd<1e-6,1,sd)
    return Ridge(alpha=10).fit((x-mean)/sd,y,sample_weight=w).predict((xt-mean)/sd)
rows=[];pp=[]
folds=[(site,(z.campaign=="IGRA")&(z.site!=site),z.site==site) for site in u.site.unique()]
folds += [("PIANO_external",z.campaign=="IGRA",z.campaign=="PIANO")]
for fold,tr,te in folds:
    train=z[tr];test=z[te].copy();w=train.site.map(1/train.site.value_counts()).values;w=w/w.mean()
    test["fold"]=fold
    test["clim_s"]=np.average(train.obs_s,weights=w)
    test["clim_h"]=np.average(train.obs_h,weights=w)
    # Strength and top height are independent response variables.
    test["split_s"]=np.clip(fit(train[sf].values,train.obs_s.values,w,test[sf].values),0,20)
    for m,feats in [("split_basic",basic),("split_stable",metf),("split_outlet",geof)]:
        test[m+"_s"]=test.split_s
        test[m+"_h"]=np.clip(fit(train[feats].values,train.obs_h.values,w,test[feats].values),0,500)
        # A soft depth limit only where diagnosed terrain sill is low; this is a heuristic,
        # not a physical prohibition on cold pools rising above terrain sill.
        if m=="split_outlet":
            test["softcap_s"]=test.split_s
            cap=np.clip(test.sill5+100,100,500)
            test["softcap_h"]=np.minimum(test[m+"_h"],cap)
    pp.append(test)
p=pd.concat(pp,ignore_index=True)
models=["raw","alt","clim","split_basic","split_stable","split_outlet","softcap"]
for reg,t in [("IGRA_LORO",p[p.campaign=="IGRA"]),("PIANO_external",p[p.campaign=="PIANO"]),*p.groupby("site")]:
    for m in models:
        s=t[m+"_s"];h=t[m+"_h"];y=t.obs_h>0
        ap=average_precision_score(y,s) if y.nunique()==2 else np.nan
        rows.append([reg,m,len(t),int(y.sum()),np.abs(s-t.obs_s).mean(),np.abs(h-t.obs_h).mean(),np.abs(h[y]-t.obs_h[y]).mean(),ap,int((s>=.5).sum()),int(((s>=.5)&y).sum())])
pd.DataFrame(rows,columns="region model n obs_inversions strength_MAE depth_MAE depth_MAE_inversion AP pred_inversions overlap".split()).to_csv(out/"scores.csv",index=False)
p.to_csv(out/"predictions.csv",index=False)
print(pd.read_csv(out/"scores.csv").to_string(index=False))
