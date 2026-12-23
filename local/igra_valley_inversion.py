from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import subprocess,zipfile
import numpy as np,pandas as pd,xarray as xr,rasterio
from scipy.optimize import least_squares
out=Path("out");out.mkdir(exist_ok=True)
base="https://www.ncei.noaa.gov/pub/data/igra"
def grab(url,path):
    subprocess.run(["curl","-fsSL","--retry","3","--max-time","180",url,"-o",str(path)],check=True)
grab(base+"/igra2-station-list.txt","stations.txt")
grab(base+"/data/igra2-data-format.txt","format.txt")
ids={"USM00072572":"Salt Lake City","USM00072681":"Boise","USM00072476":"Grand Junction","USM00072489":"Reno"}
sites=[]
for line in Path("stations.txt").read_text().splitlines():
    if line[:11] in ids:
        sites.append([line[:11],line[41:71].strip(),float(line[12:20]),float(line[21:30]),float(line[31:37])])
s=pd.DataFrame(sites,columns=["site","name","lat","lon","elev"])
assert len(s)==4
print(s.to_string(index=False),flush=True)
zlevels=np.array([0.,30,60,100,200,350,500])
def observations(r):
    path=Path(r.site+".zip")
    grab(base+"/data/data-por/"+r.site+"-data.txt.zip",path)
    rows=[]
    def emit(t,profile):
        if t is None or len(profile)<4:return
        a=np.asarray(profile)
        # Surface marker is mandatory; then integrate hypsometrically from station elevation.
        surface=a[a[:,2]==1]
        if not len(surface):return
        p0=surface[:,0].max()
        a=a[a[:,0]<=p0];a=a[np.argsort(-a[:,0])]
        _,j=np.unique(a[:,0],return_index=True);a=a[np.sort(j)]
        if len(a)<4 or a[0,0]!=p0:return
        h=np.r_[0,np.cumsum(287.05/9.80665*(a[1:,1]+a[:-1,1])/2*np.log(a[:-1,0]/a[1:,0]))]
        if h[-1]<500:return
        k=np.searchsorted(h,zlevels,side="left").clip(1,len(h)-1)
        # Exclude soundings that require extrapolation or interpolate across very wide gaps.
        if np.any((h[k]-h[k-1])[1:]>500):return
        temp=np.interp(zlevels,h,a[:,1])
        rows.append([r.site,t,len(a),*temp])
    with zipfile.ZipFile(path) as f:
        name=next(n for n in f.namelist() if n.endswith(".txt"))
        t=None;profile=[]
        for raw in f.open(name):
            line=raw.decode("ascii",errors="replace")
            if line.startswith("#"):
                emit(t,profile);t=None;profile=[]
                x=line.split()
                try:
                    yr,mo,day,hr=map(int,x[1:5])
                    if yr in [2020,2021] and mo in [1,2] and day%2==1 and hr==12:t=pd.Timestamp(yr,mo,day,hr)
                except Exception:pass
            elif t is not None:
                try:
                    p=int(line[9:15]);temp=int(line[22:27])
                    if p>0 and -850<temp<600:profile.append((p,temp/10+273.15,int(line[1]=="1")))
                except ValueError:pass
        emit(t,profile)
    return rows
with ThreadPoolExecutor(4) as pp:
    obs=pd.DataFrame([r for a in pp.map(observations,s.itertuples()) for r in a],columns=["site","hour","levels",*[f"obs_{int(h)}" for h in zlevels]])
print(obs.groupby("site").size(),flush=True);assert obs.site.nunique()==4 and len(obs)>=80
obs.to_csv(out/"observed_profiles.csv",index=False)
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
s[["relief","pond"]]=[relief(r) for r in s.itertuples()]
s[["relief15","pond15"]]=[relief(r,15000,270) for r in s.itertuples()]
s.to_csv(out/"terrain.csv",index=False)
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
z=obs.merge(e,on=["site","hour"],validate="1:1").merge(s,on="site",validate="m:1")
Y=z[[f"obs_{int(h)}" for h in zlevels]].values
raw=z[[f"raw_{int(h)}" for h in zlevels]].values
alt=z[[f"alt_{int(h)}" for h in zlevels]].values
# Cooling proxy: thermal radiation, shelter from wind and positive terrain depression.
preds={};coefs=[]
for label,rc,pc in [("cold_profile","relief","pond"),("cold_basin15","relief15","pond15")]:
    forcing=z.radiation.values/(1+z.wind.values/3)*(1-np.exp(-z[pc].values/100))
    H=np.clip(z[rc].values/2,30,300)
    F=forcing[:,None]*np.exp(-zlevels[None,:]/H[:,None])
    pred=alt.copy()
    for site in z.site.unique():
        train=z.site!=site;test=~train
        w=z.site.map(1/z[train].site.value_counts()).fillna(0).to_numpy()**.5
        D=F[:,[0]]-F[:,1:]
        target=(Y[:,1:]-Y[:,[0]])-(alt[:,1:]-alt[:,[0]])
        alpha=float(np.clip(np.sum((D*target*w[:,None]**2)[train])/max(np.sum((D**2*w[:,None]**2)[train]),1e-12),0,10))
        pred[test]=alt[test]-alpha*F[test]
        coefs.append([site,label,int(train.sum()),alpha])
    preds[label]=pred
pd.DataFrame(coefs,columns=["site","model","n_train","cooling_coef"]).to_csv(out/"coefficients.csv",index=False)
def getinv(T):
    delta=T-T[:,[0]];k=np.argmax(delta,axis=1)
    st=delta[np.arange(len(T)),k];h=np.where(st>=.5,zlevels[k],0)
    return st,h
obsS,obsH=getinv(Y)
scores=[]
for site in ["all",*z.site.unique()]:
    q=np.ones(len(z),bool) if site=="all" else z.site==site
    for label,T in [("raw",raw),("altitude",alt),*preds.items()]:
        st,h=getinv(T)
        scores.append([site,label,int(q.sum()),np.sqrt(np.mean((T[q]-Y[q])**2)),np.sqrt(np.mean(((T-T[:,[0]])[q]-(Y-Y[:,[0]])[q])**2)),np.abs(st[q]-obsS[q]).mean(),np.abs(h[q]-obsH[q]).mean(),(obsH[q]>0).sum(),(h[q]>0).sum(),((h[q]>0)&(obsH[q]>0)).sum()])
        for j,l in enumerate(zlevels):z[f"{label}_{int(l)}"]=T[:,j]
        z[label+"_strength"]=st;z[label+"_depth"]=h
z["obs_strength"]=obsS;z["obs_depth"]=obsH
z.to_csv(out/"matched.csv",index=False)
pd.DataFrame(scores,columns="site model n profile_RMSE gradient_RMSE strength_MAE depth_MAE obs_inv pred_inv overlap".split()).to_csv(out/"scores.csv",index=False)
print(pd.read_csv(out/"scores.csv").to_string(index=False))
