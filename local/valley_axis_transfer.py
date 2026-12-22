from pathlib import Path
import zipfile,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,xarray as xr,rasterio
from scipy.optimize import lsq_linear
out=Path("out");out.mkdir(exist_ok=True)
with zipfile.ZipFile("seecap/momaa.zip") as f:f.extractall("raw")
# Basin-level comparison: all SEECAP stations share a reference location at the Nordic arena.
# Exact station coordinates were not found in the source files; no station-level DEM attribution.
center=(47.3224,11.1754)
p=pd.read_csv("piano/matched.csv")
p["valley"]=p.site
p["hour"]=pd.to_datetime(p.hour,format="mixed")
p=p.rename(columns={"u10":"obs_u","v10":"obs_v"})
p["clock"]="PIANO"
s=[]
for f in sorted(Path("raw").rglob("MOMAA??.dat")):
    a=pd.read_csv(f,low_memory=False)
    t=pd.to_datetime(a.TIMESTAMP,errors="coerce",format="mixed")
    speed=pd.to_numeric(a.VWact_WVc2,errors="coerce")
    deg=pd.to_numeric(a.VWact_WVc3,errors="coerce")
    # Campbell wind-vector output: resultant speed and meteorological direction.
    valid=t.notna()&speed.between(0,60)&deg.between(0,360)
    b=pd.DataFrame(dict(raw_hour=t.dt.round("h"),u=-speed*np.sin(np.deg2rad(deg)),v=-speed*np.cos(np.deg2rad(deg)),temp=pd.to_numeric(a.TAact_Avg,errors="coerce")))[valid]
    b=b[(b.raw_hour>="2020-01-01")&(b.raw_hour<"2020-03-01") & b.raw_hour.dt.hour.isin([0,3,21])]
    b=b.groupby("raw_hour").agg(obs_u=("u","mean"),obs_v=("v","mean"),temp=("temp","mean"),n=("u","size")).reset_index()
    b=b[b.n>=30];b["station"]=f.stem;s.append(b)
q=pd.concat(s);q.to_csv(out/"seecap_station_hour.csv",index=False)
z=q.groupby("raw_hour").agg(obs_u=("obs_u","mean"),obs_v=("obs_v","mean"),temp=("temp","mean"),stations=("station","nunique")).reset_index()
z=z[z.stations>=4]
assert len(z)>=50
# Timezone in supplied CSV is not explicit. Primary local CET, alternative UTC.
z=pd.concat([z.assign(hour=z.raw_hour-pd.Timedelta(hours=1),clock="CET"),z.assign(hour=z.raw_hour,clock="UTC")],ignore_index=True)
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
ii=np.abs(ds.latitude.values-center[0]).argmin();jj=np.abs(ds.longitude.values-center[1]).argmin()
def get(t):
    for attempt in range(4):
        try:
            vals=[]
            for k in ["10m_u_component_of_wind","10m_v_component_of_wind","2m_temperature"]:
                vals.append(float(ds[k].sel(time=np.datetime64(t)).transpose("latitude","longitude").values[ii,jj]))
            return [t,*vals]
        except Exception:
            if attempt==3:raise
    raise RuntimeError("unreachable")
with ThreadPoolExecutor(12) as pool:
    vals=[]
    for i,r in enumerate(pool.map(get,sorted(z.hour.unique()))):
        vals.append(r)
        if i%25==0:print("ERA5",i,len(z.hour.unique()),flush=True)
e=pd.DataFrame(vals,columns=["hour","era_u","era_v","era_t0"]);e["era_t0"]-=273.15
z=z.merge(e,on="hour",validate="m:1");z["site"]="SEECAP";z["valley"]="SEECAP";z["lat"]=center[0];z["lon"]=center[1]
z.to_csv(out/"seecap_matched.csv",index=False)
# Nominal 90 m Copernicus DEM, common tile for three valley sites.
name="Copernicus_DSM_COG_30_N47_00_E011_00_DEM"
subprocess.run(["curl","-fsSL","--retry","3",f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif","-o","dem.tif"],check=True)
with rasterio.open("dem.tif") as d:
    arr=d.read(1);inv=~d.transform
def heights(x,y):
    c,r=inv*(x,y)
    assert (r>=0).all() and (r<arr.shape[0]).all() and (c>=0).all() and (c<arr.shape[1]).all()
    return arr[r.astype(int),c.astype(int)]
def axis(lat,lon,radius):
    xy=np.arange(-radius,radius+1,90)
    X,Y=np.meshgrid(xy,xy);D=np.hypot(X,Y);sel=D<=radius
    X,Y,D=X[sel],Y[sel],D[sel]
    h=heights(lon+X/(111320*np.cos(np.radians(lat))),lat+Y/111320)
    base=np.median(h[D<=270])
    # Probability of low-lying terrain decays with height above local reference.
    w=np.exp(-np.maximum(h-base,0)/50)
    v=np.stack([X,Y],axis=1)
    cov=(v.T*w)@v/w.sum()
    eig,vec=np.linalg.eigh(cov);a=vec[:,-1]
    if a[1]<0:a=-a
    down=np.sum(v*w[:,None]*(base-h).clip(0)[:,None],axis=0)
    # Down-valley orientation: weighted mean downslope projection. No observed wind used.
    sign=np.sign(down@a)
    return a[0],a[1],eig[-1]/eig[0],sign,base
locs=pd.concat([p[["valley","lat","lon"]],z[["valley","lat","lon"]]]).drop_duplicates("valley")
axes=[]
for r in locs.itertuples():
    for rad in [1980,4950]:
        axes.append([r.valley,rad,*axis(r.lat,r.lon,rad)])
a=pd.DataFrame(axes,columns="valley radius ax ay anisotropy downhill_sign dem_base".split());a.to_csv(out/"axes.csv",index=False)
scores=[];allpred=[];coefs=[]
for clock in ["CET","UTC"]:
    x=pd.concat([p,z[z.clock==clock]],ignore_index=True)
    assert x.valley.nunique()==3 and x[["obs_u","obs_v","era_u","era_v"]].notna().all().all()
    for rad in [1980,4950]:
        v=x.merge(a[a.radius==rad],on="valley",validate="m:1")
        U=v[["era_u","era_v"]].to_numpy();O=v[["obs_u","obs_v"]].to_numpy()
        A=v[["ax","ay"]].to_numpy();along=(U*A).sum(1)[:,None]*A;cross=U-along
        v["raw_u"],v["raw_v"]=U.T
        v["axis_u"],v["axis_v"]=along.T
        channel=np.sign((U*A).sum(1))[:,None]*np.linalg.norm(U,axis=1)[:,None]*A
        v["channel_u"],v["channel_v"]=channel.T
        for valley,t in v.groupby("valley"):
            tr=v.valley!=valley;te=v.valley==valley
            # Equal weight per training valley, regardless of sample count.
            w=v.valley.map(1/v[tr].valley.value_counts()).fillna(0).to_numpy()**.5
            G=np.stack([along,cross],axis=2)
            target=(O*w[:,None])[tr].ravel()
            M=(G*w[:,None,None])[tr].reshape((-1,2))
            b=lsq_linear(M,target,bounds=(0,2)).x
            pred=np.einsum("ijk,k->ij",G[te],b)
            v.loc[t.index,"fit_u"]=pred[:,0];v.loc[t.index,"fit_v"]=pred[:,1]
            coefs.append([clock,rad,valley,*b])
        for valley,t in [("all",v),*v.groupby("valley")]:
            for m in ["raw","axis","channel","fit"]:
                u=t[m+"_u"];vv=t[m+"_v"];o=np.hypot(t.obs_u,t.obs_v);s=np.hypot(u,vv)
                valid=(o>.3)&(s>.3)
                ang=np.degrees(np.arccos(((u*t.obs_u+vv*t.obs_v)/(o*s)).clip(-1,1)))
                scores.append([clock,rad,valley,m,len(t),np.sqrt(((u-t.obs_u)**2+(vv-t.obs_v)**2).mean()),np.abs(s-o).mean(),int(valid.sum()),np.nanmedian(ang[valid]) if valid.any() else np.nan])
        v["radius"]=rad;v["clock_test"]=clock;allpred.append(v)
pd.DataFrame(scores,columns="clock radius valley model n vector_RMSE speed_MAE n_angle median_angle".split()).to_csv(out/"scores.csv",index=False)
pd.DataFrame(coefs,columns="clock radius valley along_coef cross_coef".split()).to_csv(out/"coefficients.csv",index=False)
pd.concat(allpred).to_csv(out/"predictions.csv.gz",index=False)
print(pd.read_csv(out/"scores.csv").to_string(index=False))
