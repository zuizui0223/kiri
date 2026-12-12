"""Native .25-degree ERA5 collocations on exact frozen V0.8 GFS station rows.
One read per model variable and timestamp; retain only station columns."""
import argparse,json,pathlib,traceback
import numpy as np
import pandas as pd
import xarray as xr
from kiri.era5_physics import LEVELS,physics
from kiri.profile_features import feature_row,relative_humidity_water
from scripts.era5_model_levels import URI,ALIASES
from scripts.era5_physical_field import SURFACE
NEEDED=("temperature_K","specific_humidity_kg_kg","liquid_kg_kg","ice_kg_kg","geopotential_m2_s2","total_cloud_fraction")
def grid_index(lat,lon,glat,glon):
    lat=np.asarray(lat,float);lon=np.asarray(lon,float)
    iy=np.argmin(abs(lat[:,None]-glat[None,:]),axis=1)
    dx=np.abs((lon[:,None]-glon[None,:]+180)%360-180)
    ix=np.argmin(dx,axis=1)
    if np.any(abs(lat-glat[iy])>.125001) or np.any(dx[np.arange(len(ix)),ix]>.125001):raise ValueError("grid support")
    return iy,ix

def run(csv,out,shard,nshards):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(csv,dtype={"STATION":str})
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any():raise ValueError("duplicate station-slot")
    slots=sorted(d.slot.unique())[shard::nshards]
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    s=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    glat,glon=ds.latitude.values,ds.longitude.values
    if not np.allclose(abs(np.diff(glat)),.25) or not np.allclose(np.diff(glon),.25):raise ValueError("unexpected model grid")
    selected={}
    for k in NEEDED:
        names=[v for v in ALIASES[k] if v in ds and {"time","hybrid","latitude","longitude"}<=set(ds[v].dims)]
        if len(names)!=1:raise ValueError(f"model variable {k}: {names}")
        selected[k]=names[0]
    if ds[selected["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("geopotential units")
    spnames=[k for k in ("surface_pressure","sp") if k in s]
    if len(spnames)!=1 or s[spnames[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("pressure units")
    ledger=[];frames=[]
    for ts in slots:
        q=d[d.slot==ts].copy().reset_index(drop=True)
        row=dict(slot=pd.Timestamp(ts).isoformat(),rows=len(q),status="failed")
        try:
            iy,ix=grid_index(q.LATITUDE,q.LONGITUDE,glat,glon)
            stamp=np.datetime64(pd.Timestamp(ts).tz_convert(None),"s");z={}
            for k,v in selected.items():
                ar=ds[v].sel(time=stamp,hybrid=LEVELS).transpose("hybrid","latitude","longitude").values
                z[k]=ar[:,iy,ix].copy();del ar
            p=s[spnames[0]].sel(time=stamp,latitude=glat,longitude=glon).transpose("latitude","longitude").values
            sp=p[iy,ix].copy();del p
            x=physics(sp,*[z[k] for k in NEEDED[:5]])
            rh=relative_humidity_water(x["pressure_pa"],z["temperature_K"],z["specific_humidity_kg_kg"])
            cov=z["total_cloud_fraction"];cov=np.where((cov>=0)&(cov<=1),cov,np.nan)
            ev=pd.to_numeric(q.ELEVATION,errors="coerce").to_numpy();ev=np.where((ev>=-500)&(ev<=9000),ev,np.nan)
            feats=[feature_row(x["height_gpm"][:,i],z["temperature_K"][:,i],rh[:,i],x["gridmean_lwc_g_m3"][:,i],x["gridmean_iwc_g_m3"][:,i],cov[:,i],ev[i]) for i in range(len(q))]
            q=pd.concat([q,pd.DataFrame(feats)],axis=1)
            q["era5_native_lat"]=glat[iy];q["era5_native_lon"]=glon[ix]
            q["era5_profile_ok"]=x["valid_height_column"]&np.isfinite(ev)&np.isfinite(x["gridmean_lwc_g_m3"]).all(axis=0)
            frames.append(q);row.update(status="ok",profile_ok=int(q.era5_profile_ok.sum()))
        except Exception as e:row.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(row);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in row.items() if k!="traceback"}),flush=True)
    if not frames:raise RuntimeError("no actual profile collocations")
    pd.concat(frames,ignore_index=True).to_csv(out/"station_profile_pairs.csv.gz",index=False)
    summary=dict(shard=shard,nshards=nshards,planned=len(slots),success=sum(x["status"]=="ok" for x in ledger),status="native_era5_station_collocations_not_3D_truth")
    (out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
    if summary["success"]<.8*len(slots):raise RuntimeError("insufficient timestamps")
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("csv");a.add_argument("--out",required=True);a.add_argument("--shard",type=int,required=True);a.add_argument("--nshards",type=int,default=4)
    p=a.parse_args()
    if not 0<=p.shard<p.nshards:raise ValueError("invalid shard")
    run(p.csv,p.out,p.shard,p.nshards)
