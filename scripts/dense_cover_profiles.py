"""Fetch only fields required by frozen cover-only candidate.
Direct full-level geometry, no extension below lowest center.
Reuse prior 2024 values and match source grid. No all-weather probability.
"""
import argparse,json,pathlib,time,traceback
import numpy as np
import pandas as pd
import xarray as xr
from kiri.dense_schedule import SCHEDULE,PERIODS
from kiri.era5_physics import G
from kiri.extended_profile import LEVELS36
from scripts.era5_model_levels import URI
from scripts.era5_temporal_pilot import select_unique
from scripts.era5_station_profiles import grid_index
N_SHARDS=8
FIELDS=("height_gpm","total_cloud_fraction")
def run(prior,out,shard):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    if not 0<=shard<N_SHARDS:raise ValueError("shard")
    with xr.open_dataset(prior) as f:old=f.load()
    if old.sizes["column"]!=150 or not np.array_equal(old.hybrid.values,LEVELS36):raise ValueError("wrong prior")
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    lat,lon=ds.latitude.values,ds.longitude.values
    iy,ix=grid_index(old.lat.values,old.lon.values,lat,lon)
    if not np.allclose(lat[iy],old.lat.values) or not np.allclose((lon[ix]-old.lon.values+180)%360-180,0):raise ValueError("native grid mismatch")
    cc=select_unique(ds,"total_cloud_fraction");geo=select_unique(ds,"geopotential_m2_s2")
    if ds[geo].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("geopotential units")
    oldtimes=pd.DatetimeIndex(old.time.values)
    ts=SCHEDULE[shard::N_SHARDS];rows={k:[] for k in FIELDS};ledger=[]
    for t in ts:
        stamp=t.to_datetime64();start=time.perf_counter();r=dict(time_utc=t.isoformat(),status="failed",reused=False)
        try:
            if t in oldtimes:
                h=old.height_gpm.sel(time=stamp).values
                c=old.total_cloud_fraction.sel(time=stamp).values
                # Match V0.23's explicit model-ground guard at reused times.
                g=old.approx_model_ground_gpm.sel(time=stamp).values
                ok=np.isfinite(g)&np.isfinite(h).all(axis=0)&(g<h[-1])&(np.diff(h,axis=0)<0).all(axis=0)
                r["reused"]=True
            else:
                a=ds[geo].sel(time=stamp,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                h=(a[:,iy,ix].astype(float)/G).astype("float32");del a
                a=ds[cc].sel(time=stamp,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                c=a[:,iy,ix].copy();del a
                ok=np.isfinite(h).all(axis=0)&(np.diff(h,axis=0)<0).all(axis=0)
            h=np.where(ok[None,:],h,np.nan)
            c=np.where(ok[None,:]&np.isfinite(c)&(c>=0)&(c<=1),c,np.nan)
            if not np.isfinite(c).any():raise ValueError("no direct cloud fraction")
            r.update(status="ok",valid_height_columns=int(ok.sum()),finite_cover_voxels=int(np.isfinite(c).sum()))
        except Exception as e:
            r.update(error=repr(e),traceback=traceback.format_exc())
            h=c=np.full((len(LEVELS36),len(iy)),np.nan)
        rows["height_gpm"].append(h.astype("float32"));rows["total_cloud_fraction"].append(c.astype("float32"))
        r["elapsed_s"]=time.perf_counter()-start
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2))
        print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    d=xr.Dataset({k:(("time","hybrid","column"),np.stack(v)) for k,v in rows.items()},
       coords={"time":ts.values,"hybrid":LEVELS36,"column":old.column.values,"lat":old.lat,"lon":old.lon})
    d.attrs.update(status="dense_sampled_cover_profiles_not_fog_probability",source=URI,native_support_deg=.25,
      sampling="2024; 1/8/15/22 every month at 00/06/12/18 UTC; plus Jun 1-7 hourly; union 356",
      vertical_support="direct between finite monotone full levels; no inferred below-lowest-layer data; model ground guard at pinned slots only",
      source_reused_run="48969199148")
    d.to_netcdf(out/"dense_cover_profiles.nc",encoding={k:{"zlib":True,"complevel":3} for k in d.data_vars})
    n=sum(x["status"]=="ok" for x in ledger)
    report=dict(status="dense_cover_shard",shard=shard,planned=len(ts),successful=n,reused=sum(x["status"]=="ok" and x["reused"] for x in ledger),
                elapsed_s=sum(x["elapsed_s"] for x in ledger))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if n<.9*len(ts):raise RuntimeError("insufficient shard acquisition")
def merge(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=sorted(pathlib.Path(root).rglob("dense_cover_profiles.nc"))
    if len(p)!=N_SHARDS:raise ValueError("eight shards required")
    a=[]
    for f in p:
        with xr.open_dataset(f) as d:a.append(d.load())
    d=xr.concat(a,dim="time",join="exact",coords="minimal",compat="equals").sortby("time")
    if not pd.DatetimeIndex(d.time.values).equals(SCHEDULE):raise ValueError("schedule mismatch")
    ok=np.isfinite(d.total_cloud_fraction.values).any(axis=(1,2))
    by={k:{"planned":len(ts),"acquired":int(ok[SCHEDULE.isin(ts)].sum())} for k,ts in PERIODS.items()}
    report=dict(status="dense_cover_profiles_merged",planned=len(ok),successful=int(ok.sum()),periods=by)
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if any(v["acquired"]<.9*v["planned"] for v in by.values()):raise RuntimeError("insufficient period acquisition")
    d.to_netcdf(out/"dense_cover_2024.nc",encoding={k:{"zlib":True,"complevel":4} for k in d.data_vars})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior");p.add_argument("--merge-root");p.add_argument("--shard",type=int);p.add_argument("--out",required=True);a=p.parse_args()
    if a.merge_root:merge(a.merge_root,a.out)
    elif a.prior and a.shard is not None:run(a.prior,a.out,a.shard)
    else:raise ValueError("provide prior and shard or merge root")
