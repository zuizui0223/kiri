"""Seven-year sampled model-only profile pilot, same 150 native columns.
Four predeclared days/year, four UTC times/day. Not climate normals.
Reuse exact 2024 subset from V0.13 where available.
"""
import argparse,json,pathlib,traceback
import numpy as np
import xarray as xr
from kiri.extended_profile import LEVELS36,physics36
from scripts.era5_model_levels import URI
from scripts.era5_physical_field import SURFACE
from scripts.era5_temporal_pilot import NEEDED,select_unique
from scripts.era5_station_profiles import grid_index
SCHEDULE=np.array([np.datetime64(f"{y}-{m:02d}-01T{h:02d}:00:00","ns")
    for y in range(2019,2026) for m in (1,4,7,10) for h in (0,6,12,18)])
FIELDS=("height_gpm","gridmean_lwc_g_m3","gridmean_iwc_g_m3","approx_model_ground_gpm","total_cloud_fraction")
def run(prior,out,shard,nshards):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    if not 0<=shard<nshards:raise ValueError("invalid shard")
    with xr.open_dataset(prior) as f:old=f.load()
    if not np.array_equal(old.hybrid.values,LEVELS36):raise ValueError("unexpected prior levels")
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    surf=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    lat,lon=ds.latitude.values,ds.longitude.values
    iy,ix=grid_index(old.lat.values,old.lon.values,lat,lon)
    if not np.allclose(lat[iy],old.lat.values) or not np.allclose((lon[ix]-old.lon.values+180)%360-180,0):raise ValueError("native grid mismatch")
    selected={k:select_unique(ds,k) for k in NEEDED+("total_cloud_fraction",)}
    names=[k for k in ("surface_pressure","sp") if k in surf]
    if len(names)!=1 or surf[names[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("surface pressure units")
    if ds[selected["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("height units")
    ts=SCHEDULE[shard::nshards];ledger=[];arrays={k:[] for k in FIELDS}
    for t in ts:
        r=dict(time_utc=str(t),status="failed",reused_2024=False)
        try:
            a=ds[selected["total_cloud_fraction"]].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
            cc=a[:,iy,ix].copy();del a
            cc=np.where((cc>=0)&(cc<=1),cc,np.nan)
            if t in old.time.values:
                p={k:old[k].sel(time=t).values for k in FIELDS if k!="total_cloud_fraction"}
                if not np.isfinite(p["gridmean_lwc_g_m3"]).any():raise ValueError("pinned prior unavailable")
                r["reused_2024"]=True
            else:
                z={}
                for k in NEEDED:
                    a=ds[selected[k]].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                    z[k]=a[:,iy,ix].copy();del a
                a=surf[names[0]].sel(time=t,latitude=lat,longitude=lon).transpose("latitude","longitude").values
                sp=a[iy,ix].copy();del a
                p=physics36(sp,*[z[k] for k in NEEDED])
            p["total_cloud_fraction"]=cc
            if not np.isfinite(cc).any() or not np.isfinite(p["gridmean_lwc_g_m3"]).any():raise ValueError("no actual values")
            r.update(status="ok",columns_with_ground=int(np.isfinite(p["approx_model_ground_gpm"]).sum()))
        except Exception as e:
            r.update(error=repr(e),traceback=traceback.format_exc())
            p={k:np.full((len(iy),) if k=="approx_model_ground_gpm" else (36,len(iy)),np.nan) for k in FIELDS}
        for k in FIELDS:arrays[k].append(p[k].astype("float32"))
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    x=xr.Dataset({k:(("time","column") if k=="approx_model_ground_gpm" else ("time","hybrid","column"),np.stack(v)) for k,v in arrays.items()},
        coords={"time":ts,"hybrid":LEVELS36,"column":old.column.values,"lat":old.lat,"lon":old.lon})
    x.attrs.update(status="sampled_2019_2025_native_model_profiles_not_fog_probability",native_spacing_deg=.25,
        sampling="2019-2025; Jan/Apr/Jul/Oct 1st; 00/06/12/18 UTC; 112 planned slots",source=URI,
        surface_pressure_source=SURFACE,pinned_2024_run="48955033839")
    x.to_netcdf(out/"multiyear_profiles.nc",encoding={k:{"zlib":True,"complevel":3} for k in x.data_vars})
    n=sum(r["status"]=="ok" for r in ledger)
    report=dict(status="multiyear_profile_shard",shard=shard,planned=len(ts),successful=n,reused_2024=sum(r["status"]=="ok" and r["reused_2024"] for r in ledger),native_columns=len(iy))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if n<.8*len(ts):raise RuntimeError("insufficient planned-slot acquisition")
def merge(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=sorted(pathlib.Path(root).rglob("multiyear_profiles.nc"))
    if len(p)!=4:raise ValueError("four shards required")
    frames=[]
    for path in p:
        with xr.open_dataset(path) as d:frames.append(d.load())
    d=xr.concat(frames,dim="time",join="exact",coords="minimal",compat="equals").sortby("time")
    if not np.array_equal(d.time.values,SCHEDULE):raise ValueError("incomplete or duplicate schedule")
    ok=np.isfinite(d.gridmean_lwc_g_m3.values).any(axis=(1,2))&np.isfinite(d.total_cloud_fraction.values).any(axis=(1,2))
    years=d.time.dt.year.values
    report=dict(status="multiyear_sampled_profiles",planned=len(ok),successful=int(ok.sum()),
        by_year={str(y):int(ok[years==y].sum()) for y in range(2019,2026)},columns=d.sizes["column"])
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if any(v<13 for v in report["by_year"].values()):raise RuntimeError("at least 13 of 16 slots required in each year")
    d.to_netcdf(out/"profiles_2019_2025_sampled.nc",encoding={k:{"zlib":True,"complevel":3} for k in d.data_vars})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior");p.add_argument("--merge-root");p.add_argument("--out",required=True);p.add_argument("--shard",type=int,default=0);p.add_argument("--nshards",type=int,default=4);a=p.parse_args()
    if a.merge_root:merge(a.merge_root,a.out)
    elif a.prior:run(a.prior,a.out,a.shard,a.nshards)
    else:raise ValueError("provide prior or merge root")
