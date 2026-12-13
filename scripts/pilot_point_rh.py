"""V0.62: supplement pinned V0.20 actual profiles with exact co-time RH."""
import argparse,json,pathlib,traceback
import numpy as np
import xarray as xr
from kiri.extended_profile import LEVELS36,A36,B36
from kiri.era5_physics import G,RD
from kiri.profile_features import relative_humidity_water
from scripts.multiyear_pilot_profiles import SCHEDULE
from scripts.era5_model_levels import URI
from scripts.era5_physical_field import SURFACE
from scripts.era5_temporal_pilot import select_unique
from scripts.era5_station_profiles import grid_index

def acquire(prior,out,shard):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    with xr.open_dataset(prior) as f:d=f.load()
    if d.sizes["column"]!=150 or not np.array_equal(d.hybrid.values,LEVELS36) or not np.array_equal(d.time.values,SCHEDULE):raise ValueError("wrong V0.20 source")
    model=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    surf=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    lat,lon=model.latitude.values,model.longitude.values
    iy,ix=grid_index(d.lat.values,d.lon.values,lat,lon)
    if not np.allclose(lat[iy],d.lat.values) or not np.allclose((lon[ix]-d.lon.values+180)%360-180,0):raise ValueError("source grid")
    tn=select_unique(model,"temperature_K");qn=select_unique(model,"specific_humidity_kg_kg")
    spnames=[k for k in ("surface_pressure","sp") if k in surf]
    if len(spnames)!=1 or surf[spnames[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("pressure units")
    ts=SCHEDULE[shard::4];arr=[];ledger=[]
    for t in ts:
        r=dict(slot=str(t),status="failed")
        try:
            a=model[tn].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
            temp=a[:,iy,ix].astype(float);del a
            a=model[qn].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
            q=a[:,iy,ix].astype(float);del a
            a=surf[spnames[0]].sel(time=t,latitude=lat,longitude=lon).transpose("latitude","longitude").values
            sp=a[iy,ix].astype(float);del a
            ph=A36[:,None]+B36[:,None]*sp[None,:];p=(ph[1:]+ph[:-1])/2
            rh=relative_humidity_water(p,temp,q)
            old=d.sel(time=t);h=old.height_gpm.values.astype(float)
            g=old.approx_model_ground_gpm.values.astype(float)
            ground=h[-1]-RD*temp[-1]*(1+.6077*q[-1])/G*np.log(sp/p[-1])
            valid=np.isfinite(g)
            if not valid.any() or not np.allclose(ground[valid],g[valid],rtol=0,atol=.02):raise ValueError("archived model ground replay")
            rh=np.where(valid[None,:]&np.isfinite(h),rh,np.nan)
            if not np.isfinite(rh).any():raise ValueError("no RH")
            r.update(status="ok",finite=int(np.isfinite(rh).sum()),ground_max_error_m=float(np.max(abs(ground[valid]-g[valid]))))
        except Exception as e:
            r.update(error=repr(e),traceback=traceback.format_exc());rh=np.full((36,150),np.nan)
        arr.append(rh.astype("float32"));ledger.append(r)
        (out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    z=xr.Dataset({"relative_humidity_water":(("time","hybrid","column"),np.stack(arr))},coords={"time":ts,"hybrid":d.hybrid,"column":d.column,"lat":d.lat,"lon":d.lon})
    z.attrs.update(status="actual_RH_for_pinned_multiyear_ERA5_profiles",source=URI,surface_pressure_source=SURFACE)
    z.to_netcdf(out/"rh.nc",encoding={"relative_humidity_water":{"zlib":True,"complevel":4}})
    n=sum(r["status"]=="ok" for r in ledger)
    print(json.dumps(dict(status="pilot_RH_shard",shard=shard,planned=len(ts),success=n)))
    if n<.9*len(ts):raise RuntimeError("RH retrieval gate")

def merge(prior,root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(pathlib.Path(root).rglob("rh.nc"))
    if len(paths)!=4:raise ValueError("four shards")
    a=[]
    for p in paths:
        with xr.open_dataset(p) as d:a.append(d.load())
    rh=xr.concat(a,dim="time",join="exact",coords="minimal",compat="equals").sortby("time")
    with xr.open_dataset(prior) as f:d=f.load()
    if not np.array_equal(rh.time.values,SCHEDULE) or not np.array_equal(d.time.values,SCHEDULE):raise ValueError("calendar")
    z=xr.merge([d,rh],join="exact",compat="equals")
    z.attrs.update(status="actual_36_level_profile_point_score_pilot",source_run="48969199148")
    z.to_netcdf(out/"profiles_with_rh.nc",encoding={k:{"zlib":True,"complevel":4} for k in z.data_vars})
    print(json.dumps(dict(status="pilot_point_profiles",slots=len(z.time),columns=len(z.column),valid_rh_slots=int(np.isfinite(z.relative_humidity_water.values).any(axis=(1,2)).sum()))))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("acquire");b=sub.add_parser("merge")
    for x in (a,b):
        x.add_argument("--prior",required=True);x.add_argument("--out",required=True)
    a.add_argument("--shard",type=int,required=True);b.add_argument("--root",required=True)
    q=vars(p.parse_args());m=q.pop("mode");globals()[m](**q)
