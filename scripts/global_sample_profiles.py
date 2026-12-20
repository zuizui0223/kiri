"""Read each ERA5 field once per selected time.
48 slots at integer-degree DEM-footprint native centers, 192 slots at
all native columns of the exact 34 V0.25 pilot tiles. Reuse four prior times.
"""
import argparse,json,pathlib,time,traceback
import numpy as np
import pandas as pd
import xarray as xr
from kiri.global_sample import SCHEDULE,MONTHLY,month_times,select_columns
from kiri.global_index import native_coords
from kiri.era5_physics import G
from kiri.extended_profile import LEVELS36
from scripts.era5_model_levels import URI
from scripts.era5_temporal_pilot import select_unique
FIELDS=("height_gpm","total_cloud_fraction")
def plan(index,snapshots,out):
    index=pathlib.Path(index);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    f=np.load(index/"global_dem_native_column_ids.npy");tiles=pd.read_csv(index/"pilot_tile_plan.csv")
    broad,pilot=select_columns(f,tiles)
    if len(tiles)!=34 or len(broad)<10000 or len(pilot)<400:raise ValueError("unexpected frozen inventory")
    np.save(out/"broad_ids.npy",broad);np.save(out/"pilot_ids.npy",pilot)
    ids=np.union1d(broad,pilot);a=[]
    for p in sorted(pathlib.Path(snapshots).glob("snapshot_*.nc")):
        with xr.open_dataset(p) as d:
            q=d.sel(column=ids)[list(FIELDS)].load().expand_dims("time");a.append(q)
    if len(a)!=4:raise ValueError("four pinned snapshots")
    d=xr.concat(a,dim="time",join="exact").sortby("time")
    if not pd.DatetimeIndex(d.time.values).equals(MONTHLY[:4]):raise ValueError("pinned time mismatch")
    d.to_netcdf(out/"prior_subset.nc",encoding={k:{"zlib":True,"complevel":3} for k in FIELDS})
    report=dict(status="frozen_global_sample_plan",footprint_native_columns=len(f),sampled_integer_degree_columns=len(broad),
       pilot_native_columns=len(pilot),union_columns=len(ids),pilot_tiles=len(tiles),broad_times=48,pilot_times=192,
       prior_subset_bytes=(out/"prior_subset.nc").stat().st_size)
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
def source_index(ds,ids):
    y,x=ds.latitude.values,ds.longitude.values
    yi=np.rint((y+90)*4).astype(int);xi=np.rint(x*4).astype(int)%1440
    if len(y)!=721 or len(x)!=1440 or len(set(yi))!=721 or len(set(xi))!=1440:raise ValueError("source shape")
    if not np.allclose(y,yi/4-90) or not np.allclose((x-xi/4+180)%360-180,0):raise ValueError("source coordinates")
    ym=np.empty(721,int);xm=np.empty(1440,int);ym[yi]=np.arange(721);xm[xi]=np.arange(1440)
    return ym[ids//1440],xm[ids%1440]
def dataset(data,times,ids,scope):
    x,y=native_coords(ids)
    d=xr.Dataset({k:(("time","hybrid","column"),np.stack(v)) for k,v in data.items()},
       coords={"time":pd.DatetimeIndex(times).values,"hybrid":LEVELS36,"column":ids,"lat":("column",y),"lon":("column",x)})
    d.attrs.update(status="sampled_native_cover_not_fog_probability",source=URI,native_support_deg=.25,
        sampling_scope=scope,vertical_support="finite monotone full levels only; no below-lowest extrapolation")
    return d
def run(planroot,month,out):
    root=pathlib.Path(planroot);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    if month not in range(1,13):raise ValueError("month")
    broad=np.load(root/"broad_ids.npy");pilot=np.load(root/"pilot_ids.npy");union=np.union1d(broad,pilot)
    with xr.open_dataset(root/"prior_subset.nc") as f:prior=f.load()
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    names={k:select_unique(ds,k) for k in ("geopotential_m2_s2","total_cloud_fraction")}
    if ds[names["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("height units")
    rows={k:[] for k in FIELDS};prows={k:[] for k in FIELDS};ledger=[]
    ts=month_times(month)
    for t in ts:
        r=dict(slot=t.isoformat(),status="failed",reused=False);start=time.perf_counter()
        ids=union if t.day==1 else pilot
        try:
            if t.to_datetime64() in prior.time.values:
                p=prior.sel(time=t.to_datetime64(),column=ids)
                h=p.height_gpm.values;c=p.total_cloud_fraction.values;r["reused"]=True
            else:
                iy,ix=source_index(ds,ids)
                a=ds[names["geopotential_m2_s2"]].sel(time=t.to_datetime64(),hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                h=(a[:,iy,ix].astype(float)/G).astype("float32");del a
                a=ds[names["total_cloud_fraction"]].sel(time=t.to_datetime64(),hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                c=a[:,iy,ix].astype("float32");del a
            ok=np.isfinite(h).all(axis=0)&(np.diff(h,axis=0)<0).all(axis=0)
            h=np.where(ok[None,:],h,np.nan);c=np.where(ok[None,:]&np.isfinite(c)&(c>=0)&(c<=1),c,np.nan)
            if ok.mean()<.95 or np.isfinite(c).mean()<.95:raise ValueError("insufficient actual field coverage")
            r.update(status="ok",columns=len(ids),valid_height_columns=int(ok.sum()),finite_cover_voxels=int(np.isfinite(c).sum()))
        except Exception as e:
            r.update(error=repr(e),traceback=traceback.format_exc())
            h=c=np.full((36,len(ids)),np.nan,dtype="float32")
        for k,v in zip(FIELDS,(h,c)):
            prows[k].append(v[:,np.searchsorted(ids,pilot)].astype("float32"))
            if t.day==1:rows[k].append(v[:,np.searchsorted(ids,broad)].astype("float32"))
        r["elapsed_s"]=time.perf_counter()-start;ledger.append(r)
        (out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    for name,data,times,ids,scope in [("broad_monthly.nc",rows,ts[:4],broad,"integer-degree samples; first day 00/06/12/18 UTC"),
        ("pilot_monthly.nc",prows,ts,pilot,"native pilot columns; 1/8/15/22 at four UTC times")]:
        d=dataset(data,times,ids,scope)
        d.to_netcdf(out/name,encoding={k:{"zlib":True,"complevel":3} for k in FIELDS})
    n=sum(x["status"]=="ok" for x in ledger)
    report=dict(status="global_sample_month",month=month,planned=len(ts),successful=n,broad_success=sum(x["status"]=="ok" for x in ledger[:4]),
       reused=sum(x["status"]=="ok" and x["reused"] for x in ledger),broad_columns=len(broad),pilot_columns=len(pilot))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if n<15 or report["broad_success"]!=4:raise RuntimeError("monthly source acquisition gate")
def merge_pilot(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(pathlib.Path(root).rglob("pilot_monthly.nc"))
    if len(paths)!=12:raise ValueError("twelve pilot months required")
    a=[]
    for p in paths:
        with xr.open_dataset(p) as d:a.append(d.load())
    d=xr.concat(a,dim="time",join="exact",coords="minimal",compat="equals").sortby("time")
    if not pd.DatetimeIndex(d.time.values).equals(SCHEDULE):raise ValueError("pilot schedule")
    d.attrs["sampling_scope"]="2024 Jan-Dec 1/8/15/22 at 00/06/12/18 UTC; 192 planned"
    d.to_netcdf(out/"pilot_2024_192.nc",encoding={k:{"zlib":True,"complevel":4} for k in FIELDS})
    print(json.dumps(dict(status="merged_pilot_native_profiles",slots=len(d.time),columns=len(d.column))))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--index");p.add_argument("--snapshots");p.add_argument("--plan");p.add_argument("--month",type=int);p.add_argument("--merge-pilot");p.add_argument("--out",required=True);a=p.parse_args()
    if a.index and a.snapshots:plan(a.index,a.snapshots,a.out)
    elif a.plan and a.month:run(a.plan,a.month,a.out)
    elif a.merge_pilot:merge_pilot(a.merge_pilot,a.out)
    else:raise ValueError("invalid arguments")
