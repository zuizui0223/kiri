"""Collocate same-grid ERA5 surface predictors on pinned profile panels.
No observed station temperature, humidity or fog used as predictors.
"""
import argparse,json,pathlib,traceback
import numpy as np
import pandas as pd
import xarray as xr
from kiri.terrain_thermo import es_water
from scripts.era5_physical_field import SURFACE
from scripts.era5_station_profiles import grid_index
from scripts.surface_thermo_benchmark import FIELDS
def run(root,out,year,*,labelled_only=True):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=sorted(pathlib.Path(root).rglob("station_profile_pairs.csv.gz"))
    if len(p)!=4:raise ValueError("four pinned profile shards required")
    d=pd.concat([pd.read_csv(x,dtype={"STATION":str}) for x in p],ignore_index=True)
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or not d.slot.dt.year.eq(year).all():raise ValueError("wrong keys/year")
    if year==2024:d=d[d.split.isin(["train","cal"])&~d.heldout_block].copy()
    # Default preserves all existing labelled workflows. Full-calendar callers
    # explicitly request weather even where observation labels are unknown.
    d=d[d.era5_profile_ok.eq(True)&(d.fog.isin([0,1]) if labelled_only else True)].copy()
    ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    selected={}
    for name,aliases in FIELDS.items():
        k=[v for v in aliases if v in ds.data_vars and set(ds[v].dims)=={"time","latitude","longitude"}]
        if len(k)!=1:raise ValueError(f"surface field {name}: {k}")
        selected[name]=k[0];units=ds[k[0]].attrs.get("units")
        if name in ("surface_t_K","surface_td_K") and units not in ("K","kelvin"):raise ValueError("temperature units")
        if name in ("u10","v10") and units not in ("m s**-1","m s-1","m/s","m s^-1"):raise ValueError("wind units")
    glat,glon=ds.latitude.values,ds.longitude.values
    if not np.allclose(abs(np.diff(glat)),.25) or not np.allclose(np.diff(glon),.25):raise ValueError("native spacing")
    rows=[];ledger=[]
    for ts,g in d.groupby("slot"):
        q=g.copy();r=dict(slot=ts.isoformat(),rows=len(q),status="failed")
        try:
            iy,ix=grid_index(q.LATITUDE,q.LONGITUDE,glat,glon)
            if np.any(abs(glat[iy]-q.era5_native_lat)>1e-6) or np.any(abs((glon[ix]-q.era5_native_lon+180)%360-180)>1e-6):raise ValueError("native mismatch")
            t=np.datetime64(ts.tz_convert(None),"s")
            for name,k in selected.items():
                a=ds[k].sel(time=t).transpose("latitude","longitude").values
                q[name]=a[iy,ix];del a
            q["surface_depression_K"]=q.surface_t_K-q.surface_td_K
            q["surface_rh_water"]=es_water(q.surface_td_K)/es_water(q.surface_t_K)
            q["wind10_ms"]=np.hypot(q.u10,q.v10)
            q["stability_proxy_K"]=q.era5_lowest_temperature_K-q.surface_t_K
            q["height_offset_m"]=2-q.era5_lowest_height_offset_m
            hour=(ts.hour+q.LONGITUDE/15)%24
            q["solar_hour_sin"]=np.sin(2*np.pi*hour/24);q["solar_hour_cos"]=np.cos(2*np.pi*hour/24)
            q["direct_profile"]=q.era5_lwc_at_2m.notna()
            rows.append(q);r.update(status="ok")
        except Exception as e:r.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    if not rows:raise RuntimeError("no surface pairs")
    q=pd.concat(rows,ignore_index=True);q.to_csv(out/"surface_route_pairs.csv.gz",index=False)
    summary=dict(year=year,input_rows=len(d),paired_rows=len(q),planned_slots=len(ledger),successful_slots=sum(x["status"]=="ok" for x in ledger),fog=int((q.fog==1).sum()))
    (out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
    if len(q)<.8*len(d):raise RuntimeError("insufficient row coverage")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--profiles",required=True);p.add_argument("--out",required=True);p.add_argument("--year",type=int,choices=[2023,2024],required=True);a=p.parse_args();run(a.profiles,a.out,a.year)
