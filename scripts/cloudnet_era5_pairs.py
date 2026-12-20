"""Pair observed height/time windows with same-time native ERA5 L120--137.
No inference outside model full levels, no treating missing model layers as zero.
"""
import argparse,json,pathlib,traceback
import numpy as np
import pandas as pd
import xarray as xr
from kiri.era5_physics import LEVELS,physics
from kiri.tile_query import query
from kiri.profile_features import relative_humidity_water
from scripts.era5_model_levels import URI,ALIASES
from scripts.era5_physical_field import SURFACE
from scripts.era5_station_profiles import grid_index
from scripts.era5_temporal_pilot import select_unique,NEEDED
FEATURES=["temperature_K","rh_water","cloud_fraction","lwc_g_m3","iwc_g_m3"]
def run(csv,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(csv);df["slot"]=pd.to_datetime(df.slot,utc=True)
    df=df[df.gate_supported.eq(True)&(df.valid>=.5*df.time_samples)].copy()
    if df.empty:raise ValueError("no supported Cloudnet rows")
    model=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    surf=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    glat,glon=model.latitude.values,model.longitude.values
    selected={k:select_unique(model,k) for k in NEEDED+("total_cloud_fraction",)}
    names=[k for k in ("surface_pressure","sp") if k in surf]
    if len(names)!=1 or surf[names[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("surface pressure units")
    if model[selected["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("geopotential units")
    rows=[];ledger=[]
    for t,g in df.groupby("slot"):
        row=dict(slot=str(t),rows=len(g),status="failed")
        try:
            q=g.copy().reset_index(drop=True)
            sites=q[["site","latitude","longitude"]].drop_duplicates().sort_values("site")
            if sites.site.duplicated().any():raise ValueError("moving site")
            iy,ix=grid_index(sites.latitude,sites.longitude,glat,glon)
            stamp=np.datetime64(t.tz_convert(None),"s")
            data={}
            for k,v in selected.items():
                a=model[v].sel(time=stamp,hybrid=LEVELS).transpose("hybrid","latitude","longitude").values
                data[k]=a[:,iy,ix].copy();del a
            a=surf[names[0]].sel(time=stamp,latitude=glat,longitude=glon).transpose("latitude","longitude").values
            sp=a[iy,ix].copy();del a
            p=physics(sp,*[data[k] for k in NEEDED])
            rh=relative_humidity_water(p["pressure_pa"],data["temperature_K"],data["specific_humidity_kg_kg"])
            cc=data["total_cloud_fraction"];cc=np.where((cc>=0)&(cc<=1),cc,np.nan)
            for k in FEATURES:q[k]=np.nan
            q["native_lat"]=np.nan;q["native_lon"]=np.nan
            for i,site in enumerate(sites.site):
                m=q.site==site;target=q.loc[m,"actual_height_msl_m"].to_numpy()
                h=p["height_gpm"][:,i][::-1]
                for k,v in zip(FEATURES,[data["temperature_K"],rh,cc,p["gridmean_lwc_g_m3"],p["gridmean_iwc_g_m3"]]):
                    q.loc[m,k]=query(h,v[:,i][::-1],target)
                q.loc[m,"native_lat"]=glat[iy[i]];q.loc[m,"native_lon"]=glon[ix[i]]
            q["model_support"]=q[FEATURES].notna().all(axis=1)
            rows.append(q);row.update(status="ok",supported=int(q.model_support.sum()))
        except Exception as e:row.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(row);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in row.items() if k!="traceback"}),flush=True)
    if not rows:raise RuntimeError("no actual ERA5 reference pairs")
    d=pd.concat(rows,ignore_index=True);d.to_csv(out/"pairs.csv.gz",index=False)
    report=dict(status="point_column_reference_pairs_not_global_validation",planned_slots=len(ledger),
        successful_slots=sum(r["status"]=="ok" for r in ledger),reference_rows=len(df),paired_rows=len(d),
        supported_rows=int(d.model_support.sum()),by_site={s:dict(rows=len(g),supported=int(g.model_support.sum())) for s,g in d.groupby("site")})
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if report["successful_slots"]<.8*len(ledger):raise RuntimeError("insufficient acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("csv");p.add_argument("--out",required=True);a=p.parse_args();run(a.csv,a.out)
