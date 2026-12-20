"""New panel at L102--137. Same model and full-level interpolation; no below-ground extrapolation."""
import argparse,json,pathlib,traceback
import numpy as np
import pandas as pd
import xarray as xr
from kiri.extended_profile import LEVELS36,A36,B36,physics36
from kiri.tile_query import query
from kiri.profile_features import relative_humidity_water
from scripts.era5_model_levels import URI
from scripts.era5_physical_field import SURFACE
from scripts.era5_station_profiles import grid_index
from scripts.era5_temporal_pilot import select_unique,NEEDED
FEATURES=["temperature_K","rh_water","cloud_fraction","lwc_g_m3","iwc_g_m3"]
def run(root,out,shard,nshards,year=2023):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(pathlib.Path(root).rglob("vertical_reference.csv.gz"))
    if len(paths)!=4:raise ValueError("four reference shards expected")
    df=pd.concat([pd.read_csv(x) for x in paths],ignore_index=True);df["slot"]=pd.to_datetime(df.slot,utc=True)
    if df.duplicated(["site","slot","requested_agl_m"]).any() or not df.slot.dt.year.eq(year).all():raise ValueError("panel keys")
    df=df[df.gate_supported.eq(True)&((df.valid>=.5*df.time_samples)|(df.strict_valid>=.5*df.time_samples))].copy()
    slots=sorted(df.slot.unique())[shard::nshards];df=df[df.slot.isin(slots)]
    if df.empty:raise ValueError("empty supported reference shard")
    model=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"});surf=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    glat,glon=model.latitude.values,model.longitude.values
    selected={k:select_unique(model,k) for k in NEEDED+("total_cloud_fraction",)}
    spname=[k for k in ("surface_pressure","sp") if k in surf]
    if len(spname)!=1 or surf[spname[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("pressure units")
    if model[selected["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("height units")
    rows=[];ledger=[]
    for t,g in df.groupby("slot"):
        r=dict(slot=str(t),rows=len(g),status="failed")
        try:
            q=g.copy().reset_index(drop=True);sites=q[["site","latitude","longitude"]].drop_duplicates().sort_values("site")
            if sites.site.duplicated().any():raise ValueError("moving site")
            iy,ix=grid_index(sites.latitude,sites.longitude,glat,glon);stamp=np.datetime64(t.tz_convert(None),"s")
            d={}
            for k,v in selected.items():
                a=model[v].sel(time=stamp,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                d[k]=a[:,iy,ix].copy();del a
            a=surf[spname[0]].sel(time=stamp,latitude=glat,longitude=glon).transpose("latitude","longitude").values
            sp=a[iy,ix].copy();del a
            p=physics36(sp,*[d[k] for k in NEEDED])
            half=A36[:,None]+B36[:,None]*sp[None,:];pressure=(half[:-1]+half[1:])/2
            rh=relative_humidity_water(pressure,d["temperature_K"],d["specific_humidity_kg_kg"])
            cc=d["total_cloud_fraction"];cc=np.where((cc>=0)&(cc<=1),cc,np.nan)
            for k in FEATURES:q[k]=np.nan
            q["old18_support"]=False;q["native_lat"]=np.nan;q["native_lon"]=np.nan
            for i,site in enumerate(sites.site):
                m=q.site==site;target=q.loc[m,"actual_height_msl_m"].to_numpy()
                h=p["height_gpm"][:,i][::-1]
                vs=[d["temperature_K"],rh,cc,p["gridmean_lwc_g_m3"],p["gridmean_iwc_g_m3"]]
                for k,v in zip(FEATURES,vs):q.loc[m,k]=query(h,v[:,i][::-1],target,max_gap=250)
                old=np.stack([query(h[:18],v[-18:,i][::-1],target,max_gap=250) for v in vs])
                q.loc[m,"old18_support"]=np.isfinite(old).all(axis=0)
                q.loc[m,"native_lat"]=glat[iy[i]];q.loc[m,"native_lon"]=glon[ix[i]]
            q["model_support"]=q[FEATURES].notna().all(axis=1)
            rows.append(q);r.update(status="ok",supported=int(q.model_support.sum()),old18_supported=int(q.old18_support.sum()))
        except Exception as e:r.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    if not rows:raise RuntimeError("no model pairs")
    d=pd.concat(rows,ignore_index=True);d.to_csv(out/"pairs.csv.gz",index=False)
    report=dict(status="extended_vertical_reference_pairs",shard=shard,planned_slots=len(ledger),successful_slots=sum(x["status"]=="ok" for x in ledger),
        reference_rows=len(df),paired_rows=len(d),supported_rows=int(d.model_support.sum()),old18_supported_rows=int(d.old18_support.sum()))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if report["successful_slots"]<.8*len(ledger):raise RuntimeError("insufficient model acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);p.add_argument("--shard",type=int,required=True);p.add_argument("--nshards",type=int,default=4);p.add_argument("--year",type=int,default=2023);a=p.parse_args();run(a.root,a.out,a.shard,a.nshards,a.year)
