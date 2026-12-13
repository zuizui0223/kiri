"""Actual ERA5 2m surface diagnostics on pinned 2023 temperature/dewpoint pairs.
No fitted correction; comparison and regime audit only."""
import argparse,json,pathlib,traceback
import numpy as np
import pandas as pd
import xarray as xr
from kiri.terrain_thermo import es_water
from scripts.era5_physical_field import SURFACE
from scripts.era5_station_profiles import grid_index
from scripts.terrain_thermo_reference import score
FIELDS={"surface_t_K":("2m_temperature","t2m"),"surface_td_K":("2m_dewpoint_temperature","d2m"),
        "u10":("10m_u_component_of_wind","u10"),"v10":("10m_v_component_of_wind","v10")}
def run(csv,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    q=pd.read_csv(csv,dtype={"STATION":str});q["slot"]=pd.to_datetime(q.slot,utc=True,errors="raise")
    if q.duplicated(["STATION","slot"]).any() or not q.slot.dt.year.eq(2023).all():raise ValueError("wrong panel")
    ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    selected={}
    for name,aliases in FIELDS.items():
        k=[v for v in aliases if v in ds.data_vars and set(ds[v].dims)=={"time","latitude","longitude"}]
        if len(k)!=1:raise ValueError(f"surface field {name}: {k}")
        selected[name]=k[0]
        units=ds[k[0]].attrs.get("units")
        if name in ("surface_t_K","surface_td_K") and units not in ("K","kelvin"):raise ValueError(f"temperature units {units}")
        if name in ("u10","v10") and units not in ("m s**-1","m s-1","m/s","m s^-1"):raise ValueError(f"wind units {units}")
    glat,glon=ds.latitude.values,ds.longitude.values
    if not np.allclose(abs(np.diff(glat)),.25) or not np.allclose(np.diff(glon),.25):raise ValueError("grid spacing")
    rows=[];ledger=[]
    for ts,g in q.groupby("slot"):
        d=g.copy();r=dict(slot=ts.isoformat(),rows=len(d),status="failed")
        try:
            iy,ix=grid_index(d.LATITUDE,d.LONGITUDE,glat,glon)
            t=np.datetime64(ts.tz_convert(None),"s")
            for name,k in selected.items():
                a=ds[k].sel(time=t).transpose("latitude","longitude").values
                d[name]=a[iy,ix];del a
            d["surface_depression_K"]=d.surface_t_K-d.surface_td_K
            d["surface_rh_water"]=es_water(d.surface_td_K)/es_water(d.surface_t_K)
            d["wind10_ms"]=np.hypot(d.u10,d.v10)
            d["lowest_minus_surface_K"]=d.era5_lowest_temperature_K-d.surface_t_K
            d["surface_native_lat"]=glat[iy];d["surface_native_lon"]=glon[ix]
            if np.any(abs(d.surface_native_lat-d.era5_native_lat)>1e-6) or np.any(abs((d.surface_native_lon-d.era5_native_lon+180)%360-180)>1e-6):raise ValueError("native-grid mismatch")
            rows.append(d);r.update(status="ok",finite_surface=int(d.surface_t_K.notna().sum()))
        except Exception as e:r.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    if not rows:raise RuntimeError("no actual surface matches")
    d=pd.concat(rows,ignore_index=True)
    names=("raw","lapse_const_rh","lapse_dewpoint","lapse_mixing_ratio","surface")
    keys=("t_K","td_K","depression_K","rh_water")
    d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=[f"{m}_{k}" for m in names for k in keys]+["wind10_ms","lowest_minus_surface_K"])
    night=(d.local_solar_hour<6)|(d.local_solar_hour>=18)
    below=d.dz_m.lt(-30);above=d.dz_m.gt(30)
    groups={"all":np.ones(len(d),bool),"below_lowest_center":below,"above_lowest_center":above,
        "high_elevation":d.ELEVATION.ge(500),"night":night,
        "below_center_night_calm":below&night&d.wind10_ms.lt(2),
        "below_center_night_windy":below&night&d.wind10_ms.ge(2),
        "below_center_stable_proxy":below&d.lowest_minus_surface_K.gt(.5),
        "below_center_other_proxy":below&d.lowest_minus_surface_K.le(.5)}
    report=dict(status="external_surface_thermodynamics_diagnostic_not_fog_model",input_rows=len(q),paired_rows=len(d),
        planned_slots=len(ledger),successful_slots=sum(x["status"]=="ok" for x in ledger),groups={},
        note="10m wind and lowest-center minus 2m model temperature are coarse regime proxies, not resolved valley drainage or measured stability")
    for group,m in groups.items():
        s=d.loc[m];report["groups"][group]=dict(n=len(s),sites=int(s.STATION.nunique()),fog=int((s.fog==1).sum()),
          models={name:{k:score(s["obs_"+k].to_numpy(),s[name+"_"+k].to_numpy()) for k in keys} for name in names})
    d.to_csv(out/"surface_pairs.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
    if len(d)<.8*len(q):raise RuntimeError("insufficient paired coverage")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("csv");p.add_argument("--out",required=True);a=p.parse_args();run(a.csv,a.out)
