"""Extract the same 48 frozen slots at native .25-degree model support for all six tiles.
One read per field/time; retain only the requested atmospheric columns.
"""
import argparse,json,pathlib,traceback
import numpy as np
import xarray as xr
from kiri.era5_physics import LEVELS,physics
from scripts.era5_model_levels import URI,ALIASES
from scripts.era5_physical_field import SURFACE
from scripts.era5_station_profiles import grid_index
from scripts.era5_temporal_pilot import SCHEDULE,NEEDED,select_unique
def run(config,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    tiles=json.loads(pathlib.Path(config).read_text())
    coords=[]
    for tile in tiles:
        w,s=tile["west"],tile["south"]
        coords.extend((float(y),float(x)) for y in np.arange(s,s+1.001,.25) for x in np.arange(w,w+1.001,.25))
    xy=np.array(sorted(set(coords)),float);lat,lon=xy.T
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    surf=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    glat,glon=ds.latitude.values,ds.longitude.values
    if not np.allclose(abs(np.diff(glat)),.25) or not np.allclose(np.diff(glon),.25):raise ValueError("unexpected native grid")
    iy,ix=grid_index(lat,lon,glat,glon)
    if not np.allclose(glat[iy],lat) or not np.allclose((glon[ix]-lon+180)%360-180,0):raise ValueError("nonexact column match")
    selected={k:select_unique(ds,k) for k in NEEDED}
    spnames=[k for k in ("surface_pressure","sp") if k in surf]
    if len(spnames)!=1 or surf[spnames[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("pressure units")
    if ds[selected["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("geopotential units")
    ledger=[];arrays={k:[] for k in ("height_gpm","gridmean_lwc_g_m3","gridmean_iwc_g_m3","partial_lwp_g_m2")}
    for t in SCHEDULE:
        row=dict(time_utc=str(t),status="failed")
        try:
            z={}
            for k,v in selected.items():
                a=ds[v].sel(time=t,hybrid=LEVELS).transpose("hybrid","latitude","longitude").values
                z[k]=a[:,iy,ix].copy();del a
            a=surf[spnames[0]].sel(time=t,latitude=glat,longitude=glon).transpose("latitude","longitude").values
            sp=a[iy,ix].copy();del a
            p=physics(sp,*[z[k] for k in NEEDED])
            if not np.isfinite(p["gridmean_lwc_g_m3"]).any():raise ValueError("no liquid values")
            row.update(status="ok",valid_height_columns=int(p["valid_height_column"].sum()))
        except Exception as e:
            row.update(error=repr(e),traceback=traceback.format_exc())
            p={k:np.full((len(xy),) if k=="partial_lwp_g_m2" else (len(LEVELS),len(xy)),np.nan) for k in arrays}
        for k in arrays:arrays[k].append(p[k].astype("float32"))
        ledger.append(row);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in row.items() if k!="traceback"}),flush=True)
    d=xr.Dataset({k:(("time","column") if k=="partial_lwp_g_m2" else ("time","hybrid","column"),np.stack(v)) for k,v in arrays.items()},
        coords={"time":np.array(SCHEDULE),"hybrid":LEVELS,"column":np.arange(len(xy)),
        "lat":("column",lat),"lon":("column",lon)})
    d.attrs.update(status="actual_native_ERA5_model_prior_not_fog_probability",native_spacing_deg=.25,
      source=URI,surface_pressure_source=SURFACE,sampling="first day of every month 2024; 00/06/12/18 UTC")
    d.to_netcdf(out/"native_pilot_profiles.nc",encoding={k:{"zlib":True,"complevel":3} for k in d.data_vars})
    n=sum(x["status"]=="ok" for x in ledger)
    report=dict(planned_slots=len(SCHEDULE),successful_slots=n,native_columns=len(xy),tiles=len(tiles))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if n<.8*len(SCHEDULE):raise RuntimeError("insufficient acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.config,a.out)
