"""48 frozen slots, same V0.12 native columns, extended L102--137.
Read real model levels and pressure at exact source-grid coordinates.
"""
import argparse,json,pathlib,traceback
import numpy as np
import xarray as xr
from kiri.extended_profile import LEVELS36,physics36
from scripts.era5_model_levels import URI
from scripts.era5_physical_field import SURFACE
from scripts.era5_temporal_pilot import NEEDED,select_unique
from scripts.era5_station_profiles import grid_index
def run(prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    with xr.open_dataset(prior) as old:
        old=old.load()
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    surf=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    glat,glon=ds.latitude.values,ds.longitude.values
    iy,ix=grid_index(old.lat.values,old.lon.values,glat,glon)
    if not np.allclose(glat[iy],old.lat.values) or not np.allclose((glon[ix]-old.lon.values+180)%360-180,0):raise ValueError("grid mismatch")
    selected={k:select_unique(ds,k) for k in NEEDED}
    names=[k for k in ("surface_pressure","sp") if k in surf]
    if len(names)!=1 or surf[names[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("surface pressure units")
    if ds[selected["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("geopotential units")
    ledger=[];arrays={k:[] for k in ("height_gpm","gridmean_lwc_g_m3","gridmean_iwc_g_m3","partial_lwp_g_m2","approx_model_ground_gpm")}
    for j,t in enumerate(old.time.values):
        row=dict(time_utc=str(t),status="failed")
        try:
            z={}
            for k,v in selected.items():
                a=ds[v].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                z[k]=a[:,iy,ix].copy();del a
            a=surf[names[0]].sel(time=t,latitude=glat,longitude=glon).transpose("latitude","longitude").values
            sp=a[iy,ix].copy();del a
            p=physics36(sp,*[z[k] for k in NEEDED])
            prev=old.gridmean_lwc_g_m3.values[j];cur=p["gridmean_lwc_g_m3"][-18:]
            known=np.isfinite(prev)&np.isfinite(cur)
            if not known.any() or not np.allclose(prev[known],cur[known],rtol=2e-6,atol=2e-8):
                raise ValueError("L120--137 overlap mismatch")
            if not np.array_equal(np.isfinite(prev),np.isfinite(cur)):raise ValueError("overlap support mismatch")
            row.update(status="ok",overlap_max_abs=float(np.max(abs(prev[known]-cur[known]))),
                       valid_height_columns=int(p["valid_height_column"].sum()))
        except Exception as e:
            row.update(error=repr(e),traceback=traceback.format_exc())
            p={k:np.full((len(iy),) if k in ("partial_lwp_g_m2","approx_model_ground_gpm") else (36,len(iy)),np.nan) for k in arrays}
        for k in arrays:arrays[k].append(p[k].astype("float32"))
        ledger.append(row);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in row.items() if k!="traceback"}),flush=True)
    d=xr.Dataset({k:(("time","column") if k in ("partial_lwp_g_m2","approx_model_ground_gpm") else ("time","hybrid","column"),np.stack(v)) for k,v in arrays.items()},
        coords={"time":old.time.values,"hybrid":LEVELS36,"column":old.column.values,"lat":old.lat,"lon":old.lon})
    d.attrs.update(status="actual_extended_ERA5_model_prior_not_fog_probability",native_spacing_deg=.25,
        source=URI,surface_pressure_source=SURFACE,sampling=old.attrs["sampling"],
        ground_note="hydrostatic estimate from lowest full level, surface pressure, virtual temperature")
    d.to_netcdf(out/"extended_profiles.nc",encoding={k:{"zlib":True,"complevel":3} for k in d.data_vars})
    n=sum(x["status"]=="ok" for x in ledger);report=dict(planned_slots=len(ledger),successful_slots=n,columns=len(iy),levels=36)
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if n<.8*len(ledger):raise RuntimeError("insufficient paired acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.prior,a.out)
