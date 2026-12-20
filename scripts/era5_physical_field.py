"""Process frozen V0.8 ERA5 artifact into actual physical 3-D model priors.
Read surface pressure from the same ARCO ERA5 grid and timestamp. Never mix GFS.
"""
import argparse,json,pathlib
import numpy as np
import xarray as xr
from kiri.era5_physics import LEVELS,physics,fixed_height
SURFACE="gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
TARGET=np.arange(0.,3001.,50.)
def extract_surface(source,name,d,time):
    v=source[name]
    if "time" in v.dims:v=v.sel(time=time)
    if set(v.dims)!={"latitude","longitude"}:raise ValueError(f"not surface grid: {name} {v.dims}")
    return v.sel(latitude=d.lat.values,longitude=d.lon.values).transpose("latitude","longitude").values
def run(inp,out):
    inp=pathlib.Path(inp);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    manifest={"source":SURFACE,"variables":list(s.data_vars),"status":"surface_inventory"}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    names=[x for x in ("surface_pressure","sp") if x in s]
    if len(names)!=1:raise ValueError(f"missing/ambiguous pressure {names}")
    spname=names[0]
    if s[spname].attrs.get("units") not in ("Pa","pa"):raise ValueError("unverified pressure units")
    reports={}
    for region in ("global","sado"):
        with xr.open_dataset(inp/(region+"_era5_model_levels.nc")) as d:
            if not np.array_equal(d.hybrid.values,LEVELS):raise ValueError("unexpected hybrid levels")
            time=np.datetime64(d.attrs["valid_utc"])
            if d.geopotential_m2_s2.attrs.get("source_units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("geopotential units")
            sp=extract_surface(s,spname,d,time)
            args=[d[k].transpose("hybrid","lat","lon").values for k in
                  ("temperature_K","specific_humidity_kg_kg","liquid_kg_kg","ice_kg_kg","geopotential_m2_s2")]
            x=physics(sp,*args)
            h=x["height_gpm"];lc=x["gridmean_lwc_g_m3"];ic=x["gridmean_iwc_g_m3"]
            c=d.total_cloud_fraction.values
            z=xr.Dataset(coords={"hybrid":d.hybrid.values,"lat":d.lat.values,"lon":d.lon.values})
            for k in ("height_gpm","pressure_pa","gridmean_lwc_g_m3","gridmean_iwc_g_m3"):
                z[k]=(("hybrid","lat","lon"),x[k].astype("float32"))
            for k in ("partial_lwp_g_m2","partial_iwp_g_m2","valid_height_column"):
                z[k]=(("lat","lon"),x[k].astype("float32"))
            z["total_cloud_fraction"]=(("hybrid","lat","lon"),c.astype("float32"))
            z["surface_pressure_pa"]=(("lat","lon"),sp.astype("float32"))
            z.attrs.update(status="real_ERA5_physical_model_prior_not_calibrated_fog",
                valid_utc=str(time),native_spacing_deg=.25,source=d.attrs["source"],surface_source=SURFACE,
                height_datum="geopotential height, not exact geometric/orthometric altitude",
                lwp_note="partial column model levels 120-137 only; grid-mean not fog deposition")
            enc={k:{"zlib":True,"complevel":3} for k in z.data_vars}
            z.to_netcdf(out/(region+"_physical.nc"),encoding=enc)
            fixed=xr.Dataset(coords={"height_gpm":TARGET,"lat":d.lat.values,"lon":d.lon.values})
            for k,v in (("gridmean_lwc_g_m3",lc),("gridmean_iwc_g_m3",ic),("total_cloud_fraction",c)):
                fixed[k]=(("height_gpm","lat","lon"),fixed_height(h,v,TARGET))
            fixed.attrs.update(z.attrs);fixed.attrs["interpolation"]="adjacent full levels only, max 250 m, no extrapolation"
            fixed.to_netcdf(out/(region+"_fixed_height.nc"),encoding={k:{"zlib":True,"complevel":3} for k in fixed.data_vars})
            mass=x["partial_lwp_g_m2"];valid=np.isfinite(mass)
            reports[region]=dict(columns=int(sp.size),valid_height_columns=int(x["valid_height_column"].sum()),
                valid_lwc_voxels=int(np.isfinite(lc).sum()),valid_lwp_columns=int(valid.sum()),
                partial_lwp_quantiles_g_m2=(np.nanpercentile(mass,[0,50,90,95,100]).tolist() if valid.any() else None),
                lowermost_level_height_quantiles_gpm=np.nanpercentile(h[-1],[5,50,95]).tolist(),
                fixed_height_valid_voxels=int(np.isfinite(fixed.gridmean_lwc_g_m3.values).sum()),
                supported_fraction_at_each_height={str(int(k)):float(np.isfinite(v).mean()) for k,v in zip(TARGET,fixed.gridmean_lwc_g_m3.values)})
            if not valid.any() or not x["valid_height_column"].any():raise RuntimeError("no valid physical profiles")
    manifest.update(status="ok",surface_pressure_variable=spname,reports=reports);(out/"manifest.json").write_text(json.dumps(manifest,indent=2));print(json.dumps(reports,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.input,a.out)
