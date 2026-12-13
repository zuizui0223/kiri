"""Test actual public ERA5 model-level liquid/ice fields at one frozen time.
No synthetic fallback; hybrid indices are not metres or pressure levels.
"""
import argparse,json,pathlib
import numpy as np
import xarray as xr
URI="gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1"
TIME="2024-06-01T00:00:00"
ALIASES={
 "liquid_kg_kg":["specific_cloud_liquid_water_content","clwc"],
 "ice_kg_kg":["specific_cloud_ice_water_content","ciwc"],
 "total_cloud_fraction":["fraction_of_cloud_cover","cloud_cover","cc"],
 "temperature_K":["temperature","t"],
 "specific_humidity_kg_kg":["specific_humidity","q"],
 "geopotential_m2_s2":["geopotential","z"]}
REQUIRED={"liquid_kg_kg","ice_kg_kg","total_cloud_fraction","temperature_K","specific_humidity_kg_kg"}
def run(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    manifest=dict(status="inventory",uri=URI,valid_utc=TIME,
        dims=dict(ds.sizes),variables={k:dict(dims=list(v.dims),units=v.attrs.get("units")) for k,v in ds.data_vars.items()},
        source_valid_time_start=str(ds.attrs.get("valid_time_start")),
        source_valid_time_stop=str(ds.attrs.get("valid_time_stop")))
    def save():(out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    save()
    if not {"time","hybrid","latitude","longitude"}<=set(ds.dims):raise ValueError("unexpected source dimensions")
    levels=np.arange(120,138)
    selected={}
    for k,cands in ALIASES.items():
        found=[v for v in cands if v in ds.data_vars and {"time","hybrid","latitude","longitude"}<=set(ds[v].dims)]
        if len(found)!=1:
            if k in REQUIRED:raise ValueError(f"missing or ambiguous model-level field {k}: {found}")
            continue
        selected[k]=found[0]
    manifest["selected"]=selected;save()
    # Fetch one time/chunk per variable, then derive both subsets from the same
    # real values. No repeated per-pixel requests, no finer native resolution.
    all_lat=ds.latitude.values;all_lon=ds.longitude.values
    ix=np.arange(0,len(all_lon),4);iy=np.arange(0,len(all_lat),4)
    sx=np.flatnonzero((all_lon%360>=137.5)&(all_lon%360<=139.75))
    sy=np.flatnonzero((all_lat>=37)&(all_lat<=39))
    subsets={"global":(iy,ix),"sado":(sy,sx)}
    result={k:{} for k in subsets}
    for k,v in selected.items():
        a=ds[v].sel(time=np.datetime64(TIME),hybrid=levels).transpose("hybrid","latitude","longitude").load()
        vals=a.values.astype("float32",copy=False)
        if k in ("liquid_kg_kg","ice_kg_kg"):vals=np.where(vals>=0,vals,np.nan)
        if k=="total_cloud_fraction":vals=np.where((vals>=0)&(vals<=1),vals,np.nan)
        if not np.isfinite(vals).any():raise ValueError(f"no valid values: {k}")
        for subset,(ys,xs) in subsets.items():
            result[subset][k]=(("hybrid","lat","lon"),vals[:,ys,:][:,:,xs].copy())
        print(k,"valid",int(np.isfinite(vals).sum()),"units",a.attrs.get("units"),flush=True)
        del a,vals
    for name,(ys,xs) in subsets.items():
        d=xr.Dataset(result[name],coords={"hybrid":levels,"lat":all_lat[ys],"lon":all_lon[xs]})
        d.attrs.update(status="ERA5_model_level_priors_not_fog_probability",
            source=URI,valid_utc=TIME,native_spacing_deg=.25,
            vertical_note="hybrid level index; not height until model-level pressure/geopotential verified")
        for k,v in selected.items():d[k].attrs.update(source_variable=v,source_units=str(ds[v].attrs.get("units")))
        d.to_netcdf(out/(name+"_era5_model_levels.nc"),encoding={k:{"zlib":True,"complevel":3} for k in d.data_vars})
    liq=result["global"]["liquid_kg_kg"][1];ice=result["global"]["ice_kg_kg"][1]
    summary=dict(status="actual_ERA5_liquid_and_ice_model_level_prior_not_fog_probability",
        levels=levels.tolist(),global_columns=int(len(iy)*len(ix)),sado_columns=int(len(sy)*len(sx)),
        valid_liquid_voxels=int(np.isfinite(liq).sum()),valid_ice_voxels=int(np.isfinite(ice).sum()),
        modeled_liquid_above_1e_minus_6_kgkg=int((liq>1e-6).sum()),
        available_geopotential="geopotential_m2_s2" in selected,
        warning="single time, model-level index only, reanalysis is not independent fog observation")
    manifest.update(status="ok",summary=summary);save();print(json.dumps(summary,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);run(p.parse_args().out)
