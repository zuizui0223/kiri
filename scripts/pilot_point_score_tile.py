"""V0.62 exact DSM+2m 3-arcsec night-score pilot with frozen V0.56 HGB."""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
import rasterio as rio
import xarray as xr
import joblib
from rasterio.shutil import copy as rio_copy
from kiri.point_score_raster import point_fields,score_cached,Accumulator
from kiri.extended_contact import POINT
from kiri.satellite_metrics import solar_elevation
from scripts.weather_only_transfer import predict
from scripts.multiyear_pilot_profiles import SCHEDULE

def run(raster,profiles,models,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True);models=pathlib.Path(models)
    bundle=joblib.load(models/"point_models.joblib")
    if bundle["features"]!=POINT or bundle["status"]!="exploratory_point_height_models":raise ValueError("frozen model provenance")
    obj=bundle["models"]["hgb"]
    old=pd.read_csv(models/"predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    old=old[old.point_source.ne("unresolved")]
    if len(old)!=3150 or not np.allclose(predict(obj,old),old.p_new_hgb,rtol=0,atol=1e-10):raise ValueError("frozen replay")
    with rio.open(raster) as f,xr.open_dataset(profiles) as d:
        def read(k):return f.read(f.descriptions.index(k)+1)
        z0=read("surface_DSM_m");id0=read("native_column_id")
        mask=np.isfinite(z0)&np.isfinite(id0);z=z0[mask].astype(float);ids=id0[mask].astype(int)
        if not len(z) or not np.array_equal(id0[mask],ids) or (ids<0).any() or (ids>=d.sizes["column"]).any():raise ValueError("native IDs")
        rr,cc=np.nonzero(mask);lon=f.transform.c+(cc+.5)*f.transform.a;lat=f.transform.f+(rr+.5)*f.transform.e
        if f.crs.to_epsg()!=4326 or np.any(abs(lat-d.lat.values[ids])>.125001) or np.any(abs((lon-d.lon.values[ids]+180)%360-180)>.125001):raise ValueError("grid alignment")
        if not np.array_equal(d.time.values,SCHEDULE):raise ValueError("calendar")
        H=d.height_gpm.values;L=d.gridmean_lwc_g_m3.values;C=d.total_cloud_fraction.values;G=d.approx_model_ground_gpm.values;RH=d.relative_humidity_water.values
        times=pd.DatetimeIndex(d.time.values)
        periods={"all":np.ones(len(times),bool),**{f"month{m:02d}":times.month==m for m in (1,4,7,10)}}
        keys=list(Accumulator(1).bands())
        bands={"surface_DSM_m":z.astype("float32"),"native_column_id":ids.astype("float32")}
        for k in periods:
            for name in keys:bands[k+"_"+name]=np.full(len(z),np.nan,dtype="float32")
        total_queries=0;representatives=0;max_err=0.;night_edge=0
        for j in np.unique(ids):
            ix=np.flatnonzero(ids==j)
            target,inv=np.unique(z[ix]+2.,return_inverse=True)
            # Native-center solar regime (same -5 degree definition). The
            # slight subcell solar-time difference is recorded, not hidden.
            night=np.array([float(solar_elevation(t,float(d.lon.values[j]),float(d.lat.values[j])))<=-5 for t in times])
            near=np.array([abs(float(solar_elevation(t,float(d.lon.values[j]),float(d.lat.values[j])))+5)<=.3 for t in times])
            night_edge+=int(near.sum())*len(ix)
            acc={k:Accumulator(len(target)) for k in periods}
            for t in np.flatnonzero(night):
                v=point_fields(H[t,:,j][::-1],RH[t,:,j][::-1],C[t,:,j][::-1],L[t,:,j][::-1],G[t,j],target)
                good=np.isfinite(v).all(axis=1)
                p=np.full(len(target),np.nan)
                if good.any():
                    p[good],n,err=score_cached(obj,v[good]);total_queries+=int(good.sum());representatives+=n;max_err=max(max_err,err)
                for key,active in periods.items():
                    if active[t]:acc[key].update(v,p)
            for key,a in acc.items():
                for name,value in a.bands().items():bands[key+"_"+name][ix]=value[inv]
        a=bands["all_direct_coverage"];p=bands["all_mean_supported_score"]
        lo,hi=bands["all_score_lower"],bands["all_score_upper"]
        if not np.allclose((hi-lo)[np.isfinite(a)],1-a[np.isfinite(a)],atol=2e-7):raise ValueError("score bounds")
        report=dict(status="sampled_night_point_score_not_calibrated_fog_probability",tile=pathlib.Path(raster).stem,cells=len(z),
             unique_height_time_queries=total_queries,hgb_representative_queries=representatives,cache_check_max_error=max_err,
             native_center_solar_boundary_pixel_slots=night_edge,
             supported_cells=int(np.isfinite(p).sum()),high_coverage_cells=int((a>=.8).sum()),
             no_supported_cells=int((a==0).sum()),mean_direct_coverage=float(np.nanmean(a)),
             mean_missing_score_width=float(np.nanmean(hi-lo)),
             mean_score_supported_cells=float(np.nanmean(p)) if np.isfinite(p).any() else None)
        profile=dict(f.profile);profile.update(count=len(bands),dtype="float32",nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate")
        dest=out/(pathlib.Path(raster).stem.replace("_vertical_support","")+"_point_score_night.tif")
        with tempfile.TemporaryDirectory() as tmp:
            src=pathlib.Path(tmp)/"tile.tif"
            with rio.open(src,"w",**profile) as dst:
                for i,(name,v) in enumerate(bands.items(),1):
                    x=np.full(z0.shape,np.nan,dtype="float32");x[mask]=v;dst.write(x,i);dst.set_band_description(i,name)
                dst.update_tags(status=report["status"],model="frozen V0.56 HGB, station visibility target, night only",
                  sampling="2019-2025 Jan/Apr/Jul/Oct first day 00/06/12/18 UTC; native-center solar elevation <=-5 degrees",
                  source_profile="V0.20 archived float32 36-level height/cloud/LWC and newly matched RH",
                  native_support_deg=".25",output_grid_arcseconds="3",target_height="DSM+2m; approximate geopotential/DSM datum",
                  height_lookup="exact occupied DSM heights using archived precision; no rounding or extrapolation",
                  coverage="direct 36-level bracket of RH/cloud/LWC only; no neighboring proxy inserted",
                  bounds="unknown sampled model-score slots conditional on supported score, not confidence or physical probability bounds",
                  warning="Underprediction at new mountain sites; sparse samples, not annual fog hours, canopy data or 90m atmospheric validation")
            rio_copy(src,dest,driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
        with rio.open(dest) as r:
            if r.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")!="COG" or r.shape!=f.shape or r.transform!=f.transform or r.count!=len(bands):raise ValueError("COG geometry")
            report["bands"]=r.count
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("raster","profiles","models","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
