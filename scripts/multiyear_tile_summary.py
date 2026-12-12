"""Exact unique-height streaming COG, not a calibrated probability product.
For each native column, use actual occupied DSM+0.2m heights (no rounding).
Keep cloud fraction distinct from grid-mean liquid amount.
"""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
import rasterio as rio
import xarray as xr
from rasterio.shutil import copy as rio_copy
from kiri.tile_query import query
from kiri.temporal import LiquidSummary
TH=(.001,.01,.05)
def run(raster,profiles,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    with rio.open(raster) as f,xr.open_dataset(profiles) as d:
        z0=f.read(f.descriptions.index("surface_DSM_m")+1);c0=f.read(f.descriptions.index("native_column_id")+1)
        mask=np.isfinite(z0)&np.isfinite(c0);z=z0[mask].astype(float);ids=c0[mask].astype(int)
        if not len(z) or np.any(ids<0) or np.any(ids>=d.sizes["column"]):raise ValueError("column IDs")
        rr,cc=np.nonzero(mask);lon=f.transform.c+(cc+.5)*f.transform.a;lat=f.transform.f+(rr+.5)*f.transform.e
        if f.crs.to_epsg()!=4326 or np.any(abs(lat-d.lat.values[ids])>.125001) or np.any(abs((lon-d.lon.values[ids]+180)%360-180)>.125001):raise ValueError("grid alignment")
        times=pd.DatetimeIndex(d.time.values)
        if len(times)!=112 or times.has_duplicates:raise ValueError("schedule")
        periods={"all112":np.ones(len(times),bool)}
        periods.update({f"year{y}_16":times.year==y for y in range(2019,2026)})
        periods.update({f"month{m:02d}_28":times.month==m for m in (1,4,7,10)})
        groups={int(c):np.flatnonzero(ids==c) for c in np.unique(ids)}
        H=d.height_gpm.values;L=d.gridmean_lwc_g_m3.values;C=d.total_cloud_fraction.values;G=d.approx_model_ground_gpm.values
        keys={}
        for label in periods:
            keys[label]=["coverage","mean_gridmean_lwc_g_m3","mean_total_cloud_fraction","cloud_fraction_coverage","exceedance_0p01","lower_0p01","upper_0p01"]
        keys["all112"]+=["exceedance_0p001","lower_0p001","upper_0p001","exceedance_0p05","lower_0p05","upper_0p05"]
        layers={"surface_DSM_m":z.astype("float32"),"native_column_id":ids.astype("float32")}
        for p,ks in keys.items():
            for k in ks:layers[f"{p}_{k}"]=np.full(len(z),np.nan,dtype="float32")
        unique_queries=0
        for col,ix in groups.items():
            # Exact unique heights are lossless. Avoid 1m rounding near support boundaries.
            heights,inv=np.unique(z[ix]+.2,return_inverse=True);unique_queries+=len(heights)
            liq={p:LiquidSummary(heights.shape,TH) for p in periods}
            cov={p:LiquidSummary(heights.shape,(.5,)) for p in periods}
            for t in range(len(times)):
                h=H[t,:,col][::-1];l=L[t,:,col][::-1];c=C[t,:,col][::-1];g=G[t,col]
                if not np.isfinite(g) or not np.isfinite(h).all() or g>=h[0]:
                    x=np.full(heights.shape,np.nan);y=x.copy()
                else:
                    x=query(h,l,heights,max_gap=250)
                    y=query(h,c,heights,max_gap=250)
                    y=np.where((y>=0)&(y<=1),y,np.nan)
                for p,use in periods.items():
                    if use[t]:liq[p].update(x);cov[p].update(y)
            for p in periods:
                r=liq[p].finish();s=cov[p].finish()
                b={"coverage":r["coverage"],"mean_gridmean_lwc_g_m3":r["mean_lwc"],
                   "mean_total_cloud_fraction":s["mean_lwc"],"cloud_fraction_coverage":s["coverage"]}
                for j,tag in [(0,"0p001"),(1,"0p01"),(2,"0p05")]:
                    if j!=1 and p!="all112":continue
                    b["exceedance_"+tag]=r["exceedance_fraction_valid"][j]
                    b["lower_"+tag]=r["exceedance_lower"][j];b["upper_"+tag]=r["exceedance_upper"][j]
                for k,v in b.items():layers[f"{p}_{k}"][ix]=v[inv]
        report=dict(status="sampled_model_diagnostics_not_annual_fog_climatology",cells=len(z),native_columns=len(groups),
            exact_unique_height_queries=unique_queries,scheduled_slots=len(times),periods={})
        for p,ks in keys.items():
            a=layers[p+"_coverage"];b=layers[p+"_exceedance_0p01"];c=layers[p+"_mean_total_cloud_fraction"]
            report["periods"][p]=dict(slots=int(periods[p].sum()),mean_lwc_coverage=float(a.mean()),
                cells_with_lwc=int(np.isfinite(b).sum()),mean_exceedance_among_cells_with_support=float(np.nanmean(b)) if np.isfinite(b).any() else None,
                mean_total_cloud_fraction_among_supported_cells=float(np.nanmean(c)) if np.isfinite(c).any() else None)
        # Per-year variation is descriptive and strongly affected by sparse sampling.
        yr=np.stack([layers[f"year{y}_16_exceedance_0p01"] for y in range(2019,2026)])
        cv=np.stack([layers[f"year{y}_16_coverage"] for y in range(2019,2026)])
        eligible=(cv>=.75).all(axis=0)&np.isfinite(yr).all(axis=0)
        layers["yearly_exceedance_range_high_support"]=np.where(eligible,np.max(yr,axis=0)-np.min(yr,axis=0),np.nan)
        report["all_years_ge75pct_support_cells"]=int(eligible.sum())
        report["mean_yearly_range_high_support"]=float(np.mean(layers["yearly_exceedance_range_high_support"][eligible])) if eligible.any() else None
        name=pathlib.Path(raster).stem.replace("_vertical_support","_2019_2025_sampled")
        profile=dict(f.profile);profile.update(count=len(layers),dtype="float32",nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate")
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/"tile.tif"
            with rio.open(p,"w",**profile) as dst:
                for i,(k,v) in enumerate(layers.items(),1):
                    ar=np.full(z0.shape,np.nan,dtype="float32");ar[mask]=v;dst.write(ar,i);dst.set_band_description(i,k)
                dst.update_tags(status=report["status"],sampling=d.attrs["sampling"],native_support_deg=".25",
                    output_grid_arcseconds="3",target_height="DSM+0.2m, not bare-earth plant height",
                    height_lookup="exact unique occupied heights, no rounding",datum="approximate geopotential vs DSM",
                    bounds="unknown sampled slots, not confidence intervals",cloud_fraction="total model cloud, not liquid or fog probability",
                    annual_warning="16 sparse samples/year; no annual hours or climate normal")
            rio_copy(p,out/(name+".tif"),driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
        with rio.open(out/(name+".tif")) as r:
            if r.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")!="COG":raise ValueError("not COG")
            report["bands"]=r.count
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raster",required=True);p.add_argument("--profiles",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.raster,a.profiles,a.out)
