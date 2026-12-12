"""Reuse exact V0.25 terrain COGs, no new DEM downloads.
Generate 192-slot versus 48-slot score diagnostics, seasonal and support layers.
"""
import argparse,json,pathlib,tempfile,traceback
import numpy as np
import pandas as pd
import rasterio as rio
import xarray as xr
from rasterio.shutil import copy as rio_copy
from kiri.global_sample import SCHEDULE
from kiri.global_index import native_ids
from kiri.cover_score import predict_cover
from kiri.tile_query import query
from scripts.cover_score_tile import Summary
from scripts.global_sample_volume import SEASONS
def run_tile(path,d,pars,out):
    with rio.open(path) as f:
        def read(k):return f.read(f.descriptions.index(k)+1)
        z0=read("surface_DSM_m");id0=read("stable_native_column_id");lc=read("WorldCover_2021_class")
        mask=np.isfinite(z0)&np.isfinite(id0)&np.isfinite(lc)
        z=z0[mask].astype(float);ids=id0[mask].astype(np.int64)
        if not len(z) or not np.array_equal(id0[mask],ids):raise ValueError("invalid terrain IDs")
        rr,cc=np.nonzero(mask);lon=f.transform.c+(cc+.5)*f.transform.a;lat=f.transform.f+(rr+.5)*f.transform.e
        if f.crs.to_epsg()!=4326 or not np.array_equal(native_ids(lon,lat),ids):raise ValueError("native grid mismatch")
        needed=np.unique(ids)
        q=d.sel(column=needed);H=q.height_gpm.values;C=q.total_cloud_fraction.values
        times=pd.DatetimeIndex(q.time.values)
        if not times.equals(SCHEDULE):raise ValueError("pilot schedule")
        periods={"all192":np.ones(len(times),bool),"monthly48":times.day==1,
            **{k:times.month.isin(v) for k,v in SEASONS.items()}}
        report=dict(status="global_pilot_sampled_2024_not_annual_fog_probability",tile=path.stem.replace("_global_snapshot_score",""),cells=len(z),heights={})
        for offset in (.2,150.):
            tag=str(offset).replace(".","p")+"m_above_DSM"
            bands={"surface_DSM_m":z.astype("float32"),"stable_native_column_id":ids.astype("float32"),"WorldCover_2021_class":lc[mask]}
            fullkeys=("direct_coverage","mean_total_cloud_fraction","primary_mean_supported_gate_score","strict_mean_supported_gate_score",
              "primary_missing_model_slot_lower_score","primary_missing_model_slot_upper_score")
            for p in periods:
                for k in fullkeys if p in ("all192","monthly48") else ("direct_coverage","primary_mean_supported_gate_score"):
                    bands[p+"_"+k]=np.full(len(z),np.nan,dtype="float32")
            for j,cid in enumerate(needed):
                ix=np.flatnonzero(ids==cid);h,inv=np.unique(z[ix]+offset,return_inverse=True)
                acc={p:Summary(len(h)) for p in periods}
                for i in range(len(times)):
                    c=query(H[i,:,j][::-1],C[i,:,j][::-1],h,max_gap=250.)
                    c=np.where((c>=0)&(c<=1),c,np.nan)
                    a=predict_cover(c,pars["primary"]["parameters"]);b=predict_cover(c,pars["strict"]["parameters"])
                    for p,m in periods.items():
                        if m[i]:acc[p].update(c,a,b)
                for p,v in acc.items():
                    for k,a in v.bands().items():
                        if p+"_"+k in bands:bands[p+"_"+k][ix]=a[inv]
            a=bands["monthly48_primary_mean_supported_gate_score"];b=bands["all192_primary_mean_supported_gate_score"]
            delta=a-b;bands["monthly48_minus_all192_primary_score"]=delta
            good=np.isfinite(delta)&(bands["monthly48_direct_coverage"]>=.9)&(bands["all192_direct_coverage"]>=.9)
            report["heights"][tag]=dict(scheduled_slots=192,coverage=float(bands["all192_direct_coverage"].mean()),
               supported_cells=int(np.isfinite(b).sum()),high_support_cells=int(good.sum()),
               monthly_vs_192_mae_high_support=float(abs(delta[good]).mean()) if good.any() else None,
               mean_score_on_supported_cells=float(np.nanmean(b)) if np.isfinite(b).any() else None)
            profile=dict(f.profile);profile.update(count=len(bands),dtype="float32",nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate")
            dest=out/(report["tile"]+"_sampled_2024_"+tag+".tif")
            with tempfile.TemporaryDirectory() as tmp:
                p=pathlib.Path(tmp)/"tile.tif"
                with rio.open(p,"w",**profile) as dst:
                    for i,(name,v) in enumerate(bands.items(),1):
                        x=np.full(z0.shape,np.nan,dtype="float32");x[mask]=v;dst.write(x,i);dst.set_band_description(i,name)
                    dst.update_tags(status=report["status"],sampling="2024 1/8/15/22 monthly 00/06/12/18 UTC; 192 planned; DJF calendar-year",
                        native_atmospheric_support_deg=".25",output_grid_arcseconds="3",target_height=tag,
                        terrain="exact V0.25 Copernicus DSM and WorldCover 2021 mask",
                        score_scope="Cloudnet support-conditioned candidate; no all-weather or surface probability calibration",
                        bounds="missing model slots, not confidence intervals",height_transfer="unvalidated",
                        warning="Sparse fixed samples, no annual hours or climatological frequency")
                rio_copy(p,dest,driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
            with rio.open(dest) as x:
                if x.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")!="COG" or x.shape!=f.shape or x.transform!=f.transform:raise ValueError("COG geometry")
            report["heights"][tag]["bytes"]=dest.stat().st_size
        return report
def run(root,profiles,parameters,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(pathlib.Path(root).rglob("*_global_snapshot_score.tif"))
    if not paths:raise ValueError("no pinned pilot tiles")
    pars=json.loads(pathlib.Path(parameters).read_text())["cases"];rows=[]
    with xr.open_dataset(profiles) as d:
        for p in paths:
            try:r=run_tile(p,d,pars,out);r["result"]="ok"
            except Exception as e:r=dict(tile=p.stem.replace("_global_snapshot_score",""),result="failed",error=repr(e),traceback=traceback.format_exc())
            rows.append(r);(out/"ledger.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
            print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    summary=dict(status="sampled_192_pilot_tile_shard",planned=len(paths),successful=sum(r["result"]=="ok" for r in rows),
        cells=sum(r.get("cells",0) for r in rows))
    (out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
    if summary["successful"]!=summary["planned"]:raise RuntimeError("tile output failure")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--terrain",required=True);p.add_argument("--profiles",required=True);p.add_argument("--parameters",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.terrain,a.profiles,a.parameters,a.out)
