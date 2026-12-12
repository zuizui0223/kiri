"""Audit reusable 1/5/10/25m height bins against exact V0.13 raster outputs.
Reuse 48 slots and six terrain masks. No new data acquisition or calibration.
"""
import argparse,json,pathlib,time
import numpy as np
import rasterio as rio
import xarray as xr
from kiri.height_lookup import select_heights,summarize_profile
TH=(.001,.01,.05)
def stats(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);ok=np.isfinite(a)&np.isfinite(b)
    e=np.abs(a[ok]-b[ok])
    return dict(common_cells=int(ok.sum()),support_disagreement_fraction=float((np.isfinite(a)!=np.isfinite(b)).mean()),
        mae=float(e.mean()) if e.size else None,p95_abs=float(np.quantile(e,.95)) if e.size else None,
        max_abs=float(e.max()) if e.size else None)
def run(raster,profiles,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    with rio.open(raster) as f,xr.open_dataset(profiles) as d:
        def read(k):return f.read(f.descriptions.index(k)+1)
        z0=read("surface_DSM_m");c0=read("native_column_id");valid=np.isfinite(z0)&np.isfinite(c0)
        z=z0[valid].astype(float);ids=c0[valid].astype(int)
        if not len(z) or np.any(ids<0) or np.any(ids>=d.sizes["column"]):raise ValueError("invalid IDs")
        rr,cc=np.nonzero(valid);lon=f.transform.c+(cc+.5)*f.transform.a;lat=f.transform.f+(rr+.5)*f.transform.e
        if f.crs.to_epsg()!=4326 or np.any(abs(lat-d.lat.values[ids])>.125001) or np.any(abs((lon-d.lon.values[ids]+180)%360-180)>.125001):
            raise ValueError("misaligned source grid")
        groups={int(c):np.flatnonzero(ids==c) for c in np.unique(ids)}
        H=d.height_gpm.values;L=d.gridmean_lwc_g_m3.values;S=d.approx_model_ground_gpm.values
        report=dict(status="model_only_height_lookup_audit",tile=pathlib.Path(raster).stem,cells=len(z),native_columns=len(groups),
                    slots=len(d.time),results={})
        for a in (.2,30.):
            tag=str(a).replace(".","p")+"m_above_DSM_L36_direct_"
            keys={"coverage":tag+"coverage","mean_lwc":tag+"mean_lwc"}
            for k in TH:
                keys[f"exceedance_{k:g}"]=tag+f"exceedance_{k:g}"
                keys[f"lower_{k:g}"]=tag+f"lower_{k:g}"
                keys[f"upper_{k:g}"]=tag+f"upper_{k:g}"
            ref={k:read(v)[valid] for k,v in keys.items()}
            block={};report["results"][str(a)]=block
            for step in (1.,5.,10.,25.):
                start=time.perf_counter();pred={k:np.full(len(z),np.nan,dtype="float32") for k in keys};nb=0
                for c,ix in groups.items():
                    heights,inv=select_heights(z[ix]+a,step);nb+=len(heights)
                    r=summarize_profile(H[:,:,c],L[:,:,c],S[:,c],heights,TH)
                    pred["coverage"][ix]=r["coverage"][inv];pred["mean_lwc"][ix]=r["mean_lwc"][inv]
                    for j,k in enumerate(TH):
                        for name,src in [("exceedance","exceedance_fraction_valid"),("lower","exceedance_lower"),("upper","exceedance_upper")]:
                            pred[f"{name}_{k:g}"][ix]=r[src][j,inv]
                block[str(step)]=dict(height_bins=nb,point_to_bin_ratio=len(z)/nb,
                    wall_seconds=time.perf_counter()-start,max_rounding_error_m=step/2,
                    comparisons={k:stats(ref[k],pred[k]) for k in keys})
        report["note"]="Comparison is numerical approximation against exact model query, not observed fog accuracy. Point-to-bin ratio counts temporal queries only, not measured runtime speedup."
        (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raster",required=True);p.add_argument("--profiles",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.raster,a.profiles,a.out)
