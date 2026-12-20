"""Exact occupied-height sweep on six pinned V0.13 rasters.
Check exact reference support and threshold summaries, compare mean LWC error.
Measure actual kernel runtime against exact height-by-time queries, not I/O.
"""
import argparse,json,pathlib,time
import numpy as np
import rasterio as rio
import xarray as xr
from kiri.height_sweep import summarize_sweep
from kiri.height_lookup import summarize_profile
TH=(.001,.01,.05)
def run(raster,profiles,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    with rio.open(raster) as f,xr.open_dataset(profiles) as d:
        def read(name):return f.read(f.descriptions.index(name)+1)
        z0=read("surface_DSM_m");c0=read("native_column_id")
        valid=np.isfinite(z0)&np.isfinite(c0)
        z=z0[valid].astype(float);ids=c0[valid].astype(int)
        if not len(z) or np.any(ids<0) or np.any(ids>=d.sizes["column"]):raise ValueError("column IDs")
        rr,cc=np.nonzero(valid);lon=f.transform.c+(cc+.5)*f.transform.a;lat=f.transform.f+(rr+.5)*f.transform.e
        if f.crs.to_epsg()!=4326 or np.any(abs(lat-d.lat.values[ids])>.125001) or np.any(abs((lon-d.lon.values[ids]+180)%360-180)>.125001):raise ValueError("native grid")
        H=d.height_gpm.values;L=d.gridmean_lwc_g_m3.values;G=d.approx_model_ground_gpm.values
        groups={int(c):np.flatnonzero(ids==c) for c in np.unique(ids)}
        report=dict(status="exact_height_sweep_model_diagnostic_audit",tile=pathlib.Path(raster).stem,cells=len(z),slots=len(d.time),heights={})
        for a in (.2,30.):
            tag=str(a).replace(".","p")+"m_above_DSM_L36_direct_"
            names=["coverage","mean_lwc"]+[f"{kind}_{t:g}" for t in TH for kind in ("exceedance","lower","upper")]
            ref={k:read(tag+k)[valid] for k in names}
            outvalues={k:np.full(len(z),np.nan,dtype="float32") for k in names}
            elapsed={"sweep":0.,"direct":0.};nqueries=0;maxdiff=0.
            for c,ix in groups.items():
                h,inv=np.unique(z[ix]+a,return_inverse=True);nqueries+=len(h)
                args=(H[:,:,c],L[:,:,c],G[:,c],h,TH)
                t=time.perf_counter();s=summarize_sweep(*args);elapsed["sweep"]+=time.perf_counter()-t
                t=time.perf_counter();p=summarize_profile(*args);elapsed["direct"]+=time.perf_counter()-t
                for k in ("valid_slots","coverage","exceedance_fraction_valid","exceedance_lower","exceedance_upper"):
                    if not np.array_equal(s[k],p[k],equal_nan=True):raise ValueError("exact summary mismatch: "+k)
                if not np.allclose(s["mean_lwc"],p["mean_lwc"],rtol=2e-6,atol=1e-8,equal_nan=True):raise ValueError("affine sum mismatch")
                e=abs(s["mean_lwc"]-p["mean_lwc"])
                if np.isfinite(e).any():maxdiff=max(maxdiff,float(np.nanmax(e)))
                for k in ("coverage","mean_lwc"):outvalues[k][ix]=s[k][inv]
                for i,t in enumerate(TH):
                    for n,src in [("exceedance","exceedance_fraction_valid"),("lower","exceedance_lower"),("upper","exceedance_upper")]:
                        outvalues[f"{n}_{t:g}"][ix]=s[src][i,inv]
            metrics={}
            for k in names:
                a0,b0=ref[k],outvalues[k]
                if not np.array_equal(np.isfinite(a0),np.isfinite(b0)):raise ValueError("raster support mismatch "+k)
                ok=np.isfinite(a0);e=np.abs(a0[ok]-b0[ok])
                if k!="mean_lwc" and not np.array_equal(a0,b0,equal_nan=True):raise ValueError("raster exact count mismatch "+k)
                if k=="mean_lwc" and not np.allclose(a0,b0,rtol=2e-6,atol=1e-8,equal_nan=True):raise ValueError("raster mean mismatch")
                metrics[k]={"supported":int(ok.sum()),"max_abs":float(e.max()) if len(e) else None}
            report["heights"][str(a)]=dict(unique_queries=nqueries,kernel_seconds=elapsed,
                observed_kernel_speed_ratio=elapsed["direct"]/elapsed["sweep"] if elapsed["sweep"]>0 else None,
                max_unrounded_mean_difference=maxdiff,comparison_to_pinned_raster=metrics)
        report["note"]="Exact support/threshold counts on this model-only pilot; affine sum tolerance only. Timing excludes I/O and profile acquisition; no guarantee of global speedup or observed fog skill."
        (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raster",required=True);p.add_argument("--profiles",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.raster,a.profiles,a.out)
