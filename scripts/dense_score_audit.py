"""Nested time sampling comparison at exact DSM heights. Fixed scores only.
Compare sparse schedules to denser schedules, never to annual truth.
"""
import argparse,json,pathlib,tempfile
import numpy as np
import rasterio as rio
import xarray as xr
from rasterio.shutil import copy as rio_copy
from kiri.dense_schedule import masks,COMPARISONS
from kiri.cover_score import predict_cover
from kiri.tile_query import query
from scipy.stats import spearmanr
from scripts.cover_score_tile import Summary

def compare(a,b,cova,covb):
    common=np.isfinite(a)&np.isfinite(b)
    high=common&(cova>=.9)&(covb>=.9)
    def stats(ok):
        e=a[ok]-b[ok]
        rho=spearmanr(a[ok],b[ok]).statistic if ok.sum()>1 and np.ptp(a[ok])>0 and np.ptp(b[ok])>0 else np.nan
        return dict(cells=int(ok.sum()),bias=float(e.mean()) if len(e) else None,
          mae=float(abs(e).mean()) if len(e) else None,p90_abs=float(np.quantile(abs(e),.9)) if len(e) else None,
          fraction_abs_diff_gt_0p05=float((abs(e)>.05).mean()) if len(e) else None,
          rho=float(rho) if np.isfinite(rho) else None)
    return dict(common=stats(common),high_support=stats(high),
        one_supported_only_fraction=float((np.isfinite(a)!=np.isfinite(b)).mean()))
def run(raster,profiles,parameters,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    pars=json.loads(pathlib.Path(parameters).read_text())["cases"]
    with rio.open(raster) as f,xr.open_dataset(profiles) as d:
        z0=f.read(f.descriptions.index("surface_DSM_m")+1);c0=f.read(f.descriptions.index("native_column_id")+1)
        valid=np.isfinite(z0)&np.isfinite(c0);z=z0[valid].astype(float);ids=c0[valid].astype(int)
        if not len(z) or np.any(ids<0) or np.any(ids>=d.sizes["column"]):raise ValueError("native ids")
        rr,cc=np.nonzero(valid);lon=f.transform.c+(cc+.5)*f.transform.a;lat=f.transform.f+(rr+.5)*f.transform.e
        if f.crs.to_epsg()!=4326 or np.any(abs(lat-d.lat.values[ids])>.125001) or np.any(abs((lon-d.lon.values[ids]+180)%360-180)>.125001):raise ValueError("grid mismatch")
        periods=masks(d.time.values);groups={int(c):np.flatnonzero(ids==c) for c in np.unique(ids)}
        H=d.height_gpm.values;C=d.total_cloud_fraction.values
        report=dict(status="nested_time_sampling_model_score_diagnostic",tile=pathlib.Path(raster).stem,
           cells=len(z),columns=len(groups),periods={k:int(v.sum()) for k,v in periods.items()},heights={})
        for a in (.2,150.):
            tag=str(a).replace(".","p")+"m_above_DSM"
            layers={"surface_DSM_m":z.astype("float32"),"native_column_id":ids.astype("float32")}
            names=("direct_coverage","mean_total_cloud_fraction","primary_mean_supported_gate_score","strict_mean_supported_gate_score",
                   "primary_missing_model_slot_lower_score","primary_missing_model_slot_upper_score")
            for p in periods:
                for k in names:layers[p+"_"+k]=np.full(len(z),np.nan,dtype="float32")
            for c,ix in groups.items():
                h,inv=np.unique(z[ix]+a,return_inverse=True)
                s={p:Summary(len(h)) for p in periods}
                for j in range(d.sizes["time"]):
                    x=query(H[j,:,c][::-1],C[j,:,c][::-1],h,max_gap=250.)
                    x=np.where((x>=0)&(x<=1),x,np.nan)
                    p=predict_cover(x,pars["primary"]["parameters"]);q=predict_cover(x,pars["strict"]["parameters"])
                    for k,m in periods.items():
                        if m[j]:s[k].update(x,p,q)
                for k,b in s.items():
                    for n,v in b.bands().items():layers[k+"_"+n][ix]=v[inv]
            audit={}
            for left,right in COMPARISONS:
                r={}
                for kind in ("primary","strict"):
                    l=layers[left+"_"+kind+"_mean_supported_gate_score"];v=layers[right+"_"+kind+"_mean_supported_gate_score"]
                    r[kind]=compare(l,v,layers[left+"_direct_coverage"],layers[right+"_direct_coverage"])
                    if kind=="primary":layers[left+"_minus_"+right+"_primary_score"]=l-v
                audit[left+"__"+right]=r
            report["heights"][tag]=dict(comparisons=audit,
                coverage={p:float(layers[p+"_direct_coverage"].mean()) for p in periods},
                mean_primary={p:float(np.nanmean(layers[p+"_primary_mean_supported_gate_score"])) if np.isfinite(layers[p+"_primary_mean_supported_gate_score"]).any() else None for p in periods})
            name=pathlib.Path(raster).stem.replace("_vertical_support","_dense_sampling_"+tag)
            profile=dict(f.profile);profile.update(count=len(layers),dtype="float32",nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate")
            with tempfile.TemporaryDirectory() as tmp:
                p=pathlib.Path(tmp)/"tile.tif"
                with rio.open(p,"w",**profile) as dst:
                    for i,(k,v) in enumerate(layers.items(),1):
                        x=np.full(z0.shape,np.nan,dtype="float32");x[valid]=v;dst.write(x,i);dst.set_band_description(i,k)
                    dst.update_tags(status=report["status"],sampling=d.attrs["sampling"],native_support_deg=".25",
                        output_grid_arcseconds="3",target_height=tag,terrain="Copernicus DSM, not bare-earth terrain",
                        comparison="nested sparse schedules vs denser schedules, not true annual frequency",
                        score_scope="Cloudnet support-conditioned candidate score; unvalidated geographic and ground transfer",
                        bounds="missing model slots, not fog confidence intervals",
                        time_note="June week hourly only; UTC snapshots elsewhere; no annual expected fog hours")
                rio_copy(p,out/(name+".tif"),driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
            with rio.open(out/(name+".tif")) as r:
                if r.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")!="COG" or r.shape!=(1200,1200):raise ValueError("COG output")
            (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print(json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raster",required=True);p.add_argument("--profiles",required=True);p.add_argument("--parameters",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.raster,a.profiles,a.parameters,a.out)
