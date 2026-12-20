"""Map frozen score at exact fine DSM heights with explicit support and target mismatch.
No rounding, no below-ground extrapolation. Score bounds only for missing model slots.
"""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
import rasterio as rio
import xarray as xr
from rasterio.shutil import copy as rio_copy
from kiri.cover_score import predict_cover
from kiri.tile_query import query

class Summary:
    def __init__(self,n):
        self.count=np.zeros(n,np.uint16);self.sums=np.zeros((3,n),float);self.slots=0
    def update(self,c,p,s):
        ok=np.isfinite(c)&np.isfinite(p)&np.isfinite(s)
        self.count+=ok;self.sums+=np.where(ok[None,:],np.stack([c,p,s]),0.);self.slots+=1
    def bands(self):
        if self.slots==0:raise ValueError("empty schedule")
        n=self.count;means=np.divide(self.sums,n[None,:],out=np.full(self.sums.shape,np.nan),where=n[None,:]>0)
        return {"direct_coverage":n/self.slots,
          "mean_total_cloud_fraction":means[0],"primary_mean_supported_gate_score":means[1],
          "strict_mean_supported_gate_score":means[2],
          "primary_missing_model_slot_lower_score":self.sums[1]/self.slots,
          "primary_missing_model_slot_upper_score":(self.sums[1]+self.slots-n)/self.slots}

def run(raster,profiles,parameters,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    pars=json.loads(pathlib.Path(parameters).read_text())["cases"]
    with rio.open(raster) as f,xr.open_dataset(profiles) as d:
        z0=f.read(f.descriptions.index("surface_DSM_m")+1);c0=f.read(f.descriptions.index("native_column_id")+1)
        mask=np.isfinite(z0)&np.isfinite(c0);z=z0[mask].astype(float);ids=c0[mask].astype(int)
        if not len(z) or np.any(ids<0) or np.any(ids>=d.sizes["column"]):raise ValueError("native IDs")
        rr,cc=np.nonzero(mask);lon=f.transform.c+(cc+.5)*f.transform.a;lat=f.transform.f+(rr+.5)*f.transform.e
        if f.crs.to_epsg()!=4326 or np.any(abs(lat-d.lat.values[ids])>.125001) or np.any(abs((lon-d.lon.values[ids]+180)%360-180)>.125001):raise ValueError("grid alignment")
        t=pd.DatetimeIndex(d.time.values)
        if len(t)!=112 or t.has_duplicates:raise ValueError("schedule")
        periods={"all112":np.ones(len(t),bool),**{f"month{m:02d}_28":t.month==m for m in (1,4,7,10)}}
        groups={int(c):np.flatnonzero(ids==c) for c in np.unique(ids)}
        H=d.height_gpm.values;C=d.total_cloud_fraction.values;G=d.approx_model_ground_gpm.values
        report=dict(status="exploratory_score_maps_not_calibrated_terrain_fog",tile=pathlib.Path(raster).stem,
          cells=len(z),columns=len(groups),scheduled_slots=len(t),heights={})
        for a in (.2,30.,150.):
            tag=str(a).replace(".","p")+"m_above_DSM"
            layers={"surface_DSM_m":z.astype("float32"),"native_column_id":ids.astype("float32")}
            names=Summary(1);names.update(np.array([.5]),np.array([.5]),np.array([.5]))
            for p in periods:
                for k in names.bands():layers[p+"_"+k]=np.full(len(z),np.nan,dtype="float32")
            for c,ix in groups.items():
                heights,inv=np.unique(z[ix]+a,return_inverse=True)
                sums={p:Summary(len(heights)) for p in periods}
                for j in range(len(t)):
                    h=H[j,:,c][::-1];v=C[j,:,c][::-1];g=G[j,c]
                    x=query(h,v,heights,max_gap=250.) if np.isfinite(g) and np.isfinite(h).all() and g<h[0] else np.full(len(heights),np.nan)
                    x=np.where((x>=0)&(x<=1),x,np.nan)
                    p=predict_cover(x,pars["primary"]["parameters"]);s=predict_cover(x,pars["strict"]["parameters"])
                    for label,active in periods.items():
                        if active[j]:sums[label].update(x,p,s)
                for label,v in sums.items():
                    for k,b in v.bands().items():layers[label+"_"+k][ix]=b[inv]
            # Distinct observational labels; difference is NOT a probability interval.
            layers["all112_primary_minus_strict_score"]=layers["all112_primary_mean_supported_gate_score"]-layers["all112_strict_mean_supported_gate_score"]
            name=pathlib.Path(raster).stem.replace("_vertical_support","_cover_score_"+tag)
            profile=dict(f.profile);profile.update(count=len(layers),dtype="float32",nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate")
            with tempfile.TemporaryDirectory() as tmp:
                path=pathlib.Path(tmp)/"tile.tif"
                with rio.open(path,"w",**profile) as dst:
                    for i,(k,v) in enumerate(layers.items(),1):
                        x=np.full(z0.shape,np.nan,dtype="float32");x[mask]=v;dst.write(x,i);dst.set_band_description(i,k)
                    dst.update_tags(status=report["status"],sampling=d.attrs["sampling"],native_support_deg=".25",
                      output_grid_arcseconds="3",target_height=tag,terrain="Copernicus DSM, not bare earth",
                      score_scope="Cloudnet supported-gate liquid fraction candidate, not all-weather probability",
                      height_transfer=("below observed height range; explicitly extrapolative target" if a<150 else "height analogous to lowest requested Cloudnet gate, geographic/terrain transfer unvalidated"),
                      bounds="unknown MODEL slot score range only; not statistical or physical fog bounds",
                      conditional_on="direct model height support; no lower-layer imputation",
                      no_annual_hours="112 sparse samples, not annual or climatological hours")
                rio_copy(path,out/(name+".tif"),driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
            with rio.open(out/(name+".tif")) as r:
                if r.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")!="COG" or r.shape!=(1200,1200):raise ValueError("COG geometry")
            def avg(k):
                x=layers[k];return float(np.nanmean(x)) if np.isfinite(x).any() else None
            report["heights"][tag]=dict(bands=len(layers),coverage=avg("all112_direct_coverage"),
                supported_cells=int(np.isfinite(layers["all112_primary_mean_supported_gate_score"]).sum()),
                primary_mean_score=avg("all112_primary_mean_supported_gate_score"),
                strict_mean_score=avg("all112_strict_mean_supported_gate_score"),
                mean_total_cloud_fraction=avg("all112_mean_total_cloud_fraction"))
            (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print(json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raster",required=True);p.add_argument("--profiles",required=True);p.add_argument("--parameters",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.raster,a.profiles,a.parameters,a.out)
