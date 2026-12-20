"""Audit and improve vertical coverage on the exact V0.12 six DSM COGs.
Generate compact COGs with reasons, direct/lowest-layer proxy diagnostics.
"""
import argparse,json,pathlib,tempfile
import numpy as np
import xarray as xr
import rasterio as rio
from rasterio.shutil import copy as rio_copy
from kiri.tile_query import query
from kiri.extended_profile import query_with_reason,REASONS
from kiri.temporal import LiquidSummary
TH=(.001,.01,.05)

def process(raster,profiles,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    with rio.open(raster) as f,xr.open_dataset(profiles) as ds:
        names=list(f.descriptions);z0=f.read(names.index("surface_DSM_m")+1);c0=f.read(names.index("native_column_id")+1)
        valid=np.isfinite(z0)&np.isfinite(c0);z=z0[valid].astype(float);ids=c0[valid].astype(int)
        if not len(z) or np.any(ids<0) or np.any(ids>=ds.sizes["column"]):raise ValueError("invalid native ids")
        # Check every pixel's nearest .25-degree coordinates against pinned column.
        rr,cc=np.nonzero(valid);lon=f.transform.c+(cc+.5)*f.transform.a;lat=f.transform.f+(rr+.5)*f.transform.e
        if f.crs.to_epsg()!=4326 or np.any(abs(lat-ds.lat.values[ids])>.125001) or np.any(abs((lon-ds.lon.values[ids]+180)%360-180)>.125001):
            raise ValueError("native-column alignment mismatch")
        groups={int(c):np.flatnonzero(ids==c) for c in np.unique(ids)}
        n=len(z);H=ds.height_gpm.values;L=ds.gridmean_lwc_g_m3.values;S=ds.approx_model_ground_gpm.values
        layers={"surface_DSM_m":z,"native_column_id":ids}
        report=dict(status="vertical_support_diagnostic_not_fog_probability",cells=n,native_columns=len(groups),slots=len(ds.time),heights={})
        for a in (.2,30.):
            old=LiquidSummary((n,),TH);direct=LiquidSummary((n,),TH);proxy=LiquidSummary((n,),TH)
            reasons=np.zeros((6,n),dtype="uint16");old_in_new=0;common=0;maxdiff=0.
            target=z+a
            for t in range(len(ds.time)):
                o=np.full(n,np.nan,dtype="float32");d=o.copy();p=o.copy();reason=np.full(n,5,dtype="uint8")
                for c,ix in groups.items():
                    h=H[t,:,c][::-1];v=L[t,:,c][::-1]
                    o[ix]=query(h[:18],v[:18],target[ix])
                    d[ix],reason[ix],p[ix]=query_with_reason(h,v,S[t,c],target[ix])
                paired=np.isfinite(o)&np.isfinite(d);common+=int(paired.sum())
                old_in_new+=int((np.isfinite(o)&~np.isfinite(d)).sum())
                if paired.any():maxdiff=max(maxdiff,float(np.max(abs(o[paired]-d[paired]))))
                for code in REASONS:reasons[code]+=reason==code
                old.update(o);direct.update(d);proxy.update(p)
            if np.any(reasons.sum(axis=0)!=len(ds.time)):raise ValueError("support partition failure")
            o=old.finish();d=direct.finish();p=proxy.finish();tag=str(a).replace(".","p")+"m_above_DSM"
            # Direct interpolation remains the primary diagnostic. Proxy is
            # explicitly labelled as a sensitivity result, not extra observations.
            for k,x in [("L18_direct",o),("L36_direct",d),("L36_lowest_layer_proxy",p)]:
                for key in ("coverage","mean_lwc"):layers[f"{tag}_{k}_{key}"]=x[key].astype("float32")
                for j,thr in enumerate(TH):
                    layers[f"{tag}_{k}_exceedance_{thr:g}"]=x["exceedance_fraction_valid"][j].astype("float32")
                    if k=="L36_direct":
                        layers[f"{tag}_{k}_lower_{thr:g}"]=x["exceedance_lower"][j].astype("float32")
                        layers[f"{tag}_{k}_upper_{thr:g}"]=x["exceedance_upper"][j].astype("float32")
            for code,key in REASONS.items():layers[f"{tag}_reason_{key}_fraction"]=reasons[code]/len(ds.time)
            report["heights"][tag]=dict(
                old18_coverage=float(o["coverage"].mean()),new36_direct_coverage=float(d["coverage"].mean()),
                new36_proxy_coverage=float(p["coverage"].mean()),common_cell_slots=common,
                old_supported_but_new_missing=old_in_new,paired_max_abs_lwc_diff=maxdiff,
                reason_fraction={key:float(reasons[code].mean()/len(ds.time)) for code,key in REASONS.items()})
            if maxdiff>1e-6:raise ValueError("overlap numerical mismatch")
        stem=pathlib.Path(raster).stem.replace("_model_liquid_diagnostic","_vertical_support")
        profile=dict(f.profile);profile.update(count=len(layers),dtype="float32",nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate")
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/"tile.tif"
            with rio.open(path,"w",**profile) as dst:
                for i,(k,v) in enumerate(layers.items(),1):
                    ar=np.full(z0.shape,np.nan,dtype="float32");ar[valid]=v;dst.write(ar,i);dst.set_band_description(i,k)
                dst.update_tags(status=report["status"],native_atmospheric_support_deg=".25",output_grid_arcseconds="3",
                    vertical_datum="approximate geopotential vs DSM orthometric; not aligned",
                    terrain="same V0.12 Copernicus DSM, WorldCover mask",
                    sampling=ds.attrs["sampling"],bottom_proxy="lowest full-level representative only above approximated coarse model ground",
                    warning="model diagnostics, not calibrated fog probability; no below-ground extrapolation")
            rio_copy(path,out/(stem+".tif"),driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
        with rio.open(out/(stem+".tif")) as r:
            if r.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")!="COG":raise ValueError("not COG")
            report["cog_bands"]=r.count
        report["tile"]=stem
        (out/(stem+".json")).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raster",required=True);p.add_argument("--profiles",required=True);p.add_argument("--out",required=True);a=p.parse_args();process(a.raster,a.profiles,a.out)
