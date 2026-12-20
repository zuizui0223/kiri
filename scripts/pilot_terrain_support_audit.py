"""V0.65 — replay direct support; map missing reasons and archived-neighbor analogues.

No new atmospheric reads, no fitted classifier or filling of original scores.
"""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
import rasterio as rio
import xarray as xr
from rasterio.shutil import copy as rio_copy
from kiri.terrain_height_support import REASONS,classify,archived_neighbors,mix_neighbors
from kiri.point_score_raster import point_fields
from kiri.satellite_metrics import solar_elevation
from scripts.multiyear_pilot_profiles import SCHEDULE

EXTRA=("scheduled_night_slots","direct_coverage","neighbor_only_coverage","direct_or_archived_neighbor_availability",
       "still_unresolved_coverage","archived_neighbor_stencil_fraction","neighbor_mean_cloud_fraction",
       "neighbor_mean_gridmean_lwc_g_m3","neighbor_lwc_ge001_fraction","neighbor_mean_center_distance_km",
       "neighbor_mean_eligible_columns","neighbor_mean_lwc_range_g_m3")
def summary(z,layers,mask):
    r=dict(cells=int(mask.sum()))
    if not mask.any():return r
    a=layers["direct_coverage"][mask];b=layers["neighbor_only_coverage"][mask]
    r.update(mean_direct_coverage=float(a.mean()),mean_neighbor_only_coverage=float(b.mean()),
      mean_combined_availability=float((a+b).mean()),mean_still_unresolved=float(layers["still_unresolved_coverage"][mask].mean()),
      no_direct_cells=int((a==0).sum()),no_direct_with_neighbor_cells=int(((a==0)&(b>0)).sum()),
      direct_ge80_cells=int((a>=.8).sum()),combined_ge80_cells=int((a+b>=.8).sum()),
      complete_archived_stencil_cells=int((layers["archived_neighbor_stencil_fraction"][mask]==1).sum()),
      mean_archived_stencil_fraction=float(layers["archived_neighbor_stencil_fraction"][mask].mean()),
      mean_reason_fractions={k:float(layers[k+"_fraction"][mask].mean()) for k in REASONS})
    for k in ("neighbor_mean_center_distance_km","neighbor_mean_gridmean_lwc_g_m3","neighbor_mean_cloud_fraction"):
        x=layers[k][mask];r[k]=float(np.nanmean(x)) if np.isfinite(x).any() else None
    return r

def run(raster,profiles,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    with rio.open(raster) as f,xr.open_dataset(profiles) as d:
        def read(k):return f.read(f.descriptions.index(k)+1)
        z0=read("surface_DSM_m");id0=read("native_column_id")
        mask=np.isfinite(z0)&np.isfinite(id0);z=z0[mask].astype(float);ids=id0[mask].astype(int)
        if not len(z) or not np.array_equal(id0[mask],ids) or (ids<0).any() or (ids>=d.sizes["column"]).any():raise ValueError("native IDs")
        rr,cc=np.nonzero(mask);lon=f.transform.c+(cc+.5)*f.transform.a;lat=f.transform.f+(rr+.5)*f.transform.e
        if f.crs.to_epsg()!=4326 or np.any(abs(lat-d.lat.values[ids])>.125001) or np.any(abs((lon-d.lon.values[ids]+180)%360-180)>.125001):raise ValueError("grid alignment")
        if not np.array_equal(d.time.values,SCHEDULE) or d.sizes["column"]!=150:raise ValueError("source identity")
        old=read("all_direct_coverage")[mask];oldn=read("all_supported_night_slots")[mask];oldslots=read("all_scheduled_night_slots")[mask]
        oldscore=read("all_mean_supported_score")[mask]
        if not np.isfinite(old).all() or not np.array_equal(np.isfinite(oldscore),oldn>0):raise ValueError("old support contract")
        H=d.height_gpm.values;RH=d.relative_humidity_water.values;C=d.total_cloud_fraction.values;L=d.gridmean_lwc_g_m3.values;G=d.approx_model_ground_gpm.values
        times=pd.DatetimeIndex(d.time.values)
        layers={"surface_DSM_m":z.astype("float32"),"native_column_id":ids.astype("float32")}
        for k in EXTRA+tuple(x+"_fraction" for x in REASONS):layers[k]=np.full(len(z),np.nan,np.float32)
        for j in np.unique(ids):
            ix=np.flatnonzero(ids==j);target,inv=np.unique(z[ix]+2.,return_inverse=True)
            n=len(target);counts=np.zeros((len(REASONS),n),np.uint16)
            extra=np.zeros(n,np.uint16);wet=np.zeros(n,np.uint16)
            sums=np.zeros((5,n),float);slots=0
            neighbors,dist,expected=archived_neighbors(d.lat.values,d.lon.values,int(j))
            # Keep all present adjacent native columns, including incomplete
            # stencil at archive edge; weights are center-to-center distances.
            night=np.array([float(solar_elevation(t,float(d.lon.values[j]),float(d.lat.values[j])))<=-5 for t in times])
            for t in np.flatnonzero(night):
                slots+=1
                r,v=classify(H[t,:,j][::-1],RH[t,:,j][::-1],C[t,:,j][::-1],L[t,:,j][::-1],G[t,j],target)
                for k in range(len(REASONS)):counts[k]+=r==k
                miss=np.flatnonzero(r>=2)
                if not len(miss) or not len(neighbors):continue
                h=target[miss]
                vals=[point_fields(H[t,:,c][::-1],RH[t,:,c][::-1],C[t,:,c][::-1],L[t,:,c][::-1],G[t,c],h) for c in neighbors]
                nv,nc,nd,spread=mix_neighbors(vals,dist,len(miss))
                ok=nc>0;mi=miss[ok]
                extra[mi]+=1;wet[mi]+=nv[ok,2]>=.01
                sums[:,mi]+=np.stack([nv[ok,1],nv[ok,2],nd[ok],nc[ok],spread[ok]])
            if slots<=0 or np.any(counts.sum(axis=0)!=slots):raise ValueError("night support partition")
            direct=counts[:2].sum(axis=0)
            if np.any(direct+extra>slots):raise ValueError("availability overlap")
            if not np.array_equal(direct[inv],oldn[ix]) or not np.all(oldslots[ix]==slots) or not np.allclose(direct[inv]/slots,old[ix],rtol=0,atol=1e-7):raise ValueError("V0.62 support replay mismatch")
            div=lambda a:np.divide(a,extra,out=np.full(n,np.nan,float),where=extra>0)
            bands=dict(scheduled_night_slots=np.full(n,slots),direct_coverage=direct/slots,
                neighbor_only_coverage=extra/slots,direct_or_archived_neighbor_availability=(direct+extra)/slots,
                still_unresolved_coverage=(slots-direct-extra)/slots,
                archived_neighbor_stencil_fraction=np.full(n,len(neighbors)/expected),
                neighbor_mean_cloud_fraction=div(sums[0]),neighbor_mean_gridmean_lwc_g_m3=div(sums[1]),
                neighbor_lwc_ge001_fraction=div(wet),neighbor_mean_center_distance_km=div(sums[2]),
                neighbor_mean_eligible_columns=div(sums[3]),neighbor_mean_lwc_range_g_m3=div(sums[4]))
            bands.update({k+"_fraction":counts[i]/slots for i,k in enumerate(REASONS)})
            for k,v in bands.items():layers[k][ix]=v[inv]
        if not np.allclose(sum(layers[k+"_fraction"] for k in REASONS),1.,rtol=0,atol=2e-7):raise ValueError("raster partition")
        if not np.allclose(layers["direct_coverage"]+layers["neighbor_only_coverage"]+layers["still_unresolved_coverage"],1.,atol=2e-7,rtol=0):raise ValueError("combined identity")
        report=dict(status="sampled_terrain_support_and_neighbor_analogue_not_fog_probability",
            tile=pathlib.Path(raster).stem,source_run=49064898077,direct_replay_cells=len(z),
            groups={k:summary(z,layers,m) for k,m in [("all",np.ones(len(z),bool)),("low500",z<500),
                ("mid500",(z>=500)&(z<1500)),("high1500",z>=1500),("zero_direct",old==0)]})
        profile=dict(f.profile);profile.update(count=len(layers),dtype="float32",nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate")
        dest=out/(pathlib.Path(raster).stem.replace("_point_score_night","")+"_height_support_diagnostic.tif")
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/"tile.tif"
            with rio.open(path,"w",**profile) as dst:
                for i,(k,v) in enumerate(layers.items(),1):
                    a=np.full(z0.shape,np.nan,np.float32);a[mask]=v;dst.write(a,i);dst.set_band_description(i,k)
                dst.update_tags(status=report["status"],source_profile="V0.62 150 archived native columns/112 sampled times",
                  sampling=f.tags()["sampling"],native_support_deg=".25",output_grid_arcseconds="3",target_height="DSM+2m",
                  reasons="exclusive central-column reasons, each divided by sampled night slots",
                  neighbor="ONLY when central direct missing; same absolute height, finite adjacent full-level bracket <=250m; IDW on ARCHIVED adjacent native centers",
                  distance="native center-to-center; not exact pixel distance; missing stencil columns not fetched",
                  warning="combined availability is not direct support or probability; no neighbor fog scores, no replacement of V0.62, no transport connectivity, no annual or 90m validation")
            rio_copy(path,dest,driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
        with rio.open(dest) as r:
            if r.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")!="COG" or r.shape!=f.shape or r.transform!=f.transform or r.count!=len(layers):raise ValueError("COG identity")
            report["bands"]=r.count
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print(json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("raster","profiles","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
