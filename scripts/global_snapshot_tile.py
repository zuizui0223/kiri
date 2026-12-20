"""Any jointly inventoried 1-degree tile -> 3 arcsec snapshot-score COG.
No per-tile atmospheric downloads; use globally cached native columns.
"""
import argparse,json,pathlib,tempfile,traceback,time
import numpy as np
import pandas as pd
import rasterio as rio
import xarray as xr
from affine import Affine
from rasterio.shutil import copy as rio_copy
from kiri.grid import tile_spec
from kiri.global_index import native_ids,tile_native_ids
from kiri.tile_query import query
from kiri.cover_score import predict_cover
from scripts.global_tile_pilot import terrain
from scripts.cover_score_tile import Summary
from scripts.global_cover_snapshot import SCHEDULE

def process(row,paths,pars,out):
    w,s=int(row.west),int(row.south);spec=tile_spec(w,s,3);n=spec["width"]
    elev,lc,land,valid,meta=terrain(w,s,spec)
    rr,cc=np.nonzero(valid);lon=w+(cc+.5)/n;lat=s+1-(rr+.5)/n
    ids=native_ids(lon,lat);needed=tile_native_ids(w,s)
    if not set(np.unique(ids))<=set(needed):raise ValueError("native tile ID mismatch")
    H=[];C=[];times=[]
    for p in paths:
        with xr.open_dataset(p) as d:
            x=d.sel(column=needed);H.append(x.height_gpm.values);C.append(x.total_cloud_fraction.values);times.append(np.datetime64(x.time.values,"ns"))
    if not np.array_equal(times,SCHEDULE):raise ValueError("snapshot times")
    H=np.stack(H);C=np.stack(C);z=elev[valid].astype(float)
    groups={int(c):np.flatnonzero(ids==c) for c in np.unique(ids)}
    bands={"surface_DSM_m":z.astype("float32"),"WorldCover_2021_class":lc[valid].astype("float32"),
           "stable_native_column_id":ids.astype("float32")}
    report=dict(status="snapshot_model_score_not_fog_probability",tile=spec["id"],**meta,columns=len(groups),slots=len(times),heights={})
    for offset in (.2,150.):
        tag=str(offset).replace(".","p")+"m_above_DSM"
        names=Summary(1);names.update(np.array([.5]),np.array([.5]),np.array([.5]))
        layers={k:np.full(len(z),np.nan,dtype="float32") for k in names.bands()}
        for cid,ix in groups.items():
            j=np.searchsorted(needed,cid)
            if j>=len(needed) or needed[j]!=cid:raise ValueError("missing column")
            heights,inv=np.unique(z[ix]+offset,return_inverse=True);acc=Summary(len(heights))
            for t in range(len(times)):
                c=query(H[t,:,j][::-1],C[t,:,j][::-1],heights,max_gap=250.)
                c=np.where((c>=0)&(c<=1),c,np.nan)
                acc.update(c,predict_cover(c,pars["primary"]["parameters"]),predict_cover(c,pars["strict"]["parameters"]))
            for k,v in acc.bands().items():layers[k][ix]=v[inv]
        for k,v in layers.items():bands[tag+"_"+k]=v
        v=layers["primary_mean_supported_gate_score"]
        report["heights"][tag]=dict(coverage=float(layers["direct_coverage"].mean()),supported_cells=int(np.isfinite(v).sum()),
             mean_primary_score=float(np.nanmean(v)) if np.isfinite(v).any() else None)
    dest=out/(spec["id"]+"_global_snapshot_score.tif")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"tile.tif"
        with rio.open(p,"w",driver="GTiff",height=n,width=n,count=len(bands),dtype="float32",crs=spec["crs"],
                      transform=Affine(*spec["transform"]),nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate") as f:
            for i,(k,v) in enumerate(bands.items(),1):
                a=np.full((n,n),np.nan,dtype="float32");a[valid]=v;f.write(a,i);f.set_band_description(i,k)
            f.update_tags(status=report["status"],native_atmospheric_support_deg=".25",output_grid_arcseconds="3",
                terrain="Copernicus GLO-90 DSM, not bare earth; ESA WorldCover 2021 mask",
                attribution="Contains modified Copernicus DEM GLO-90 and ESA WorldCover 2021 data",
                sampling="2024 Jan 1 00/06/12/18 UTC only",native_ids="(round((lat+90)*4))*1440 + round(lon*4) mod 1440",
                score_scope="frozen Cloudnet supported-gate candidate; .2m extrapolative target; no global or near-ground calibration",
                bounds="missing model slots only; not physical fog probability intervals",
                height="approximate model geopotential vs DSM orthometric; no below-lowest extrapolation")
        rio_copy(p,dest,driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
    with rio.open(dest) as f:
        if f.shape!=(1200,1200) or f.transform!=Affine(*spec["transform"]) or f.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")!="COG":raise ValueError("COG audit")
        report["bands"]=f.count
    report["bytes"]=dest.stat().st_size
    (out/(spec["id"]+".json")).write_text(json.dumps(report,indent=2,allow_nan=False));return report

def run(index,profiles,parameters,out,shard):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=sorted(pathlib.Path(profiles).glob("snapshot_*.nc"))
    if len(p)!=4:raise ValueError("four complete snapshot files required")
    plan=pd.read_csv(pathlib.Path(index)/"pilot_tile_plan.csv");pars=json.loads(pathlib.Path(parameters).read_text())["cases"]
    rows=[]
    for r in plan.iloc[shard::8].itertuples():
        start=time.perf_counter()
        try:q=process(r,p,pars,out);q.update(result="ok")
        except Exception as e:q=dict(tile=r.tile_id,result="failed",error=repr(e),traceback=traceback.format_exc())
        q["elapsed_s"]=time.perf_counter()-start;rows.append(q)
        (out/"ledger.json").write_text(json.dumps(rows,indent=2));print(json.dumps({k:v for k,v in q.items() if k!="traceback"}),flush=True)
    report=dict(status="stratified_global_snapshot_tile_pilot",shard=shard,planned=len(rows),successful=sum(q["result"]=="ok" for q in rows),
                bytes=sum(q.get("bytes",0) for q in rows),supported_terrain_cells=sum(q.get("terrain_supported_cells",0) for q in rows))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if not rows or not any(q["result"]=="ok" for q in rows):raise RuntimeError("no successful tiles in shard")
def combine(root,index,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=sorted(pathlib.Path(root).rglob("ledger.json"))
    if len(p)!=8:raise ValueError("eight tile shard ledgers required")
    rows=[r for f in p for r in json.loads(f.read_text())]
    plan=pd.read_csv(pathlib.Path(index)/"pilot_tile_plan.csv")
    if len(rows)!=len(plan) or {r["tile"] for r in rows}!=set(plan.tile_id):raise ValueError("incomplete tile audit")
    ok=[r for r in rows if r["result"]=="ok"];bad=[r for r in rows if r["result"]!="ok"]
    report=dict(status="global_inventory_stratified_snapshot_pilot_not_global_raster_release",
      planned=len(rows),successful=len(ok),failed=[dict(tile=r["tile"],error=r["error"]) for r in bad],
      supported_terrain_cells=sum(r["terrain_supported_cells"] for r in ok),bytes=sum(r["bytes"] for r in ok),
      tiles=[dict(tile=r["tile"],heights=r["heights"],cells=r["terrain_supported_cells"],bytes=r["bytes"]) for r in ok])
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if len(ok)<.8*len(rows):raise RuntimeError("insufficient global pilot coverage")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--index",required=True);p.add_argument("--profiles");p.add_argument("--parameters");p.add_argument("--out",required=True);p.add_argument("--shard",type=int);p.add_argument("--combine-root");a=p.parse_args()
    if a.combine_root:combine(a.combine_root,a.index,a.out)
    elif a.profiles and a.parameters and a.shard is not None and 0<=a.shard<8:run(a.index,a.profiles,a.parameters,a.out,a.shard)
    else:raise ValueError("invalid arguments")
