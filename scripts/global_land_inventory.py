"""Actual published GLO-90 and WorldCover inventories.
Candidate source coverage, not complete land coverage or verified raster contents.
Select one deterministic tile per occupied 30x60 degree stratum plus boundary tests.
"""
import argparse,hashlib,json,pathlib
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from kiri.global_index import DEM_PATTERN,WC_PATTERN,tile_keys,tile_native_ids,wc_origin
from kiri.grid import tile_spec
from scripts.global_visibility import session,get
DEM="https://copernicus-dem-90m.s3.amazonaws.com"
WC="https://esa-worldcover.s3.eu-central-1.amazonaws.com"
def rank(label):return hashlib.sha256(("kiri-v025:"+label).encode()).hexdigest()
def run(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True);s=session()
    raw=get(s,DEM+"/tileList.txt").text
    dem=tile_keys(raw,DEM_PATTERN)
    if len(dem)<10000:raise ValueError(f"unexpected GLO90 tile count {len(dem)}")
    (out/"copernicus_tileList.txt").write_text(raw)
    keys=[];token=None
    for i in range(20):
        p={"list-type":"2","prefix":"v200/2021/map/","max-keys":"1000"}
        if token:p["continuation-token"]=token
        root=ET.fromstring(get(s,WC,params=p).content)
        keys.extend(e.text for e in root.findall(".//{*}Key") if e.text)
        token=root.findtext(".//{*}NextContinuationToken")
        if not token:break
    else:raise RuntimeError("WorldCover inventory pagination cap")
    wc=set(tile_keys("\n".join(keys),WC_PATTERN))
    if len(wc)<2000:raise ValueError(f"unexpected WorldCover inventory {len(wc)}")
    (out/"worldcover_keys.txt").write_text("\n".join(keys))
    rows=[];mask=np.zeros(721*1440,bool);joint=np.zeros_like(mask)
    for w,south in dem:
        spec=tile_spec(w,south,3);has=wc_origin(w,south) in wc
        ids=tile_native_ids(w,south);mask[ids]=True
        if has:joint[ids]=True
        rows.append(dict(tile_id=spec["id"],west=w,south=south,worldcover_available=has,
            stratum=f"{(south+90)//30}:{(w+180)//60}",native_columns=len(ids),nominal_output_cells=1200**2))
    d=pd.DataFrame(rows).sort_values(["south","west"])
    d.to_csv(out/"global_dem_tile_index.csv.gz",index=False)
    cols=np.flatnonzero(mask);np.save(out/"global_dem_native_column_ids.npy",cols)
    compatible=d[d.worldcover_available].copy();compatible["rank"]=compatible.tile_id.map(rank)
    pick=compatible.sort_values("rank").groupby("stratum",sort=True).head(1).copy()
    # Stress cases are decided from geometry/metadata alone, not fog scores.
    extra=[]
    for name,keep in [("dateline_east",compatible.west.eq(179)),("dateline_west",compatible.west.eq(-180)),
        ("high_latitude",compatible.south.ge(75)),("southern_high_latitude",compatible.south.le(-55))]:
        q=compatible[keep]
        if len(q):extra.append(q.sort_values("rank").head(1).assign(selection=name))
    pick=pick.assign(selection="stratified_hash")
    if extra:pick=pd.concat([pick,*extra],ignore_index=True).drop_duplicates("tile_id")
    pick=pick.sort_values(["south","west"]).reset_index(drop=True)
    pick.to_csv(out/"pilot_tile_plan.csv",index=False)
    report=dict(status="actual_source_inventory_not_global_product",dem_tiles=len(d),worldcover_tiles=len(wc),
        joint_metadata_tiles=len(compatible),dem_tiles_without_worldcover=int((~d.worldcover_available).sum()),
        dem_native_columns=int(mask.sum()),joint_native_columns=int(joint.sum()),
        nominal_joint_grid_cells=int(compatible.nominal_output_cells.sum()),planned_pilot_tiles=len(pick),
        pilot_by_stratum=pick.groupby("stratum").size().astype(int).to_dict(),
        note="Inventory tile footprints include ocean; WorldCover object availability is not pixel coverage. Antarctic/polar gaps explicit. DSM is not bare earth. No inference of land area from nominal grid count.")
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if len(pick)<10:raise RuntimeError("insufficient stratified pilot")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);run(p.parse_args().out)
