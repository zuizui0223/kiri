"""V0.32 terrain context of all pinned 2021 pair-plan sites.
Acquire actual Copernicus GLO-90 DSM tiles, geodesic 250m samples to 5km,
no fog outcomes used in feature acquisition. No interpolation across absent tiles.
"""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
import rasterio as rio
from pyproj import Geod,Transformer
from scripts.global_tile_pilot import urls
from scripts.global_visibility import session,get
from kiri.local_relief import offsets,summarize
def run(plan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(pathlib.Path(plan)/"station_plan.csv",dtype={"id":str})
    if p.id.duplicated().any() or len(p)!=240:raise ValueError("wrong frozen plan")
    x,y,r=offsets();az=np.rad2deg(np.arctan2(x,y))
    geod=Geod(ellps="WGS84");rows=[]
    for q in p.itertuples(index=False):
        lon,lat,_=geod.fwd(np.full(len(r),q.LON),np.full(len(r),q.LAT),az,r)
        for j in range(len(r)):
            rows.append((q.id,j,float(lon[j]),float(lat[j])))
    points=pd.DataFrame(rows,columns=["id","idx","lon","lat"])
    points["west"]=np.floor(points.lon).astype(int);points["south"]=np.floor(points.lat).astype(int)
    points["z"]=np.nan;ledger=[]
    with session() as s,tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/"dem.tif"
        for (w,b),g in points.groupby(["west","south"]):
            url,_=urls(int(w),int(b));rec=dict(west=int(w),south=int(b),url=url,points=len(g),status="failed")
            try:
                path.write_bytes(get(s,url).content)
                with rio.open(path) as ds:
                    if ds.count<1 or ds.crs is None:raise ValueError("invalid DSM raster")
                    trans=Transformer.from_crs("EPSG:4326",ds.crs,always_xy=True)
                    a,c=trans.transform(g.lon.to_numpy(),g.lat.to_numpy())
                    vals=[]
                    for v in ds.sample(zip(a,c),indexes=1,masked=True):
                        vals.append(np.nan if np.ma.is_masked(v[0]) else float(v[0]))
                    vals=np.asarray(vals,float)
                    inside=(a>=ds.bounds.left)&(a<ds.bounds.right)&(c>ds.bounds.bottom)&(c<=ds.bounds.top)
                    vals=np.where(inside&np.isfinite(vals)&(vals>=-500)&(vals<9000),vals,np.nan)
                    points.loc[g.index,"z"]=vals
                    rec.update(status="ok",valid=int(np.isfinite(vals).sum()),crs=str(ds.crs),shape=list(ds.shape))
            except Exception as e:rec["error"]=repr(e)
            ledger.append(rec);(out/"source_ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps(rec),flush=True)
    features=[]
    for q in p.itertuples(index=False):
        g=points[points.id.eq(q.id)].sort_values("idx");z=g.z.to_numpy()
        if not np.array_equal(g.idx,np.arange(len(r))):raise ValueError("missing planned point")
        center=float(z[r==0][0]);delta=center-q.elevation_m
        a=dict(STATION=q.id,lon=q.LON,lat=q.LAT,station_elevation_m=q.elevation_m,dsm_center_m=center,
               dsm_minus_station_elevation_m=delta,center_agreement=bool(np.isfinite(delta) and abs(delta)<=100))
        a.update(summarize(z,r,center));features.append(a)
    f=pd.DataFrame(features);f.to_csv(out/"terrain_features.csv.gz",index=False)
    valid=f.center_agreement&f.tpi_3000m.notna()
    report=dict(status="actual_local_dsm_features_not_valley_fog_retrieval",planned_stations=len(p),source_tiles=len(ledger),
      successful_source_tiles=sum(x["status"]=="ok" for x in ledger),primary_supported_stations=int(valid.sum()),
      center_agreement_stations=int(f.center_agreement.sum()),valid_tpi={str(n):int(f[f"tpi_{n}m"].notna().sum()) for n in (1000,3000,5000)},
      note="Geodesic lattice samples nearest native DSM cells; includes buildings/canopy and potentially water in coastal neighborhoods. Not bare-earth or measured drainage.")
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if valid.sum()<.6*len(p):raise RuntimeError("insufficient primary terrain support")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--plan",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.plan,a.out)
