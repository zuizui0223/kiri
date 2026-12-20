"""Generate model-only 3 arcsecond diagnostic COGs on real Copernicus DSM and WorldCover.
These are NOT calibrated fog products. WorldCover water/nodata excluded separately.
"""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
import xarray as xr
import rasterio as rio
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling
from rasterio.shutil import copy as rio_copy
from kiri.grid import tile_spec
from kiri.tile_query import query
from kiri.temporal import LiquidSummary
from scripts.japan_weather_pilot import get

# Use the standard angular grid, not nominal metres.
TH=(.001,.01,.05)
AGL=(.2,30.)
LAND_CLASSES=(10,20,30,40,50,60,70,90,95,100)
def coord_name(w,s):
    return f"{'N' if s>=0 else 'S'}{abs(s):02d}{'E' if w>=0 else 'W'}{abs(w):03d}"
def urls(w,s):
    dem=f"Copernicus_DSM_COG_30_{'N' if s>=0 else 'S'}{abs(s):02d}_00_{'E' if w>=0 else 'W'}{abs(w):03d}_00_DEM"
    wc=coord_name(w//3*3,s//3*3)
    return (f"https://copernicus-dem-90m.s3.amazonaws.com/{dem}/{dem}.tif",
            f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{wc}_Map.tif")

def terrain(w,s,spec):
    demurl,wcurl=urls(w,s);aff=Affine(*spec["transform"]);n=spec["width"]
    args=dict(crs="EPSG:4326",transform=aff,width=n,height=n)
    with tempfile.TemporaryDirectory() as t:
        # DEM tile small; download actual source once. Reproject rather than assume
        # Copernicus grid is pixel-area registered or has 1200 columns.
        p=pathlib.Path(t)/"source.tif";p.write_bytes(get(demurl).content)
        with rio.open(p) as f,WarpedVRT(f,**args,dtype="float32",nodata=np.nan,resampling=Resampling.bilinear) as v:
            elev=v.read(1)
            meta=dict(dem_source_shape=list(f.shape),dem_source_transform=list(f.transform),dem_source_crs=str(f.crs))
        with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY=3,GDAL_HTTP_RETRY_DELAY=1):
            with rio.open(wcurl) as f,WarpedVRT(f,**args,dtype="uint8",nodata=0,resampling=Resampling.mode) as v:
                landcover=v.read(1)
    land=np.isin(landcover,LAND_CLASSES)
    if not land.any():raise ValueError("no classified non-water land")
    valid=land&np.isfinite(elev)&(elev>-500)&(elev<9000)
    if valid.sum()/land.sum()<.8:raise ValueError("insufficient source DSM coverage on land")
    meta.update(dem_url=demurl,worldcover_url=wcurl,land_cells=int(land.sum()),terrain_supported_cells=int(valid.sum()),
        land_classes=list(LAND_CLASSES),land_mask="WorldCover 2021 modal class; water and nodata excluded; small features may be lost")
    return elev,landcover,land,valid,meta

def process(d,tile,out):
    w,s=tile["west"],tile["south"];spec=tile_spec(w,s,3);n=spec["width"]
    elev,lc,land,valid,meta=terrain(w,s,spec)
    row,col=np.nonzero(valid)
    lat=s+1-(row+.5)/n;lon=w+(col+.5)/n;z=elev[valid].astype(float)
    # Both source and query grid use explicit geographic coordinates.
    key={(int(round(a*4)),int(round(b*4))):i for i,(a,b) in enumerate(zip(d.lat.values,d.lon.values))}
    iy=np.floor(lat*4+.5).astype(int);ix=np.floor(lon*4+.5).astype(int)
    tile_cols={k:v for k,v in key.items() if 4*s<=k[0]<=4*(s+1) and 4*w<=k[1]<=4*(w+1)}
    ids=np.full(len(z),-1,int)
    for (y,x),c in tile_cols.items():ids[(iy==y)&(ix==x)]=c
    if np.any(ids<0):raise ValueError("missing native column")
    groups={int(c):np.flatnonzero(ids==c) for c in np.unique(ids)}
    slots=len(d.time);months=pd.DatetimeIndex(d.time.values).month
    periods={"all48":np.ones(slots,bool),"JJA12":np.isin(months,[6,7,8]),"DJF12":np.isin(months,[12,1,2])}
    # Keep one height and a few period/threshold accumulators; never write dense time by 90m cube.
    layers={"surface_DSM_m":z.astype("float32"),"WorldCover_2021_class":lc[valid],"native_column_id":ids}
    report={"region":tile["region"],"tile_id":spec["id"],**meta,
        "native_columns":len(groups),"periods":{},"status":"sampled_model_liquid_diagnostic_not_fog_probability"}
    H=d.height_gpm.values;L=d.gridmean_lwc_g_m3.values
    for a in AGL:
        sums={p:LiquidSummary((len(z),),TH) for p in periods}
        paired=np.zeros(len(z),dtype="uint32");discord=np.zeros((len(TH),len(z)),dtype="uint32")
        for t in range(slots):
            fine=np.full(len(z),np.nan,dtype="float32");coarse=fine.copy()
            for c,idx in groups.items():
                h=H[t,:,c][::-1];v=L[t,:,c][::-1]
                fine[idx]=query(h,v,z[idx]+a)
                if a==AGL[0]:coarse[idx]=query(h,v,np.array([np.median(z[idx])+a]))[0]
            for p,use in periods.items():
                if use[t]:sums[p].update(fine)
            if a==AGL[0]:
                ok=np.isfinite(fine)&np.isfinite(coarse);paired+=ok
                for k,v in enumerate(TH):discord[k]+=ok&((fine>=v)!=(coarse>=v))
        tag=str(a).replace(".","p")+"m_above_DSM"
        for p,acc in sums.items():
            f=acc.finish()
            for k in ("valid_slots","coverage","mean_lwc"):layers[f"{p}_{tag}_{k}"]=f[k].astype("float32")
            for k,v in enumerate(TH):
                for name in ("exceedance_fraction_valid","exceedance_lower","exceedance_upper"):
                    layers[f"{p}_{tag}_{name}_{v:g}"]=f[name][k].astype("float32")
            report["periods"][p+"_"+tag]={"scheduled_slots":int(f["scheduled_slots"]),"mean_coverage_on_valid_DSM":float(f["coverage"].mean())}
        if a==AGL[0]:
            layers["paired_slots_fine_vs_tile_column_median_DSM"]=paired
            for k,v in enumerate(TH):
                layers[f"paired_disagreement_{v:g}"]=np.divide(discord[k],paired,out=np.full(len(z),np.nan),where=paired>0).astype("float32")
            report["paired_cell_slots"]=int(paired.sum())
            report["threshold_disagreement"]={str(v):float(discord[k].sum()/paired.sum()) if paired.sum() else None for k,v in enumerate(TH)}
    out.mkdir(parents=True,exist_ok=True);name=spec["id"]+"_model_liquid_diagnostic"
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"tile.tif"
        with rio.open(p,"w",driver="GTiff",width=n,height=n,count=len(layers),dtype="float32",crs=spec["crs"],
                     transform=Affine(*spec["transform"]),nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate") as f:
            for i,(k,v) in enumerate(layers.items(),1):
                x=np.full((n,n),np.nan,dtype="float32");x[valid]=v;f.write(x,i);f.set_band_description(i,k)
            f.update_tags(status=report["status"],native_atmospheric_support_deg=".25",output_grid_arcseconds="3",
              terrain="Copernicus GLO-90 DSM includes vegetation/buildings; not bare-earth",
              attribution="Contains modified Copernicus DEM GLO-90 and ESA WorldCover 2021 data",
              sampling=d.attrs["sampling"],vertical_datum="approximate geopotential vs EGM2008 orthometric height; not aligned",
              mask=meta["land_mask"],time_warning="48 samples not annual climatology; JJA/DJF each 12 slots")
        rio_copy(p,out/(name+".tif"),driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
    with rio.open(out/(name+".tif")) as f:
        if f.shape!=(1200,1200) or f.transform!=Affine(*spec["transform"]) or f.tags(ns="IMAGE_STRUCTURE").get("LAYOUT")!="COG":raise ValueError("output COG grid/layout audit failed")
        report.update(cog_bands=f.count,cog_layout="COG",bounds=list(f.bounds),output_grid_arcseconds=3)
    (out/(name+".json")).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--profiles",required=True);p.add_argument("--index",type=int,required=True);p.add_argument("--out",required=True);a=p.parse_args()
    tiles=json.loads(pathlib.Path(a.config).read_text())
    if not 0<=a.index<len(tiles):raise ValueError("tile index")
    with xr.open_dataset(a.profiles) as d:process(d,tiles[a.index],pathlib.Path(a.out))
