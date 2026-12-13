"""Acquire GSI elevation PNG tiles and derive terrain covariates on a metric grid.
GSI source encoding: https://maps.gsi.go.jp/development/demtile.html
Default pilot: mountainous Yuzawa/Tsunan, Niigata; arbitrary AOI, not event-selected.
"""
import argparse, io, json, math, pathlib, time, urllib.request, urllib.error
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
import rasterio as rio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling, transform_bounds
from pyproj import Transformer

AOI=(138.70,36.82,138.91,37.00)
ORIGIN=20037508.342789244
SOURCE="https://cyberjapandata.gsi.go.jp/xyz"
def decode(rgb):
    a=np.asarray(rgb,dtype=np.int32)
    if a.shape!=(256,256,3): raise ValueError("unexpected GSI tile size")
    v=a[:,:,0]*65536+a[:,:,1]*256+a[:,:,2]
    return np.where(v==8388608,np.nan,np.where(v>8388608,v-16777216,v)*.01).astype("float32")

def tile_bounds(bbox,z):
    w,s,e,n=bbox
    def xy(lon,lat):
        return ((lon+180)/360*2**z, (1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*2**z)
    x0,y0=xy(w,n);x1,y1=xy(e,s)
    return math.floor(x0),math.floor(y0),math.floor(x1),math.floor(y1)

def fetch_tile(layer,z,x,y,cache):
    key=f"{layer}/{z}/{x}/{y}.png"
    p=cache/key
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        for i in range(3):
            try:
                with urllib.request.urlopen(SOURCE+"/"+key,timeout=30) as r: raw=r.read()
                # Verify before caching; no fabricated fallback.
                with Image.open(io.BytesIO(raw)) as im: im.verify()
                p.write_bytes(raw);break
            except urllib.error.HTTPError as e:
                if e.code==404:return None,key
                if i==2:raise
                time.sleep(1+i)
            except (OSError,TimeoutError):
                if i==2:raise
                time.sleep(1+i)
        time.sleep(.08)
    with Image.open(p) as im: return decode(im.convert("RGB")),key

def aligned_grid(bbox,res,coarse=2000):
    if coarse%res:raise ValueError("fine resolution must divide 2000 m")
    w,s,e,n=bbox; epsg=32600+int(((w+e)/2+180)//6)+1
    tr=Transformer.from_crs(4326,epsg,always_xy=True)
    xy=[tr.transform(lon,lat) for lon in (w,e) for lat in (s,n)]
    x0=math.floor(min(x[0] for x in xy)/coarse)*coarse
    y0=math.floor(min(x[1] for x in xy)/coarse)*coarse
    x1=math.ceil(max(x[0] for x in xy)/coarse)*coarse
    y1=math.ceil(max(x[1] for x in xy)/coarse)*coarse
    return epsg,from_origin(x0,y1,res,res),int((y1-y0)/res),int((x1-x0)/res)

def terrain_fields(dem,res):
    valid=np.isfinite(dem)
    a=np.where(valid,dem,0).astype("float64")
    # central derivative only; do not interpolate missing data.
    drow,dcol=np.gradient(dem.astype("float64"),res)
    slope=np.degrees(np.arctan(np.hypot(drow,dcol)))
    # downhill azimuth clockwise from north. Flat aspect undefined.
    aspect=np.mod(np.degrees(np.arctan2(-dcol,drow))+360,360)
    aspect=np.where(np.isfinite(slope)&(slope>.01),aspect,np.nan)
    out={"elev_m":dem,"slope_deg":slope,"aspect_deg":aspect}
    for radius in (100,500,2000):
        size=2*int(round(radius/res))+1
        den=uniform_filter(valid.astype(float),size=size,mode="constant",cval=0)
        num=uniform_filter(a,size=size,mode="constant",cval=0)
        mean=np.divide(num,den,out=np.full_like(num,np.nan),where=den>=.95)
        tpi=dem-mean
        out[f"tpi_{radius}m"]=tpi
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True)
    p.add_argument("--bbox",default=",".join(map(str,AOI)))
    p.add_argument("--res",type=int,choices=[5,10,20],default=10)
    p.add_argument("--layer",choices=["dem_png","dem5a_png","dem5b_png","dem5c_png"],default="dem_png")
    p.add_argument("--min-dem-coverage",type=float,default=.95,help="islands may include ocean/no-data; no imputation")
    a=p.parse_args()
    if not 0<a.min_dem_coverage<=1:raise ValueError("invalid coverage threshold")
    if a.res==5 and a.layer=="dem_png":raise ValueError("10m source cannot justify 5m grid")
    bbox=tuple(map(float,a.bbox.split(",")));out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    epsg,tr,h,w=aligned_grid(bbox,a.res)
    # Add a 2.2 km halo so TPI at the target edge uses real surroundings.
    halo=math.ceil(2200/a.res)
    from affine import Affine
    ht=tr*Affine.translation(-halo,-halo); hh=h+2*halo;ww=w+2*halo
    from rasterio.transform import array_bounds
    bounds=array_bounds(hh,ww,ht)
    geo=transform_bounds(epsg,4326,*bounds,densify_pts=21)
    z=14 if a.layer=="dem_png" else 15
    x0,y0,x1,y1=tile_bounds(geo,z)
    nx=x1-x0+1;ny=y1-y0+1
    if nx*ny>500:raise ValueError("pilot capped at 500 tiles; partition AOI")
    mosaic=np.full((ny*256,nx*256),np.nan,dtype="float32")
    manifest={"source":SOURCE,"layer":a.layer,"zoom":z,"target_grid_m":a.res,
              "crs":f"EPSG:{epsg}","requested_bbox":bbox,"tiles":[]}
    for y in range(y0,y1+1):
        for x in range(x0,x1+1):
            tile,key=fetch_tile(a.layer,z,x,y,out/"cache")
            manifest["tiles"].append({"key":key,"available":tile is not None})
            if tile is not None:mosaic[(y-y0)*256:(y-y0+1)*256,(x-x0)*256:(x-x0+1)*256]=tile
    scale=2*ORIGIN/(2**z);srctr=from_origin(-ORIGIN+x0*scale,ORIGIN-y0*scale,scale/256,scale/256)
    dem=np.full((hh,ww),np.nan,dtype="float32")
    reproject(mosaic,dem,src_transform=srctr,src_crs="EPSG:3857",src_nodata=np.nan,
              dst_transform=ht,dst_crs=f"EPSG:{epsg}",dst_nodata=np.nan,resampling=Resampling.bilinear)
    target=dem[halo:halo+h,halo:halo+w]
    manifest["dem_coverage"]=float(np.isfinite(target).mean())
    (out/"terrain_manifest.json").write_text(json.dumps(manifest,indent=2))
    if manifest["dem_coverage"]<a.min_dem_coverage:raise RuntimeError("insufficient DEM coverage")
    fields=terrain_fields(dem,a.res)
    with rio.open(out/"terrain.tif","w",driver="GTiff",height=h,width=w,count=len(fields),
                  dtype="float32",crs=f"EPSG:{epsg}",transform=tr,nodata=np.nan,
                  compress="deflate",tiled=True) as dst:
        for i,(name,v) in enumerate(fields.items(),1):
            dst.write(v[halo:halo+h,halo:halo+w].astype("float32"),i);dst.set_band_description(i,name)
        dst.update_tags(source=SOURCE,source_layer=a.layer,tpi_window="square halfwidth m",
                        note="terrain covariates only; not fog observations")
    manifest.update(status="actual_GSI_DEM_and_terrain",height=h,width=w,
                    elevation_percentiles_m=np.nanpercentile(target,[0,5,50,95,100]).tolist())
    (out/"terrain_manifest.json").write_text(json.dumps(manifest,indent=2));print(json.dumps({k:v for k,v in manifest.items() if k!="tiles"},indent=2))
if __name__=="__main__":main()
