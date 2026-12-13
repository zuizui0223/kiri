"""Independent CHELSA / Copernicus sensitivity, not a WorldClim replacement.

Remote public source data only. Never write survey coordinates or sampled
survey elevations into outputs. Read only the needed climate region and DEM tiles.
"""
import concurrent.futures,hashlib,math,pathlib
import numpy as np
import pandas as pd
import requests

CHELSA="https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010/bio/"
COP="https://copernicus-dem-90m.s3.amazonaws.com/"
BIO={1:("temperature",.1,-273.15,1.,-90.,65.),
     12:("precipitation",.1,0.,1.,0.,20000.),
     15:("precip_seasonality",.1,0.,1.,0.,1000.),
     # CHELSA product documentation defines BIO17 as mean monthly
     # precipitation during the driest quarter; convert to quarter total.
     17:("precip_driest_quarter",.1,0.,3.,0.,10000.)}
MAX_TILES=100
CAP_BYTES=30_000_000

def convert_bio(k,raw,scale,offset):
    name,s,o,f,lo,hi=BIO[k]
    if not np.isclose(scale,s,rtol=1e-6,atol=1e-7) or not np.isclose(offset,o,rtol=1e-6,atol=1e-5):
        raise ValueError("unexpected CHELSA scale/offset for "+str(k))
    x=(np.asarray(raw,float)*s+o)*f
    return np.where(np.isfinite(x)&(x>=lo)&(x<=hi),x,np.nan)

def sample_climate(w):
    import rasterio
    from rasterio.windows import Window
    q=w[w.complete_weather].copy()
    q["study_region"]="british_isles"
    ledger=[]
    for k,(name,*_) in BIO.items():
        url=CHELSA+f"CHELSA_bio{k}_1981-2010_V.2.1.tif"
        q[name]=np.nan
        r=dict(variable=name,url=url,status="blocked")
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="45",
                    GDAL_HTTP_CONNECTTIMEOUT="20",GDAL_HTTP_MAX_RETRY="1",
                    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
                with rasterio.open("/vsicurl/"+url) as ds:
                    if ds.crs.to_epsg()!=4326 or ds.count!=1 or not np.allclose(ds.res,[1/120,1/120],atol=1e-7):
                        raise ValueError("unexpected native CHELSA grid")
                    ij=np.array([ds.index(x,y) for x,y in zip(q.lon,q.lat)],int)
                    if (ij<0).any() or (ij[:,0]>=ds.height).any() or (ij[:,1]>=ds.width).any():
                        raise ValueError("coordinate outside raster")
                    i,j=ij.min(axis=0);a,b=ij.max(axis=0)+1
                    if (a-i)*(b-j)>4_000_000:raise ValueError("window size cap")
                    z=ds.read(1,window=Window(j,i,b-j,a-i),masked=True)
                    raw=z.astype(float).filled(np.nan)
                    values=convert_bio(k,raw[ij[:,0]-i,ij[:,1]-j],ds.scales[0],ds.offsets[0])
                    q[name]=values
                    r.update(status="supported",valid_stations=int(np.isfinite(values).sum()),
                        native_resolution=list(ds.res),scale=float(ds.scales[0]),offset=float(ds.offsets[0]),
                        window_shape=list(raw.shape),window_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
        except Exception as exc:r["reason"]=repr(exc)[:600]
        ledger.append(r);print("ALT_CLIMATE "+__import__("json").dumps(r,allow_nan=False),flush=True)
    q=q[q.temperature.notna()&q.precipitation.notna()&q.elevation.between(-100,5000)].copy()
    return q,ledger

def cell(lon,lat):
    return math.floor(float(lon)*12),math.floor(float(lat)*12)

def tile(ix,iy):
    x,y=ix//12,iy//12
    ns=("N" if y>=0 else "S")+f"{abs(y):02d}_00"
    ew=("E" if x>=0 else "W")+f"{abs(x):03d}_00"
    return f"Copernicus_DSM_COG_30_{ns}_{ew}_DEM"

def pixel_bounds(transform,ix,iy):
    """Select pixel centers inside one fixed 5-arcminute geographic cell."""
    a,b,c,d,e,f=tuple(transform)[:6]
    if not (a>0 and e<0 and abs(b)<1e-12 and abs(d)<1e-12):raise ValueError("north-up grid required")
    left,right=ix/12,(ix+1)/12;bottom,top=iy/12,(iy+1)/12
    startcol=math.ceil((left-c)/a-.5-1e-9)
    endcol=math.ceil((right-c)/a-.5-1e-9)
    startrow=math.ceil((top-f)/e-.5-1e-9)
    endrow=math.ceil((bottom-f)/e-.5-1e-9)
    return startrow,endrow,startcol,endcol

def dem_tile(job):
    import rasterio
    from rasterio.windows import Window
    name,cells,root=job
    url=COP+name+"/"+name+".tif"
    ledger=dict(tile=name,url=url,status="blocked",requested_cells=len(cells))
    result={}
    path=pathlib.Path(root)/(name+".tif")
    try:
        h=hashlib.sha256();n=0
        with requests.get(url,stream=True,timeout=(20,60)) as r:
            ledger["http_status"]=r.status_code
            r.raise_for_status()
            ledger["etag"]=r.headers.get("ETag","")
            with path.open("wb") as f:
                for chunk in r.iter_content(1024*1024):
                    n+=len(chunk)
                    if n>CAP_BYTES:raise ValueError("DEM tile download cap")
                    h.update(chunk);f.write(chunk)
        ledger.update(bytes=n,sha256=h.hexdigest())
        with rasterio.open(path) as ds:
            if ds.crs.to_epsg()!=4326 or ds.count!=1 or ds.res[1]>.001 or ds.res[0]>.002:
                raise ValueError("unexpected GLO-90 grid")
            for ix,iy in cells:
                i,a,j,b=pixel_bounds(ds.transform,ix,iy)
                expected=(a-i)*(b-j)
                ii,aa,jj,bb=max(i,0),min(a,ds.height),max(j,0),min(b,ds.width)
                if expected<=0 or aa<=ii or bb<=jj:continue
                z=ds.read(1,window=Window(jj,ii,bb-jj,aa-ii),masked=True).astype(float).filled(np.nan)
                ok=np.isfinite(z)&(z>=-100)&(z<=5000)
                if ok.sum()/expected>=.95:result[ix,iy]=float(z[ok].mean())
        ledger.update(status="supported",valid_cells=len(result))
    except Exception as exc:ledger["reason"]=repr(exc)[:600]
    finally:path.unlink(missing_ok=True)
    return ledger,result

def survey_elevations(s,root):
    # Geometry-derived request set, fixed before species data are opened.
    keys=[cell(x,y) for x,y in zip(s.lon,s.lat)]
    groups={}
    for ix,iy in sorted(set(keys)):groups.setdefault(tile(ix,iy),[]).append((ix,iy))
    if len(groups)>MAX_TILES:raise ValueError("fixed GLO90 tile cap")
    jobs=[(k,v,root) for k,v in sorted(groups.items())]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        got=list(ex.map(dem_tile,jobs))
    values={};ledger=[]
    for r,d in got:
        ledger.append(r)
        values.update(d)
    # Invalid or unavailable tiles are unknown, never zero.
    return np.array([values.get(k,np.nan) for k in keys]),ledger
