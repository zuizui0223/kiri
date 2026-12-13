"""Reuse V0.10 48-slot Japanese native profiles, not a fog climatology."""
import argparse,hashlib,json,pathlib,tempfile,zipfile
import numpy as np
import pandas as pd
from kiri.japan_inverse_support import geometry,query_columns,CONTROLS
from scripts.inverse_sdm_real_pilot import climate,session

ELEV="https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_elev.zip"

def acquire_dem(s,root):
    p=root/"elev.zip"
    with s.get(ELEV,stream=True,timeout=(20,120)) as r:
        r.raise_for_status()
        with p.open("wb") as f:
            for b in r.iter_content(1024*1024):f.write(b)
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    with zipfile.ZipFile(p) as z:
        names=[n for n in z.namelist() if pathlib.PurePosixPath(n).name=="wc2.1_5m_elev.tif"]
        if len(names)!=1:raise ValueError("unexpected elevation file")
        (root/"wc2.1_5m_elev.tif").write_bytes(z.read(names[0]))
    return digest

def sample(path,table):
    import rasterio as rio
    with rio.open(path) as f:
        if f.crs.to_epsg()!=4326:raise ValueError("WorldClim grid CRS")
        if not np.isclose(f.res[0],1/12) or not np.isclose(f.res[1],1/12):
            raise ValueError("WorldClim grid spacing")
        xy=list(zip(table.lon,table.lat))
        q=np.array([float(a[0]) if not np.ma.is_masked(a[0]) else np.nan for a in f.sample(xy,masked=True)])
        if f.nodata is not None:q[q==f.nodata]=np.nan
        return q

def run(root,out):
    import xarray as xr
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=list(pathlib.Path(root).rglob("japan_sampled_profiles.nc"))
    if len(paths)!=1:raise ValueError("exact V0.10 Japan native artifact required")
    cells=geometry()
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);s=session()
        climate_hash=climate(s,p);elev_hash=acquire_dem(s,p)
        for name,file in [("temperature","wc2.1_5m_bio_1.tif"),("precipitation","wc2.1_5m_bio_12.tif"),("elevation","wc2.1_5m_elev.tif")]:
            cells[name]=sample(p/file,cells)
    cells=cells[np.isfinite(cells[["temperature","precipitation","elevation"]]).all(axis=1)&
        cells.temperature.between(-90,65)&cells.precipitation.between(0,20000)&
        cells.elevation.between(-100,5000)].copy().reset_index(drop=True)
    if len(cells)<1000:raise ValueError("unexpected low terrain/climate support")
    expected=pd.DatetimeIndex([f"2024-{m:02d}-01T{h:02d}:00" for m in range(1,13) for h in (0,6,12,18)])
    count=np.zeros((2,len(cells)),int);exceed=np.zeros_like(count)
    clouds=np.zeros(count.shape,float);sums=np.zeros_like(clouds);source_ok=0
    with xr.open_dataset(paths[0]) as d:
        if not pd.DatetimeIndex(d.time.values).equals(expected):raise ValueError("wrong frozen schedule")
        if not np.array_equal(d.hybrid.values,np.arange(120,138)):raise ValueError("model-level mismatch")
        if d.attrs.get("status")!="sampled_ERA5_model_liquid_diagnostic_not_fog_climatology":
            raise ValueError("wrong source product")
        glat,glon=d.lat.values,d.lon.values
        if not np.allclose(abs(np.diff(glat)),.25) or not np.allclose(abs(np.diff(glon)),.25):
            raise ValueError("unexpected native grid")
        iy=np.argmin(abs(cells.lat.to_numpy()[:,None]-glat[None,:]),axis=1)
        ix=np.argmin(abs(cells.lon.to_numpy()[:,None]-glon[None,:]),axis=1)
        if (abs(cells.lat-glat[iy])>.125001).any() or (abs(cells.lon-glon[ix])>.125001).any():
            raise ValueError("outside native support")
        cells["native_id"]=[f"{a}:{b}" for a,b in zip(iy,ix)]
        for i,t in enumerate(expected):
            def ar(k):return d[k].isel(time=i).transpose("hybrid","lat","lon").values[:,iy,ix]
            h,l,c=ar("height_gpm"),ar("gridmean_lwc_g_m3"),ar("total_cloud_fraction")
            if np.isfinite(h).any() and np.isfinite(l).any() and np.isfinite(c).any():source_ok+=1
            for j,offset in enumerate((.2,150.)):
                z=cells.elevation.to_numpy()+offset
                a=query_columns(h,l,z);b=query_columns(h,c,z)
                good=np.isfinite(a)&(a>=0)&np.isfinite(b)&(b>=0)&(b<=1)
                count[j]+=good;exceed[j]+=good&(a>=.01)
                clouds[j]+=np.where(good,b,0);sums[j]+=np.where(good,a,0)
    if source_ok<39:raise RuntimeError("insufficient scheduled source slots")
    for j,tag in enumerate(("surface","aloft150")):
        cells["coverage_"+tag]=count[j]/48.
        cells["fog_"+tag]=np.divide(exceed[j],count[j],out=np.full(len(cells),np.nan),where=count[j]>0)
        cells["cloud_"+tag]=np.divide(clouds[j],count[j],out=np.full(len(cells),np.nan),where=count[j]>0)
        cells["mean_lwc_"+tag]=np.divide(sums[j],count[j],out=np.full(len(cells),np.nan),where=count[j]>0)
        cells["lower_"+tag]=exceed[j]/48.;cells["upper_"+tag]=(exceed[j]+48-count[j])/48.
    cells["fog"]=cells.fog_surface;cells["coverage"]=cells.coverage_surface;cells["total_cloud"]=cells.cloud_surface
    valid=cells.coverage.ge(.8)&np.isfinite(cells[CONTROLS+["fog"]]).all(axis=1)
    report=dict(status="japan_archived_sampled_liquid_proxy_not_fog",source_run=48944029750,source_artifact=16604550545,
        bounds=[125,24,146,46],source_slots=source_ok,scheduled=48,
        climate_zip_sha256=climate_hash,elevation_zip_sha256=elev_hash,
        terrain_cells=len(cells),surface_supported_cells=int(valid.sum()),
        aloft150_supported_cells=int(cells.coverage_aloft150.ge(.8).sum()),
        native_columns=int(cells.native_id.nunique()),surface_native_columns=int(cells.loc[valid,"native_id"].nunique()),
        splits={str(k):int(v) for k,v in cells.loc[valid].split.value_counts().items()},
        warning="Contains non-Japanese land inside archive rectangle; Japanese records filtered separately. 2024 sparse 48 samples, 5arcmin representative terrain elevation; native atmosphere 0.25deg. Not climatology, fog hours, or validated terrain-contact probability. 150m diagnostic not used for primary biology.")
    cells.to_csv(out/"environment.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("ENV_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--profiles",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.profiles,a.out)
