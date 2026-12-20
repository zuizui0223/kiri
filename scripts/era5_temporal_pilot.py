"""Frozen 48-slot global lower-atmosphere and Sado 20m diagnostic pilot.
Not a climatology, calibrated fog probability, or observed cloud occupancy.
Reuse actual ERA5 model levels and exact surface pressure grid.
"""
import argparse,json,pathlib,time
import numpy as np
import pandas as pd
import xarray as xr
import rasterio as rio
from pyproj import Transformer
from rasterio.shutil import copy as rio_copy
from kiri.era5_physics import LEVELS,physics,fixed_height
from kiri.vertical import adjacent_interpolate
from kiri.temporal import LiquidSummary
from scripts.era5_model_levels import URI,ALIASES
from scripts.era5_physical_field import SURFACE

THRESHOLDS=(.001,.01,.05)
HEIGHTS=np.arange(0.,1501.,100.)
AGL=(.2,10.,30.)
NEEDED=("temperature_K","specific_humidity_kg_kg","liquid_kg_kg","ice_kg_kg","geopotential_m2_s2")
SCHEDULE=[np.datetime64(f"2024-{m:02d}-01T{h:02d}:00:00") for m in range(1,13) for h in (0,6,12,18)]

def select_unique(ds,k):
    names=[v for v in ALIASES[k] if v in ds.data_vars and {"time","hybrid","latitude","longitude"}<=set(ds[v].dims)]
    if len(names)!=1:raise ValueError(f"field {k}: {names}")
    return names[0]

def extract(ds,s,selected,spname,t,subsets):
    """Fetch each model chunk once per variable/slot; sample all regions afterwards."""
    result={k:{} for k in subsets}
    for k,v in selected.items():
        a=ds[v].sel(time=t,hybrid=LEVELS).transpose("hybrid","latitude","longitude").values
        for name,(ys,xs) in subsets.items():result[name][k]=a[:,ys,:][:,:,xs].copy()
        del a
    a=s[spname].sel(time=t,latitude=ds.latitude.values,longitude=ds.longitude.values).transpose("latitude","longitude").values
    for name,(ys,xs) in subsets.items():result[name]["sp"]=a[np.ix_(ys,xs)].copy()
    del a
    return {name:(physics(d["sp"],*[d[k] for k in NEEDED]),d["total_cloud_fraction"]) for name,d in result.items()}

def map_dem(f,lat,lon):
    dem=f.read(1);land=np.isfinite(dem)&(dem>0)
    if not land.any():raise ValueError("no positive terrain")
    rr,cc=np.nonzero(land)
    tr=Transformer.from_crs(f.crs,4326,always_xy=True)
    x,y=tr.transform(f.transform.c+(cc+.5)*f.transform.a,f.transform.f+(rr+.5)*f.transform.e)
    j=np.abs(np.asarray(lon)[None,:]-x[:,None]).argmin(axis=1)
    i=np.abs(np.asarray(lat)[None,:]-y[:,None]).argmin(axis=1)
    ok=(np.abs(lon[j]-x)<=.125001)&(np.abs(lat[i]-y)<=.125001)
    ids=np.where(ok,i*len(lon)+j,-1)
    return dem,land,dem[land].astype(float),ids

def sample_dem(x,z,ids,nlon):
    fine=np.full((len(AGL),len(z)),np.nan,dtype="float32")
    coarse=np.full(len(z),np.nan,dtype="float32")
    h,l=x["height_gpm"],x["gridmean_lwc_g_m3"]
    for cid in np.unique(ids[ids>=0]):
        m=ids==cid;i,j=divmod(int(cid),nlon)
        height=h[:,i,j][::-1];v=l[:,i,j][::-1]
        if not np.isfinite(height).all():continue
        for k,a in enumerate(AGL):fine[k,m]=adjacent_interpolate(height,v,z[m]+a,max_gap_m=250)
        coarse[m]=adjacent_interpolate(height,v,np.array([np.median(z[m])+.2]),max_gap_m=250)[0]
    return fine,coarse

def divide(a,b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan,dtype=float),where=b>0)

def run(terrain,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    s=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    selected={k:select_unique(ds,k) for k in NEEDED+("total_cloud_fraction",)}
    spnames=[k for k in ("surface_pressure","sp") if k in s]
    if len(spnames)!=1 or s[spnames[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("surface pressure metadata")
    if ds[selected["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("height units")
    lat,lon=ds.latitude.values,ds.longitude.values
    gy,gx=np.arange(0,len(lat),4),np.arange(0,len(lon),4)
    sy=np.flatnonzero((lat>=37)&(lat<=39));sx=np.flatnonzero((lon%360>=137.5)&(lon%360<=139.75))
    jy=np.flatnonzero((lat>=24)&(lat<=46));jx=np.flatnonzero((lon%360>=125)&(lon%360<=146))
    subsets={"global":(gy,gx),"sado":(sy,sx),"japan":(jy,jx)}
    ledger=[]
    with rio.open(terrain) as f:
        dem,land,z,ids=map_dem(f,lat[sy],lon[sx]);n=len(z)
        G=LiquidSummary((len(HEIGHTS),len(gy),len(gx)),THRESHOLDS)
        F=LiquidSummary((len(AGL),n),THRESHOLDS)
        # Monthly four-slot summaries and pooled sample, not a full month climatology.
        M=LiquidSummary((len(AGL),n),THRESHOLDS)
        fine_month=[]
        paired_n=np.zeros(n,dtype="uint32");discord=np.zeros((len(THRESHOLDS),n),dtype="uint32")
        global_profiles=[];japan_profiles=[]
        lwpsum=np.zeros((len(gy),len(gx)),float);lwpn=np.zeros_like(lwpsum,dtype="uint32")
        good_count=0
        for i,t in enumerate(SCHEDULE):
            row={"time_utc":str(t),"status":"failed"}
            try:
                data=extract(ds,s,selected,spnames[0],t,subsets)
                g,gc=data["global"];r,rc=data["sado"];j,jc=data["japan"]
                gfix=fixed_height(g["height_gpm"],g["gridmean_lwc_g_m3"],HEIGHTS)
                fine,coarse=sample_dem(r,z,ids,len(sx))
                lwp=g["partial_lwp_g_m2"]
                # Store native regional vertical profile for co-time AHI integration;
                # global temporal summaries streamed without dense time × terrain.
                jp=np.stack([j["height_gpm"],j["gridmean_lwc_g_m3"],j["gridmean_iwc_g_m3"],jc]).astype("float32")
                global_profiles.append(np.stack([g["height_gpm"],g["gridmean_lwc_g_m3"],g["gridmean_iwc_g_m3"],gc]).astype("float32"))
                japan_profiles.append(jp)
                ok=np.isfinite(lwp);lwpsum+=np.where(ok,lwp,0);lwpn+=ok
                pair=np.isfinite(fine[0])&np.isfinite(coarse);paired_n+=pair
                for k,v in enumerate(THRESHOLDS):discord[k]+=pair&((fine[0]>=v)!=(coarse>=v))
                good_count+=1
                row.update(status="ok",global_valid_height_voxels=int(np.isfinite(gfix).sum()),
                           sado_valid_0p2m=int(np.isfinite(fine[0]).sum()))
            except Exception as e:
                row["error"]=repr(e);gfix=np.full(G.shape,np.nan);fine=np.full(F.shape,np.nan);coarse=np.full(n,np.nan)
                global_profiles.append(np.full((4,18,len(gy),len(gx)),np.nan,dtype="float32"))
                japan_profiles.append(np.full((4,18,len(jy),len(jx)),np.nan,dtype="float32"))
            G.update(gfix);F.update(fine);M.update(fine)
            ledger.append(row);(out/"ledger.json").write_text(json.dumps(ledger,indent=2))
            print(json.dumps(row),flush=True)
            if (i+1)%4==0:
                m=M.finish();fine_month.append({"coverage":m["coverage"][0].astype("float32"),"mean_lwc":m["mean_lwc"][0].astype("float32"),"exceedance":m["exceedance_fraction_valid"][1,0].astype("float32")});del m;M=LiquidSummary(F.shape,THRESHOLDS)
        g=G.finish();fine=F.finish()
        D=xr.Dataset(coords={"height_gpm":HEIGHTS,"lat":lat[gy],"lon":lon[gx],"lwc_threshold_g_m3":np.asarray(THRESHOLDS)})
        for k in ("valid_slots","coverage","mean_lwc"):D[k]=(("height_gpm","lat","lon"),g[k].astype("float32"))
        for k in ("exceedance_fraction_valid","exceedance_lower","exceedance_upper"):D[k]=(("lwc_threshold_g_m3","height_gpm","lat","lon"),g[k].astype("float32"))
        D["mean_partial_lwp_g_m2"]=(("lat","lon"),divide(lwpsum,lwpn).astype("float32"))
        D["partial_lwp_valid_slots"]=(("lat","lon"),lwpn)
        D.attrs.update(status="sampled_ERA5_model_liquid_diagnostic_not_fog_climatology",
            sampling="2024 first day each month at 00/06/12/18 UTC; equal sample weights",
            scheduled_slots=len(SCHEDULE),native_support_deg=.25,global_spacing_deg=1.,
            height_note="absolute geopotential height; adjacent valid levels; max gap 250m; no extrapolation",
            missingness_bounds="fraction of scheduled samples, not confidence intervals")
        D.to_netcdf(out/"global_sampled_liquid.nc",encoding={k:{"zlib":True,"complevel":3} for k in D.data_vars})
        # Save per-slot native-support columns (global sampled + Japan native) for
        # later independent calibration, but not any high-res temporal cube.
        for region,seq,yy,xx in [("global",global_profiles,gy,gx),("japan",japan_profiles,jy,jx)]:
            arr=np.stack(seq);del seq[:]
            X=xr.Dataset({k:(("time","hybrid","lat","lon"),arr[:,i]) for i,k in enumerate(
                ("height_gpm","gridmean_lwc_g_m3","gridmean_iwc_g_m3","total_cloud_fraction"))},
                coords={"time":np.array(SCHEDULE),"hybrid":LEVELS,"lat":lat[yy],"lon":lon[xx]})
            X.attrs.update(D.attrs);X.to_netcdf(out/(region+"_sampled_profiles.nc"),encoding={k:{"zlib":True,"complevel":2} for k in X.data_vars});del arr,X
        bands={"terrain_m":z,"native_column_id":np.where(ids>=0,ids,np.nan)}
        for j,a in enumerate(AGL):
            suffix=str(a).replace(".","p")+"m"
            for k in ("valid_slots","coverage","mean_lwc"):bands[f"{k}_{suffix}"]=fine[k][j]
            for k in ("exceedance_fraction_valid","exceedance_lower","exceedance_upper"):
                for b,v in enumerate(THRESHOLDS):bands[f"{k}_{v:g}_{suffix}"]=fine[k][b,j]
        bands["paired_valid_slots_0p2m"]=paired_n
        for b,v in enumerate(THRESHOLDS):bands[f"coarse_vs_fine_disagreement_{v:g}"]=divide(discord[b],paired_n)
        # Month-specific low herb exposure, each based on four samples.
        for m,v in enumerate(fine_month,1):
            bands[f"month{m:02d}_coverage_0p2m"]=v["coverage"]
            bands[f"month{m:02d}_mean_lwc_0p2m"]=v["mean_lwc"]
            bands[f"month{m:02d}_exceedance_0p01_0p2m"]=v["exceedance"]
        profile=dict(f.profile);profile.update(count=len(bands),dtype="float32",nodata=np.nan,compress="deflate",tiled=True)
        tmp=out/"sado_intermediate.tif"
        with rio.open(tmp,"w",**profile) as dst:
            for i,(k,v) in enumerate(bands.items(),1):
                a=np.full(dem.shape,np.nan,dtype="float32");a[land]=v
                dst.write(a,i);dst.set_band_description(i,k)
            dst.update_tags(status="sampled_model_prior_not_fog_climatology",scheduled_slots="48",
                grid_spacing_m=str(f.res[0]),native_support_deg=".25",datum="approximate_geopotential_vs_GSI",
                land_mask="positive_finite_DEM_only",time_sampling=D.attrs["sampling"])
        rio_copy(tmp,out/"sado_sampled_liquid_20m.tif",driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST");tmp.unlink()
        total_pair=int(paired_n.sum())
        summary=dict(status="model_prior_sampled_time_not_fog_probability",scheduled_slots=len(SCHEDULE),
            successful_slots=good_count,terrain_cells=n,native_sado_columns=int(len(np.unique(ids[ids>=0]))),
            global_sampled_columns=int(len(gy)*len(gx)),height_levels=HEIGHTS.tolist(),thresholds_g_m3=THRESHOLDS,
            mean_sado_coverage_by_height={str(a):float(fine["coverage"][i].mean()) for i,a in enumerate(AGL)},
            paired_cell_slots=total_pair,
            model_threshold_disagreement={str(v):float(discord[k].sum()/total_pair) if total_pair else None for k,v in enumerate(THRESHOLDS)},
            note="No annual hours inferred. 48 sparse slots; no calibrated probabilities, no independent fine-cell counts.")
        (out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
        if good_count<.8*len(SCHEDULE):raise RuntimeError("insufficient actual source coverage")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--terrain",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.terrain,a.out)
