"""One fixed four-slot global DEM-footprint native-column profile cache.
Read each global source array once per variable/time, select native IDs.
No upsampling of atmospheric observations and no extrapolation.
"""
import argparse,json,pathlib,time,traceback
import numpy as np
import xarray as xr
from kiri.global_index import native_coords,native_ids
from kiri.era5_physics import G
from kiri.extended_profile import LEVELS36
from scripts.era5_model_levels import URI
from scripts.era5_temporal_pilot import select_unique
SCHEDULE=np.array([np.datetime64(f"2024-01-01T{h:02d}:00:00","ns") for h in (0,6,12,18)])
def run(index,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    ids=np.load(pathlib.Path(index)/"global_dem_native_column_ids.npy")
    if len(ids)<100000 or not np.array_equal(ids,np.unique(ids)):raise ValueError("invalid inventory column IDs")
    lon,lat=native_coords(ids)
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    yy=ds.latitude.values;xx=ds.longitude.values
    yid=np.rint((yy+90)*4).astype(int);xid=np.rint(xx*4).astype(int)%1440
    if len(yy)!=721 or len(xx)!=1440 or len(set(yid))!=721 or len(set(xid))!=1440:raise ValueError("unexpected grid")
    if not np.allclose(yy,yid/4-90) or not np.allclose((xx-xid/4+180)%360-180,0):raise ValueError("source grid not quarter degree")
    ym=np.empty(721,int);xm=np.empty(1440,int);ym[yid]=np.arange(721);xm[xid]=np.arange(1440)
    iy=ym[(ids//1440)];ix=xm[ids%1440]
    cc=select_unique(ds,"total_cloud_fraction");geo=select_unique(ds,"geopotential_m2_s2")
    if ds[geo].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("height units")
    with xr.open_dataset(prior) as f:old=f.load()
    oldids=native_ids(old.lon.values,old.lat.values);oldix=np.searchsorted(ids,oldids)
    if np.any(oldix>=len(ids)) or not np.array_equal(ids[oldix],oldids):raise ValueError("prior columns outside DEM footprint")
    rows=[];ledger=[]
    # Keep one time of source arrays; write each slot separately to cap memory.
    for j,t in enumerate(SCHEDULE):
        r=dict(slot=str(t),status="failed");start=time.perf_counter()
        try:
            a=ds[geo].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
            h=(a[:,iy,ix].astype(float)/G).astype("float32");del a
            a=ds[cc].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
            c=a[:,iy,ix].astype("float32");del a
            ok=np.isfinite(h).all(axis=0)&(np.diff(h,axis=0)<0).all(axis=0)
            h=np.where(ok[None,:],h,np.nan)
            c=np.where(ok[None,:]&np.isfinite(c)&(c>=0)&(c<=1),c,np.nan)
            # Pinned V0.20 overlap: real source equality, not fitted target validation.
            prev=old.sel(time=t);a0=prev.height_gpm.values;b0=prev.total_cloud_fraction.values
            hv=h[:,oldix];cv=c[:,oldix]
            m=np.isfinite(a0)&np.isfinite(hv);n=np.isfinite(b0)&np.isfinite(cv)
            if not m.any() or not n.any() or not np.allclose(a0[m],hv[m],rtol=2e-6,atol=1e-4) or not np.allclose(b0[n],cv[n],rtol=2e-6,atol=1e-7):
                raise ValueError("pinned overlap mismatch")
            if not np.isfinite(c).any():raise ValueError("no cloud fraction")
            x=xr.Dataset({"height_gpm":(("hybrid","column"),h),"total_cloud_fraction":(("hybrid","column"),c)},
                  coords={"hybrid":LEVELS36,"column":ids,"lat":("column",lat),"lon":("column",lon),"time":t})
            x.attrs.update(status="global_dem_footprint_model_cover_snapshot_not_fog",source=URI,native_support_deg=.25,
                support="monotone finite full levels only; no below-lowest extrapolation",sampling="2024 Jan 1 00/06/12/18 UTC")
            x.to_netcdf(out/f"snapshot_{j}.nc",encoding={k:{"zlib":True,"complevel":3,"chunksizes":(36,min(8192,len(ids)))} for k in x.data_vars})
            r.update(status="ok",valid_columns=int(ok.sum()),finite_cover_voxels=int(np.isfinite(c).sum()),
              overlap_height_max_abs=float(np.max(abs(a0[m]-hv[m]))),overlap_cover_max_abs=float(np.max(abs(b0[n]-cv[n]))))
        except Exception as e:r.update(error=repr(e),traceback=traceback.format_exc())
        r["elapsed_s"]=time.perf_counter()-start;ledger.append(r)
        (out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    report=dict(status="global_native_profile_cache",planned=len(SCHEDULE),successful=sum(x["status"]=="ok" for x in ledger),
                columns=len(ids),levels=len(LEVELS36),stored_bytes=sum(p.stat().st_size for p in out.glob("snapshot_*.nc")))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if report["successful"]!=len(SCHEDULE):raise RuntimeError("incomplete fixed snapshot schedule")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--index",required=True);p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.index,a.prior,a.out)
