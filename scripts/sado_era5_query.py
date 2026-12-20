"""Real DEM/ERA5 height queries and uncertainty sensitivity. No calibrated P(fog).
Compare subgrid DEM height against median positive terrain in each coarse column.
"""
import argparse,json,pathlib
import numpy as np
import xarray as xr
import rasterio as rio
from pyproj import Transformer
from kiri.vertical import adjacent_interpolate
def main():
    p=argparse.ArgumentParser();p.add_argument("--terrain",required=True);p.add_argument("--physical",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with rio.open(a.terrain) as f,xr.open_dataset(a.physical) as d:
        dem=f.read(1);land=np.isfinite(dem)&(dem>0)
        if not land.any():raise ValueError("no positive finite terrain")
        rr,cc=np.indices(dem.shape)
        tr=Transformer.from_crs(f.crs,4326,always_xy=True)
        lon,lat=tr.transform(f.transform.c+(cc+.5)*f.transform.a,f.transform.f+(rr+.5)*f.transform.e)
        ll=d.lon.values;la=d.lat.values
        ix=np.abs(ll[None,:]-lon[land,None]).argmin(axis=1)
        iy=np.abs(la[None,:]-lat[land,None]).argmin(axis=1)
        valid_match=(np.abs(ll[ix]-lon[land])<=.125001)&(np.abs(la[iy]-lat[land])<=.125001)
        ids=iy*len(ll)+ix
        ids=np.where(valid_match,ids,-1)
        z=dem[land].astype(float);N=len(z)
        names=["terrain_m","era5_lwc_at_0p2m_agl_g_m3","era5_cloud_fraction_at_0p2m_agl",
            "era5_lwc_at_10m_agl_g_m3","era5_lwc_at_30m_agl_g_m3",
            "era5_lwc_at_coarse_median_terrain_g_m3","era5_partial_lwp_g_m2",
            "era5_lwc_minus50m_shift_g_m3","era5_lwc_plus50m_shift_g_m3","era5_native_column_id"]
        vals={k:np.full(N,np.nan,dtype="float32") for k in names};vals[names[0]]=z.astype("float32")
        H=d.height_gpm.values;L=d.gridmean_lwc_g_m3.values;C=d.total_cloud_fraction.values;W=d.partial_lwp_g_m2.values
        for cid in np.unique(ids[ids>=0]):
            m=ids==cid;i,j=divmod(int(cid),len(ll))
            h=H[:,i,j][::-1];l=L[:,i,j][::-1];c=C[:,i,j][::-1]
            target=z[m]+.2
            if not np.isfinite(h).all():continue
            def q(v,t):return adjacent_interpolate(h,v,t,max_gap_m=250)
            vals[names[1]][m]=q(l,target);vals[names[2]][m]=q(c,target)
            vals[names[3]][m]=q(l,z[m]+10);vals[names[4]][m]=q(l,z[m]+30)
            vals[names[5]][m]=q(l,np.array([np.median(z[m])+.2]))[0]
            vals[names[6]][m]=W[i,j]
            vals[names[7]][m]=q(l,target-50);vals[names[8]][m]=q(l,target+50)
            vals[names[9]][m]=cid
        profile=dict(f.profile);profile.update(count=len(names),dtype="float32",nodata=np.nan,compress="deflate",tiled=True)
        with rio.open(out/"sado_era5_height_prior.tif","w",**profile) as dst:
            for b,k in enumerate(names,1):
                layer=np.full(dem.shape,np.nan,dtype="float32");layer[land]=vals[k];dst.write(layer,b);dst.set_band_description(b,k)
            dst.update_tags(status="real_ERA5_prior_height_query_not_fog_probability",valid_utc=str(d.attrs["valid_utc"]),
                native_support_deg=".25",fine_grid_m=str(f.res[0]),vertical_datum_aligned="false_approximate",
                land_mask="positive_finite_DEM_only",shift_note="sensitivity scenarios not confidence intervals")
        fine=vals[names[1]];coarse=vals[names[5]];common=np.isfinite(fine)&np.isfinite(coarse)
        report=dict(status="model_prior_not_calibrated_fog",terrain_cells=N,target_grid_m=f.res[0],
            native_columns=int(len(np.unique(ids[ids>=0]))),coverage={k:float(np.isfinite(v).mean()) for k,v in vals.items()},
            paired_cells=int(common.sum()),threshold_disagreement_fraction={},
            note="fine cell count is not independent observations; no extrapolation, no satellite fusion")
        for t in (.001,.01,.05):
            report["threshold_disagreement_fraction"][str(t)]=float(((fine[common]>=t)!=(coarse[common]>=t)).mean()) if common.any() else None
        (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
        if not np.isfinite(fine).any():raise RuntimeError("no supported fine-height query")
if __name__=="__main__":main()
