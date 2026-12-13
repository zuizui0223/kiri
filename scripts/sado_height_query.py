"""One real Sado DEM/AHI/GFS snapshot on a fine grid, not a fog map.
Use a restricted positive-elevation support mask, not a coastline product.
"""
import argparse,json,pathlib
import numpy as np
import rasterio as rio
from rasterio.warp import reproject,Resampling
from pyproj import Transformer
import xarray as xr
from kiri.vertical import adjacent_interpolate
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--terrain",required=True);p.add_argument("--ahi",required=True)
    p.add_argument("--profile",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with rio.open(a.terrain) as f,rio.open(a.ahi) as sat,xr.open_dataset(a.profile) as ds:
        dem=f.read(1);valid=np.isfinite(dem)&(dem>0)
        if not valid.any():raise RuntimeError("no positive terrain")
        names=["terrain_m","model_surface_height_gpm","model_rh_percent_at_terrain_plus_0p2m",
               "model_total_cloud_fraction_at_terrain_plus_0p2m","model_gridmean_lwc_g_m3_at_terrain_plus_0p2m",
               "ahi_bt_104_39_K","ahi_bt_104_124_K","model_profile_geometric_support"]
        layers={k:np.full(dem.shape,np.nan,dtype="float32") for k in names}
        layers["terrain_m"][valid]=dem[valid]
        src={k:ds[k].values for k in ("height_gpm","rh_percent","cloud_fraction_percent","model_gridmean_lwc_g_m3","model_surface_height_gpm")}
        ll=ds.lon.values;la=ds.lat.values
        if not np.allclose(np.diff(ll),.25) or not np.allclose(np.diff(la),.25):raise ValueError("unexpected grid")
        trans=Transformer.from_crs(f.crs,4326,always_xy=True)
        # Windowed geographic coordinates; no full dense x/y mesh.
        for start in range(0,f.height,128):
            stop=min(f.height,start+128);z=dem[start:stop];ok=valid[start:stop]
            rows,cols=np.indices(z.shape);x=f.transform.c+(cols+.5)*f.transform.a
            y=f.transform.f+(rows+start+.5)*f.transform.e
            lon,lat=trans.transform(x,y)
            ix=np.rint((lon-ll[0])/.25).astype(int);iy=np.rint((lat-la[0])/.25).astype(int)
            ok &= (ix>=0)&(ix<len(ll))&(iy>=0)&(iy<len(la))
            ids=iy*len(ll)+ix
            for cid in np.unique(ids[ok]):
                m=ok&(ids==cid);i,j=divmod(int(cid),len(ll));target=z[m]+.2
                zs=src["model_surface_height_gpm"][i,j];h=src["height_gpm"][:,i,j]
                layers["model_surface_height_gpm"][start:stop][m]=zs
                geometric=adjacent_interpolate(h,np.ones_like(h),target,max_gap_m=1000)
                layers["model_profile_geometric_support"][start:stop][m]=np.isfinite(geometric).astype(float)
                for srcname,dstname,scale in [
                    ("rh_percent",names[2],1),("cloud_fraction_percent",names[3],.01),
                    ("model_gridmean_lwc_g_m3",names[4],1)]:
                    v=adjacent_interpolate(h,src[srcname][:,i,j],target,max_gap_m=1000)*scale
                    v[target<zs]=np.nan;layers[dstname][start:stop][m]=v
        for band,target in [("B07","b07"),("B13","b13"),("B15","b15")]:
            if band not in sat.descriptions:raise ValueError("missing satellite channel")
            temp=np.full(dem.shape,np.nan,dtype="float32")
            reproject(sat.read(sat.descriptions.index(band)+1),temp,src_transform=sat.transform,src_crs=sat.crs,
                      src_nodata=np.nan,dst_transform=f.transform,dst_crs=f.crs,dst_nodata=np.nan,
                      resampling=Resampling.nearest)
            if target=="b07":b07=temp
            elif target=="b13":b13=temp
            else:b15=temp
        layers[names[5]]=np.where(valid,b13-b07,np.nan)
        layers[names[6]]=np.where(valid,b13-b15,np.nan)
        profile=dict(f.profile);profile.update(count=len(names),dtype="float32",nodata=np.nan,compress="deflate",tiled=True)
        with rio.open(out/"sado_height_diagnostic.tif","w",**profile) as dst:
            for i,k in enumerate(names,1):dst.write(layers[k],i);dst.set_band_description(i,k)
            dst.update_tags(status="model_prior_and_satellite_diagnostic_not_fog_probability",
                 valid_utc=str(ds.attrs.get("valid_utc")),grid_spacing_m=str(f.res[0]),
                 model_native_spacing_deg="0.25",ahi_resampled_spacing_m="2000",
                 parallax_corrected="false",vertical_datum_aligned="false_approximate_msl_only",
                 surface_support="positive_finite_GSI_elevation_only_not_landmask")
        coverage={k:float(np.isfinite(v[valid]).mean()) for k,v in layers.items()}
        report=dict(status="real_data_height_query_not_fog_probability",target_grid_m=f.res[0],
            positive_terrain_cells=int(valid.sum()),terrain_elevation_quantiles_m=np.nanpercentile(dem[valid],[5,50,95]).tolist(),
            field_coverage_on_positive_terrain=coverage,warning="GFS model-ground masking; no fine-scale weather correction or satellite fog detection; geopotential vs GSI datum approximate")
        (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
        if coverage[names[2]]==0:raise RuntimeError("no supported near-terrain profile queries")
if __name__=="__main__":main()
