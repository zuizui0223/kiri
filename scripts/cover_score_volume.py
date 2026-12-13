"""112-slot model-only vertical candidate fields using existing actual ERA5 profiles.
Scores calculated after interpolation of cloud fraction, never interpolated probabilities.
"""
import argparse,json,pathlib
import numpy as np
import xarray as xr
from kiri.cover_score import predict_cover
from kiri.tile_query import query

def run(profiles,parameters,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    pars=json.loads(pathlib.Path(parameters).read_text())["cases"]
    with xr.open_dataset(profiles) as f:d=f.load()
    if d.sizes["time"]!=112 or d.sizes["column"]!=150 or d.sizes["hybrid"]!=36:raise ValueError("wrong pinned profiles")
    h=d.height_gpm.values;c=d.total_cloud_fraction.values;g=d.approx_model_ground_gpm.values
    z=np.arange(-100.,6501.,50.,dtype="float32")
    shape=(d.sizes["time"],len(z),d.sizes["column"])
    cf=np.full(shape,np.nan,dtype="float32")
    for t in range(len(d.time)):
        for j in range(len(d.column)):
            hh=h[t,:,j][::-1];gg=g[t,j]
            if not np.isfinite(gg) or not np.isfinite(hh).all() or gg>=hh[0]:continue
            cf[t,:,j]=query(hh,c[t,:,j][::-1],z,max_gap=250.)
    cf=np.where((cf>=0)&(cf<=1),cf,np.nan)
    scores={case:predict_cover(cf,pars[case]["parameters"]).astype("float32") for case in pars}
    # The height screen is a numerical analogy to observed site AGL only.
    # It is not a geographic applicability mask or independent validation.
    agl=z[None,:,None]-g[:,None,:]
    height_analog=np.isfinite(cf)&(agl>=150)&(agl<=1450)
    x=xr.Dataset({"total_cloud_fraction":(("time","height_gpm","column"),cf),
        "primary_supported_gate_score":(("time","height_gpm","column"),scores["primary"]),
        "strict_supported_gate_score":(("time","height_gpm","column"),scores["strict"]),
        "model_ground_gpm":(("time","column"),g),
        "direct_model_support":(("time","height_gpm","column"),np.isfinite(cf).astype("uint8")),
        "model_ground_height_analog_150_1450m":(("time","height_gpm","column"),height_analog.astype("uint8"))},
        coords={"time":d.time,"height_gpm":z,"column":d.column,"lat":d.lat,"lon":d.lon})
    x.height_gpm.attrs.update(units="m",long_name="absolute model geopotential height")
    x.attrs.update(status="exploratory_frozen_cover_scores_not_all_weather_probability",
      sampling=d.attrs["sampling"],native_horizontal_support_deg=.25,vertical_output_step_m=50,
      model_source_run="48969465393",model_profile_run="48969199148",
      score_target="Cloudnet supported-gate liquid occurrence fraction (primary/strict distinct definitions)",
      height_analog="150–1450m relative to approximate MODEL ground, not instrument or fine terrain AGL validation",
      warning="No independent validation of six tiles, surface contact, joint layer occupancy, all-weather probability or 7-year climatology")
    x.to_netcdf(out/"liquid_score_volume_pilot.nc",encoding={k:{"zlib":True,"complevel":4} for k in x.data_vars})
    native=xr.Dataset({"height_gpm":d.height_gpm,"total_cloud_fraction":d.total_cloud_fraction,
        "model_ground_gpm":d.approx_model_ground_gpm})
    for case in pars:
        a=np.where((c>=0)&(c<=1)&np.isfinite(h)&np.isfinite(g[:,None,:])&(h>=g[:,None,:]),c,np.nan)
        native[case+"_supported_gate_score"]=(("time","hybrid","column"),predict_cover(a,pars[case]["parameters"]).astype("float32"))
    native.attrs.update(x.attrs);native.attrs["vertical_output"]="native L102–137 centers"
    native.to_netcdf(out/"liquid_score_native_profiles.nc",encoding={k:{"zlib":True,"complevel":4} for k in native.data_vars})
    ok=np.isfinite(cf)
    report=dict(status=x.attrs["status"],slots=len(d.time),native_columns=len(d.column),height_levels=len(z),
        sampled_voxels=int(ok.size),supported_voxels=int(ok.sum()),height_analog_voxels=int(height_analog.sum()),
        score_means={k:float(np.nanmean(v)) for k,v in scores.items()})
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--profiles",required=True);p.add_argument("--parameters",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.profiles,a.parameters,a.out)
