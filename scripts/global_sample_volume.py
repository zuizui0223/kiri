"""Aggregate 48 actual native-profile samples into a compact fixed-height field.
Do not call it a 1-degree area mean, annual climatology, or all-weather probability.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import xarray as xr
from kiri.global_sample import MONTHLY
from kiri.column_query import common_height_query
from kiri.cover_score import predict_cover
SEASONS={"DJF":(12,1,2),"MAM":(3,4,5),"JJA":(6,7,8),"SON":(9,10,11)}
def run(root,parameters,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(pathlib.Path(root).rglob("broad_monthly.nc"))
    if len(paths)!=12:raise ValueError("twelve monthly shards required")
    with xr.open_dataset(paths[0]) as d:
        ids=d.column.values;lat=d.lat.values;lon=d.lon.values
    pars=json.loads(pathlib.Path(parameters).read_text())["cases"];z=np.arange(-100.,6501.,100.,dtype="float32")
    shape=(5,len(z),len(ids));count=np.zeros(shape,np.uint16);sums=np.zeros((3,)+shape,np.float32);seen=[]
    names=["all48",*SEASONS]
    for p in paths:
        with xr.open_dataset(p) as d:
            if not np.array_equal(d.column.values,ids) or not np.array_equal(d.lat.values,lat) or not np.array_equal(d.lon.values,lon):raise ValueError("coordinate mismatch")
            for j,t in enumerate(pd.DatetimeIndex(d.time.values)):
                seen.append(t);m=t.month;group=1+next(i for i,k in enumerate(SEASONS) if m in SEASONS[k])
                c=common_height_query(d.height_gpm.values[j],d.total_cloud_fraction.values[j],z)
                c=np.where((c>=0)&(c<=1),c,np.nan);a=predict_cover(c,pars["primary"]["parameters"]);b=predict_cover(c,pars["strict"]["parameters"])
                ok=np.isfinite(c)&np.isfinite(a)&np.isfinite(b);v=np.where(ok[None,...],np.stack([c,a,b]),0).astype("float32")
                for g in (0,group):count[g]+=ok;sums[:,g]+=v
    if not pd.DatetimeIndex(seen).sort_values().equals(MONTHLY):raise ValueError("broad schedule mismatch")
    den=np.array([48,12,12,12,12],dtype="float32")[:,None,None]
    mean=np.divide(sums,count[None,...],out=np.full(sums.shape,np.nan,dtype="float32"),where=count[None,...]>0)
    ds=xr.Dataset({"valid_slots":(("period","height_gpm","column"),count),
      "direct_coverage":(("period","height_gpm","column"),count/den),
      "mean_total_cloud_fraction":(("period","height_gpm","column"),mean[0]),
      "primary_mean_supported_gate_score":(("period","height_gpm","column"),mean[1]),
      "strict_mean_supported_gate_score":(("period","height_gpm","column"),mean[2]),
      "primary_missing_model_slot_lower_score":(("period","height_gpm","column"),sums[1]/den),
      "primary_missing_model_slot_upper_score":(("period","height_gpm","column"),(sums[1]+den-count)/den)},
      coords={"period":names,"height_gpm":z,"column":ids,"lat":("column",lat),"lon":("column",lon)})
    ds.attrs.update(status="global_integer_degree_sampled_vertical_scores_not_fog_climatology",native_horizontal_support_deg=.25,
       sampling="2024 first of each month 00/06/12/18 UTC; 48 fixed samples; DJF combines Jan/Feb/Dec 2024",
       spatial_scope="integer-degree native centers within DEM footprints, not an area mean or wall-to-wall global field",
       support="no extrapolation below or above valid adjacent full levels; 250m gap cap",
       score_scope="Cloudnet support-conditioned frozen cover-only candidate, geographically and near-surface unvalidated")
    ds.to_netcdf(out/"global_sampled_vertical_scores_2024.nc",encoding={k:{"zlib":True,"complevel":4} for k in ds.data_vars})
    report=dict(status=ds.attrs["status"],columns=len(ids),heights=len(z),scheduled=48,
      finite_pooled_height_columns=int((count[0]>0).sum()),pooled_mean_direct_coverage=float((count[0]/48).mean()),
      stored_bytes=(out/"global_sampled_vertical_scores_2024.nc").stat().st_size)
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--parameters",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.root,a.parameters,a.out)
