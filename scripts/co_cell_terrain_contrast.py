"""Paired 2021 fog contrasts versus DSM relative position. No learned model.
Equal pair weighting; night/day contrast within pairs; separate cluster sensitivity.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from pyproj import Geod
from kiri.local_relief import RADII,concordance
from scripts.satellite_subgrid_audit import bootstrap_means
def metrics(q,radius):
    if not len(q):return dict(events=0,pairs=0,days=0,blocks=0)
    a=q.copy();a["score"]=concordance(a[f"tpi_{radius}m_a"]-a[f"tpi_{radius}m_b"],a.fog_a)
    g=a.groupby(["pair_id","block"],as_index=False).score.mean()
    g["delta"]=g.score-.5
    a["delta"]=a.score-.5
    return dict(events=len(a),pairs=len(g),days=int(a.day.nunique()),blocks=int(g.block.nunique()),
      mean_equal_pair_concordance=float(g.score.mean()),mean_event_concordance=float(a.score.mean()),
      pair_weighted_gain_block_cluster=bootstrap_means(g,"delta","block"),
      event_weighted_gain_day_cluster=bootstrap_means(a,"delta","day"))
def contrast(q,radius):
    q=q[q.illumination.isin(["day","night"])].copy()
    if not len(q):return dict(pairs=0)
    q["score"]=concordance(q[f"tpi_{radius}m_a"]-q[f"tpi_{radius}m_b"],q.fog_a)
    g=q.groupby(["pair_id","block","illumination"]).score.agg(["mean","size"]).unstack("illumination")
    if not {"day","night"}<=set(g.columns.get_level_values(1)):return dict(pairs=0)
    g=g[(g["size"]["day"]>=5)&(g["size"]["night"]>=5)].copy()
    if not len(g):return dict(pairs=0)
    a=g.reset_index();v=pd.DataFrame({"block":a.block.to_numpy(),"gain":(g["mean"]["night"]-g["mean"]["day"]).to_numpy()})
    return dict(pairs=len(v),blocks=int(v.block.nunique()),night_minus_day_equal_pair=float(v.gain.mean()),
       block_cluster=bootstrap_means(v,"gain","block"),min_events_each_regime=5)
def run(pairroot,terrain,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=pathlib.Path(pairroot)/"aligned_station_pairs.csv.gz";d=pd.read_csv(p)
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise");d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    if not d.slot.dt.year.eq(2021).all() or d.duplicated(["pair_id","slot"]).any():raise ValueError("wrong pinned pair data")
    if len(d)!=375373:raise ValueError("wrong frozen pair record count")
    f=pd.read_csv(pathlib.Path(terrain)/"terrain_features.csv.gz",dtype={"STATION":str})
    if f.STATION.duplicated().any() or len(f)!=240:raise ValueError("invalid station terrain features")
    a=d.pair_id.str.split(":",expand=True);d["station_a"]=a[0];d["station_b"]=a[1]
    geod=Geod(ellps="WGS84")
    for side in ("a","b"):
        v=f.rename(columns={k:k+"_"+side for k in f.columns})
        d=d.merge(v,left_on="station_"+side,right_on="STATION_"+side,how="left",validate="many_to_one")
        _,_,dist=geod.inv(d["LONGITUDE_"+side].to_numpy(),d["LATITUDE_"+side].to_numpy(),d["lon_"+side].to_numpy(),d["lat_"+side].to_numpy())
        d["coordinate_offset_m_"+side]=dist
    if d.STATION_a.isna().any() or d.STATION_b.isna().any():raise ValueError("missing station key")
    q=d[d.known.eq(True)&d.discordant.eq(True)].copy()
    if not (q.fog_a.isin([0,1])&q.fog_b.isin([0,1])&q.fog_a.ne(q.fog_b)).all():raise ValueError("bad labels")
    report=dict(status="exploratory_same_native_cell_terrain_rank_association",frozen_pair_events=len(d),
      labelled=int(d.known.sum()),discordant=len(q),groups={},support={})
    for radius in RADII:
        ok=q.center_agreement_a.eq(True)&q.center_agreement_b.eq(True)&q[f"tpi_{radius}m_a"].notna()&q[f"tpi_{radius}m_b"].notna()
        ok &= q.coordinate_offset_m_a.le(500)&q.coordinate_offset_m_b.le(500)
        r=q[ok].copy()
        # Outcome-independent quality/geometry filters, all retained mixed labels.
        report["support"][str(radius)]=dict(events=len(r),pairs=int(r.pair_id.nunique()),days=int(r.day.nunique()))
        g={}
        for name,v in [("all",r),("day",r[r.illumination.eq("day")]),("night",r[r.illumination.eq("night")]),
                ("twilight",r[r.illumination.eq("twilight")]),("heldout_night",r[r.illumination.eq("night")&r.heldout_block.eq(True)]),
                ("night_elevation_matched",r[r.illumination.eq("night")&r.elev_diff_m.le(50)]),
                ("night_strong_negative",r[r.illumination.eq("night")&np.where(r.fog_a.eq(1),r.visibility_m_b.ge(5000),r.visibility_m_a.ge(5000))])]:
            g[name]=metrics(v,radius)
        g["night_vs_day_within_pair"]=contrast(r,radius)
        report["groups"][str(radius)]=g
    q.to_csv(out/"discordant_events_with_terrain.csv.gz",index=False)
    report["primary"]="3000m TPI lower-position preference at night, 5m tie tolerance; equal station-pair weight."
    report["warning"]="Association, not causal mechanism: unmeasured wind, radiation, water bodies, land use and station factors remain; DSM is not DTM. Day/night groups can differ in events. No fog prevalence/calibration/global or 90m skill. 1/5km are sensitivity scales, not independent tests. Pair/block and event/day intervals target different weights."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("pairs","terrain","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.pairs,a.terrain,a.out)
