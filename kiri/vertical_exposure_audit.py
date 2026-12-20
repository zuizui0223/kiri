"""Matched metadata/report height exposure audit: preserve unsupported slots."""
import numpy as np
import pandas as pd
from kiri.temporal_exposure import rho,rate_metrics
from kiri.exposure_climate_cv import fit_predict,zone_gain
KEYS=["STATION","slot"]
POINT=["point_rh","point_cloud_fraction","point_lwc_g_m3"]
SCORES=["p_hgb","p_logistic"]
GEO=["abs_lat","sin_lat","sin_lon","cos_lon","log_elev","height_offset_mean"]
MODELS={"geometry":GEO,
        "geometry_rh":GEO+["rh_mean","rh_sd","rh_ge95"],
        "geometry_rh_cloud":GEO+["rh_mean","rh_sd","rh_ge95","cloud_mean"],
        "geometry_rh_cloud_liquid":GEO+["rh_mean","rh_sd","rh_ge95","cloud_mean","log_lwc_mean","lwc_ge001"],
        "geometry_rh_cloud_liquid_probability":GEO+["rh_mean","rh_sd","rh_ge95","cloud_mean","log_lwc_mean","lwc_ge001","p_hgb_mean"]}

def match_labels(md,obs,elevation_tolerance):
    if md.duplicated(KEYS).any() or obs.duplicated(KEYS).any() or not obs.fog.isin([0,1]).all():
        raise ValueError("invalid keys or label")
    if not 0<=elevation_tolerance<=10:raise ValueError("height tolerance")
    cols=KEYS+["LATITUDE","LONGITUDE","ELEVATION","native_lat","native_lon","point_source","fog"]
    q=md.merge(obs[cols],on=KEYS,how="left",validate="one_to_one",suffixes=("","_report"),indicator=True)
    available=q._merge.eq("both")
    geo=(q.LATITUDE-q.LATITUDE_report).abs().le(.03)&((q.LONGITUDE-q.LONGITUDE_report+180)%360-180).abs().le(.03)
    geo &= (q.ELEVATION-q.ELEVATION_report).abs().le(elevation_tolerance)
    geo &= (q.native_lat-q.native_lat_report).abs().le(1e-6)&((q.native_lon-q.native_lon_report+180)%360-180).abs().le(1e-6)
    q["report_present"]=available
    q["geometry_ok"]=available&geo
    q["fog"]=q.fog.where(q.geometry_ok)
    q["supported"]=q.point_source.ne("unresolved")
    if not np.isfinite(q.loc[q.supported,POINT+SCORES].to_numpy(float)).all():raise ValueError("missing direct field")
    if q.loc[~q.supported,SCORES].notna().any().any():raise ValueError("unsupported score")
    q["common"]=q.supported&q.fog.isin([0,1])
    q["report_direct"]=q.point_source_report.isin(["original_lower18","recovered_upper36"])
    return q.drop(columns="_merge")

def summarize_sites(q):
    rows=[]
    for sid,g in q.groupby("STATION",sort=True):
        if g.zone.nunique()!=1 or g.block.nunique()!=1:raise ValueError("moving metadata")
        ok=g.supported;known=g.fog.notna();common=g.common
        n=len(g);s=int(ok.sum());k=int(known.sum());c=int(common.sum())
        r=dict(STATION=sid,zone=g.zone.iloc[0],block=g.block.iloc[0],ELEVATION=float(g.ELEVATION.iloc[0]),
          LATITUDE=float(g.LATITUDE.iloc[0]),LONGITUDE=float(g.LONGITUDE.iloc[0]),
          planned=n,supported=s,known=k,common=c,fg=int(g.fog.eq(1).sum()),common_fg=int(g.loc[common,"fog"].sum()),
          support_fraction=s/n,label_fraction=k/n,common_fraction=c/n,
          supported_label_fraction=c/s if s else np.nan,
          observed_frequency=float(g.fog.mean()) if k else np.nan,
          observed_common_frequency=float(g.loc[common,"fog"].mean()) if c else np.nan)
        r["observed_lower"]=r["fg"]/n;r["observed_upper"]=(r["fg"]+n-k)/n
        for f in POINT+SCORES:
            r[f+"_full_supported_mean"]=float(g.loc[ok,f].mean()) if s else np.nan
            r[f+"_common_mean"]=float(g.loc[common,f].mean()) if c else np.nan
        for f in SCORES:
            mass=float(g.loc[ok,f].sum());r[f+"_lower"]=mass/n;r[f+"_upper"]=(mass+n-s)/n
        if s:
            z=g.loc[ok]
            r.update(rh_mean=float(z.point_rh.mean()),rh_sd=float(z.point_rh.std(ddof=0)),
                rh_ge95=float(z.point_rh.ge(.95).mean()),cloud_mean=float(z.point_cloud_fraction.mean()),
                log_lwc_mean=float(np.log1p(z.point_lwc_g_m3/.01).mean()),lwc_ge001=float(z.point_lwc_g_m3.ge(.01).mean()),
                p_hgb_mean=float(z.p_hgb.mean()),height_offset_mean=float((z.ELEVATION+2-z.lowest_center_gpm).mean()))
        rows.append(r)
    s=pd.DataFrame(rows)
    s["abs_lat"]=abs(s.LATITUDE);s["sin_lat"]=np.sin(np.deg2rad(s.LATITUDE))
    s["sin_lon"]=np.sin(np.deg2rad(s.LONGITUDE));s["cos_lon"]=np.cos(np.deg2rad(s.LONGITUDE))
    s["log_elev"]=np.log1p(np.maximum(0,s.ELEVATION))
    return s

def spatial_cv(s):
    q=s.copy();target="observed_common_frequency"
    r=dict(sites=len(q),zones=int(q.zone.nunique()),positive_sites=int(q.common_fg.gt(0).sum()),gate=False,models={},paired={})
    if len(q)<30 or r["zones"]<5 or r["positive_sites"]<5:return r,q
    # Keep gate for each source fold; report insufficient support, never
    # switch to an easier fold after examining outcomes.
    for _,v in q.groupby("zone"):
        a=q[~q.zone.isin(v.zone)]
        if len(a)<20 or a.common_fg.gt(0).sum()<5:
            r["blocked"]="source fold support";return r,q
    for f in set(sum(MODELS.values(),[])+[target]):
        if not np.isfinite(q[f]).all():raise ValueError("nonfinite eligible site "+f)
    for name in ["constant",*MODELS]:q["pred_"+name]=np.nan
    for zone,v in q.groupby("zone",sort=True):
        a=q[q.zone.ne(zone)]
        q.loc[v.index,"pred_constant"]=a[target].mean()
        for name,fields in MODELS.items():
            q.loc[v.index,"pred_"+name]=fit_predict(a[fields],a[target],v[fields])
    r["gate"]=True
    r["models"]={k:rate_metrics(q[target],q["pred_"+k]) for k in ["constant",*MODELS]}
    for a,b in [("geometry","geometry_rh"),("geometry_rh","geometry_rh_cloud"),
                ("geometry_rh_cloud","geometry_rh_cloud_liquid"),
                ("geometry_rh","geometry_rh_cloud_liquid"),
                ("geometry_rh_cloud_liquid","geometry_rh_cloud_liquid_probability")]:
        r["paired"][a+"__"+b]=zone_gain(q[target],q["pred_"+a],q["pred_"+b],q.zone)
    return r,q
