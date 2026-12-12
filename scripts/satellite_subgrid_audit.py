"""Audit station-level evidence for spectral information below native NWP scale.

Potential pairs use nominal nearest .25-degree cells; actual predictions use
stored native coordinates and actual scan pixel IDs. No pixel-scale truth.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.satellite_metrics import solar_elevation
from scripts.external_profile_benchmark import counts,enough
from scripts.satellite_station_panel import heldout

def solar_regime(d):
    result=np.full(len(d),"twilight",dtype=object)
    for _,ix in d.groupby("slot").indices.items():
        t=d.slot.iloc[ix[0]]
        a=solar_elevation(t,d.LONGITUDE.iloc[ix],d.LATITUDE.iloc[ix])
        result[ix]=np.where(a>=10,"day",np.where(a<=-5,"night","twilight"))
    return result

def pair_rows(d,model_names=(),actual=False):
    """All positive-negative station pairs, each within one native cell/slot.
    Each group contributes at most one equally weighted mean to each summary.
    """
    q=d.copy()
    if actual:
        keys=["slot","era5_native_lat","era5_native_lon"]
        if q[keys].isna().any().any():raise ValueError("missing actual native keys")
        if not {"scan_key","sat_x","sat_y"}<=set(q):raise ValueError("missing satellite pixel keys")
    else:
        q["nominal_lat"]=np.floor(q.LATITUDE*4+.5)/4
        q["nominal_lon"]=(np.floor(q.LONGITUDE*4+.5)/4+360)%360
        keys=["slot","nominal_lat","nominal_lon"]
    if q.duplicated(["STATION","slot"]).any():raise ValueError("duplicate station-time")
    q["obs_time"]=pd.to_datetime(q.time,utc=True,errors="raise")
    for name in model_names:
        if not q[name].between(0,1).all():raise ValueError("invalid predictions "+name)
    rows=[]
    for key,g in q.groupby(keys,sort=True):
        pos=g[g.fog.eq(1)];neg=g[g.fog.eq(0)]
        if pos.empty or neg.empty:continue
        for p in pos.itertuples(index=False):
            for n in neg.itertuples(index=False):
                if p.STATION==n.STATION:raise ValueError("identical station")
                # Close nominal-time matches may still be temporally separated.
                lag=abs((p.obs_time-n.obs_time).total_seconds())/60
                phi1,phi2=np.deg2rad([p.LATITUDE,n.LATITUDE])
                dl=np.deg2rad(p.LONGITUDE-n.LONGITUDE)
                a=np.sin((phi1-phi2)/2)**2+np.cos(phi1)*np.cos(phi2)*np.sin(dl/2)**2
                dist=2*6371*np.arcsin(np.sqrt(np.clip(a,0,1)))
                if not np.isfinite(dist) or not np.isfinite(lag):raise ValueError("invalid pair coordinates/time")
                r=dict(slot=key[0],day=p.day,cell_lat=key[1],cell_lon=key[2],
                       pos_station=p.STATION,neg_station=n.STATION,lag_min=lag,distance_km=float(dist),
                       elevation_difference_m=abs(p.ELEVATION-n.ELEVATION),
                       block_pos=p.block,block_neg=n.block)
                if actual:
                    if p.scan_key!=n.scan_key:raise ValueError("multiple satellite scans within slot")
                    if min(p.sat_x,p.sat_y,n.sat_x,n.sat_y)<0:raise ValueError("invalid matched satellite index")
                    r["pixel_relation"]="same" if (p.sat_x,p.sat_y)==(n.sat_x,n.sat_y) else "different"
                for name in model_names:
                    a,b=getattr(p,name),getattr(n,name)
                    r[name+"_concordance"]=1. if a>b else .5 if a==b else 0.
                rows.append(r)
    columns=["slot","day","cell_lat","cell_lon","pos_station","neg_station","lag_min","distance_km",
             "elevation_difference_m","block_pos","block_neg"]+(["pixel_relation"] if actual else [])+[x+"_concordance" for x in model_names]
    return pd.DataFrame(rows,columns=columns)

def variants(p,actual=False):
    close=p[p.lag_min.le(10)]
    # Co-located duplicate stations may share an instrument; not evidence of
    # subgrid differences. Require separation for the principal close set.
    separated=close[close.distance_km.ge(.5)]
    v={"all_mixed_pairs":p,"within_10min_separated":separated,
       "within_10min_elevation_matched":separated[separated.elevation_difference_m.le(50)]}
    if actual:
        for r in ("same","different"):
            v["within_10min_"+r+"_satellite_pixel"]=separated[separated.pixel_relation.eq(r)]
            v["within_10min_elevation_matched_"+r+"_satellite_pixel"]=v["within_10min_"+r+"_satellite_pixel"].query("elevation_difference_m <= 50")
    return v

def group_counts(p):
    keys=["slot","cell_lat","cell_lon"]
    return dict(pairs=len(p),mixed_column_times=len(p.drop_duplicates(keys)),days=int(p.day.nunique()),
                positive_stations=int(p.pos_station.nunique()),negative_stations=int(p.neg_station.nunique()),
                distinct_site_pairs=int(p[["pos_station","neg_station"]].apply(lambda x:tuple(sorted(x)),axis=1).nunique()) if len(p) else 0)

def bootstrap_means(groups,delta,cluster,draws=2000):
    # Cluster-weighted resampling of group-level sums/counts; separate cluster
    # sensitivities, not simultaneous spatial/temporal uncertainty.
    a=groups.groupby(cluster)[delta].agg(["sum","size"])
    if len(a)<5:return None
    rng=np.random.default_rng(27026)
    ix=rng.integers(0,len(a),size=(draws,len(a)))
    vals=a["sum"].to_numpy()[ix].sum(axis=1)/a["size"].to_numpy()[ix].sum(axis=1)
    return dict(clusters=len(a),interval95=np.quantile(vals,[.025,.975]).tolist())

def summarize(p,models=()):
    report=group_counts(p)
    if not len(p) or not models:return report
    keys=["slot","cell_lat","cell_lon"]
    features=[n+"_concordance" for n in models]
    g=p.groupby(keys)[features].mean().reset_index()
    g["day"]=g.slot.dt.strftime("%Y-%m-%d")
    # Coarse 2-degree blocks of native centers, not independent pair endpoints.
    g["cell_block"]=[f"{int(np.floor(((x+180)%360-180)/2))}:{int(np.floor(y/2))}" for y,x in zip(g.cell_lat,g.cell_lon)]
    report["mean_cell_concordance"]={n:float(g[n+"_concordance"].mean()) for n in models}
    report["paired_gain"]={}
    base="p_era5_concordance"
    for n in models:
        if n=="p_era5":continue
        g["gain"]=g[n+"_concordance"]-g[base]
        report["paired_gain"][n]=dict(mean=float(g.gain.mean()),day_cluster=bootstrap_means(g,"gain","day"),
                                      block_cluster=bootstrap_means(g,"gain","cell_block"))
    report["support_warning"]="descriptive sparse subset" if report["mixed_column_times"]<30 or report["days"]<10 or report["positive_stations"]<10 else "cluster intervals remain exploratory"
    return report

def load_panel(path,year):
    d=pd.read_csv(path,dtype={"STATION":str})
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if not d.slot.dt.year.eq(year).all() or d.duplicated(["STATION","slot"]).any():raise ValueError("wrong pinned panel")
    if not d.fog.isin([0,1]).all():raise ValueError("not binary label panel")
    if not d.block.map(heldout).eq(year==2022).all():raise ValueError("wrong frozen geographic split")
    d["illumination"]=solar_regime(d)
    return d

def panel_audit(train,test,out):
    a,b=load_panel(train,2024),load_panel(test,2022)
    if set(a.STATION)&set(b.STATION) or set(a.block)&set(b.block):raise ValueError("station/block overlap")
    report=dict(status="actual_station_panel_support_before_era5_satellite_filtering",roles={})
    for role,d,minimum in [("train",a[a.split.eq("train")],30),("cal",a[a.split.eq("cal")],15),("test",b,30)]:
        report["roles"][role]={}
        for regime,q in d.groupby("illumination"):
            p=pair_rows(q)
            v={k:group_counts(x) for k,x in variants(p).items()}
            report["roles"][role][regime]=dict(counts=counts(q),passes_label_gate_before_matching=enough(q,minimum),
                                               potential_same_native_column_pairs=v)
            if len(p):p.to_csv(out/f"potential_{role}_{regime}.csv.gz",index=False)
    report["warning"]="Nominal solar and cell indices; actual scan alignment, native coordinates, quality and feature support will reduce these counts. Same station-time is not a true subpixel map."
    return report

def prediction_audit(path,out):
    d=pd.read_csv(path,dtype={"STATION":str})
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if not d.slot.dt.year.eq(2022).all():raise ValueError("not frozen 2022 test")
    if not d.fog.isin([0,1]).all() or not d.block.map(heldout).all():raise ValueError("wrong test panel")
    if d.duplicated(["STATION","slot"]).any():raise ValueError("duplicate prediction keys")
    report=dict(status="posthoc_within_native_column_spectral_increment_audit",regimes={})
    for regime,q in d.groupby("illumination"):
        names=["p_era5","p_satellite","p_era5_thermal"]+(["p_era5_thermal_reflectance"] if regime=="day" else [])
        p=pair_rows(q,names,actual=True)
        v={k:summarize(x,names) for k,x in variants(p,actual=True).items()}
        report["regimes"][regime]=dict(counts=counts(q),contrasts=v)
        if len(p):p.to_csv(out/f"actual_{regime}_pairs.csv.gz",index=False)
    report["warning"]="Same-pixel comparison is a diagnostic, not a formal null: interaction with station covariates and geometry can still change rankings. Different-pixel skill is not measured 2 km or 90 m fog resolution. Site pairs repeat; day and spatial-block intervals are separate sensitivities."
    return report

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("panel");a.add_argument("--train",required=True);a.add_argument("--test",required=True)
    b=sub.add_parser("predictions");b.add_argument("--csv",required=True)
    for x in (a,b):x.add_argument("--out",required=True)
    args=p.parse_args();out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    report=panel_audit(args.train,args.test,out) if args.mode=="panel" else prediction_audit(args.csv,out)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":main()
