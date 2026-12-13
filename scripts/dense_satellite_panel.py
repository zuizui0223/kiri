"""V0.29: metadata-selected dense station cells, independent 2021 test year.

Two separate targets: fixed calendar panel and outcome-conditioned discordant
pair challenge. The latter is NOT a prevalence or probability calibration set.
"""
import argparse, concurrent.futures, hashlib, io, json, pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.satellite_station_panel import REGION,block,heldout,inventory
from scripts.satellite_subgrid_audit import solar_regime,pair_rows,variants,group_counts
from scripts.external_profile_benchmark import counts

YEAR=2021
MAX_SITES=6
MAX_SCAN_TIMES_PER_REGIME=96
MIN_SEPARATION_KM=.5
KEYS=["slot","cell_lat","cell_lon"]
def digest(value):
    return hashlib.sha256(("kiri-v029:"+str(value)).encode()).hexdigest()
def cell(lat,lon):
    return np.floor(np.asarray(lat,float)*4+.5)/4,(np.floor(np.asarray(lon,float)*4+.5)/4+360)%360
def nonboundary(lat,lon):
    a=np.asarray(lat,float)*4;b=np.asarray(lon,float)*4
    return (abs(a-np.floor(a)-.5)>1e-8)&(abs(b-np.floor(b)-.5)>1e-8)
def distance(lat1,lon1,lat2,lon2):
    p,q=np.deg2rad([lat1,lat2]);dl=np.deg2rad(lon1-lon2)
    a=np.sin((p-q)/2)**2+np.cos(p)*np.cos(q)*np.sin(dl/2)**2
    return float(12742*np.arcsin(np.sqrt(np.clip(a,0,1))))
def fixed_schedule():
    return pd.DatetimeIndex([pd.Timestamp(year=YEAR,month=m,day=d,hour=h,tz="UTC")
            for m in range(1,13) for d in (1,8,15,22) for h in range(0,24,3)])
def choose_sites(h):
    """Metadata-only selection, exclude collocated aliases and singletons."""
    h=h.copy()
    h=h[nonboundary(h.LAT,h.LON)].copy()
    h["cell_lat"],h["cell_lon"]=cell(h.LAT,h.LON)
    h["rank"]=h.id.map(digest)
    frames=[]
    for _,g in h.sort_values("rank").groupby(["cell_lat","cell_lon"]):
        selected=[]
        for r in g.itertuples():
            if all(distance(r.LAT,r.LON,s.LAT,s.LON)>=MIN_SEPARATION_KM for s in selected):
                selected.append(r)
            if len(selected)==MAX_SITES:break
        if len(selected)>=2:frames.append(g.loc[[r.Index for r in selected]])
    return pd.concat(frames,ignore_index=True) if frames else h.iloc[:0].copy()
def mixed_pairs(d):
    """Avoid iterating over the many all-negative cell-times."""
    if not len(d):return pair_rows(d)
    q=d.copy()
    q["cell_lat"],q["cell_lon"]=cell(q.LATITUDE,q.LONGITUDE)
    g=q.groupby(KEYS).fog.transform("nunique")
    return pair_rows(q[g.eq(2)])
def eligible_pairs(d):
    p=mixed_pairs(d)
    return variants(p)["within_10min_separated"].copy()
def challenge_groups(p):
    """Select from discordant groups only; never use contrast magnitude."""
    if p.empty:return p[KEYS+["day"]].drop_duplicates()
    q=p[KEYS+["day"]].drop_duplicates().copy()
    q["rank"]=[digest(f"group:{t.isoformat()}:{y}:{x}") for t,y,x in q[KEYS].itertuples(index=False,name=None)]
    q["month"]=q.slot.dt.month
    q=q.sort_values("rank").groupby(["cell_lat","cell_lon","day"]).head(1)
    q=q.sort_values("rank").groupby(["cell_lat","cell_lon","month"]).head(2)
    times=sorted(q.slot.unique(),key=lambda t:digest("scan:"+pd.Timestamp(t).isoformat()))[:MAX_SCAN_TIMES_PER_REGIME]
    return q[q.slot.isin(times)][KEYS+["day"]].sort_values(KEYS).reset_index(drop=True)
def support(d,p):
    variants0=variants(p)
    v={k:group_counts(x) for k,x in variants0.items()}
    if len(p):
        strong=p.merge(d[["STATION","slot","visibility_m"]],left_on=["neg_station","slot"],right_on=["STATION","slot"],how="left",validate="many_to_one")
        strong=strong[strong.visibility_m.ge(5000)&strong.lag_min.le(10)&strong.distance_km.ge(.5)]
    else:strong=p
    v["within_10min_separated_negative_visibility_ge5000"]=group_counts(strong)
    base=v["within_10min_separated"]
    return dict(counts=counts(d),potential_pairs=v,passes_pair_support=(base["mixed_column_times"]>=30 and base["days"]>=10 and base["positive_stations"]>=10))
def panel(prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True);prior=pathlib.Path(prior)
    plan=json.loads((prior/"plan.json").read_text())
    if plan["year"]!=2024:raise ValueError("wrong frozen 2024 training inventory")
    forbidden={str(x["id"]) for x in plan["sites"]}
    forbidden.update(pd.read_csv(prior/"labelled.csv.gz",usecols=["STATION"],dtype=str).STATION.unique())
    s=gv.session();ids=inventory(s,YEAR)
    h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    w,e,ss,n=REGION
    h=h[h.id.isin(ids)&~h.id.isin(forbidden)&h.LON.between(w,e)&h.LAT.between(ss,n)&
         h["ELEV(M)"].between(-100,5000)&(h.BEGIN<=YEAR*10000+1231)&(h.END>=YEAR*10000+101)].drop_duplicates("id").copy()
    h["block"]=[block(x,y) for x,y in zip(h.LON,h.LAT)]
    h=h[h.block.map(heldout)].copy()
    chosen=choose_sites(h);fixed=fixed_schedule()
    (out/"plan.json").write_text(json.dumps(dict(year=YEAR,forbidden_training_station_ids=len(forbidden),
         metadata_candidates=len(h),sites=chosen[["id","block","cell_lat","cell_lon","LAT","LON","ELEV(M)"]].to_dict("records"),
         fixed_schedule=fixed.astype(str).tolist(),challenge=dict(min_separation_km=.5,max_time_lag_min=10,
           one_per_cell_day=True,max_per_cell_month_per_regime=2,max_scan_times_per_regime=MAX_SCAN_TIMES_PER_REGIME),
         selection="metadata only, no labels inspected before station selection"),indent=2,allow_nan=False))
    if len(chosen)<2:raise RuntimeError("no distinct colocated metadata sites")
    gv.YEAR=YEAR;rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        fs={ex.submit(gv.process,(ids[r.id],r.block)):r for r in chosen.itertuples()}
        for f in concurrent.futures.as_completed(fs):
            r=fs[f]
            try:
                d,m=f.result()
                yy,xx=cell(d.LATITUDE,d.LONGITUDE)
                ok=(d.STATION.eq(r.id)&d.LONGITUDE.between(w,e)&d.LATITUDE.between(ss,n)&
                    d.ELEVATION.between(-100,5000)&nonboundary(d.LATITUDE,d.LONGITUDE)&
                    (yy==r.cell_lat)&(xx==r.cell_lon))
                d=d[ok].copy()
                d=d[[block(x,y)==r.block for x,y in zip(d.LONGITUDE,d.LATITUDE)]].copy() if len(d) else d
                d["cell_lat"]=r.cell_lat;d["cell_lon"]=r.cell_lon;d["block"]=r.block;d["heldout_block"]=True;d["split"]="test"
                rows.append(d);m.update(cell_matched_rows=len(d),station=r.id)
            except Exception as exc:m=dict(key=ids[r.id],station=r.id,status="failed",error=repr(exc))
            ledger.append(m)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not rows:raise RuntimeError("no actual reports")
    d=pd.concat(rows,ignore_index=True)
    if d.duplicated(["STATION","slot"]).any() or set(d.STATION)&forbidden:raise ValueError("duplicate or training station overlap")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d.to_csv(out/"hourly_observations.csv.gz",index=False)
    q=d[d.fog.isin([0,1])].copy().reset_index(drop=True)
    q["illumination"]=solar_regime(q)
    regular=q[q.slot.isin(fixed)].copy()
    regular.to_csv(out/"calendar_labelled.csv.gz",index=False)
    # Exclude all dates of the regular panel, not just its sampled hours.
    challenge=q[~q.slot.dt.normalize().isin(fixed.normalize().unique())].copy()
    report=dict(status="independent_dense_station_support_not_satellite_skill",year=YEAR,
       metadata_candidates=len(h),planned_sites=len(chosen),planned_cells=int(chosen.groupby(["cell_lat","cell_lon"]).ngroups),
       downloaded=sum(m["status"]=="ok" for m in ledger),hourly_rows=len(d),labelled_rows=len(q),
       regular_scheduled_slots=len(fixed),regular_labelled_slots=int(regular.slot.nunique()),regimes={})
    selected_rows=[]
    for regime in ("day","night"):
        a=regular[regular.illumination.eq(regime)].copy();p=mixed_pairs(a)
        c=challenge[challenge.illumination.eq(regime)].copy();candidates=eligible_pairs(c)
        selected=challenge_groups(candidates)
        z=c.merge(selected[KEYS],on=KEYS,how="inner",validate="many_to_one") if len(selected) else c.iloc[:0].copy()
        pz=mixed_pairs(z)
        selected.to_csv(out/f"challenge_{regime}_groups.csv",index=False)
        if len(pz):pz.to_csv(out/f"challenge_{regime}_pairs.csv.gz",index=False)
        selected_rows.append(z)
        report["regimes"][regime]=dict(calendar=support(a,p),challenge_candidate=group_counts(candidates),
            challenge_selected=support(z,pz),challenge_scan_times=int(z.slot.nunique()))
    z=pd.concat(selected_rows,ignore_index=True)
    if z.duplicated(["STATION","slot"]).any() or set(z.day)&set(regular.day):raise ValueError("overlap between panels")
    z.to_csv(out/"challenge_labelled.csv.gz",index=False)
    report["warning"]="Calendar estimates are conditional on dense sites and fixed times. Challenge labels select mixed cell-times; evaluate paired ranking only, never prevalence, fog hours, calibration or unweighted overall Brier. Nominal cell and illumination await actual ERA5/satellite matching."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
    if report["downloaded"]<.8*report["planned_sites"]:raise RuntimeError("insufficient station acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args();panel(a.prior,a.out)
