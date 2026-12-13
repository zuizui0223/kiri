"""V0.59 descriptive station-level occupancy, initiation and persistence audit.

Compare V0.55 raw and V0.57 onset-only predictions on EXACT same observations
and also on all weather-resolved calendar rows. No fit or external correction.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.temporal_exposure import expected_flows,ratio,rho,rate_metrics,site_bootstrap_gain
from kiri.transition_prior import shift_odds
from kiri.exposure_bounds import compare_ranks
KEYS=["STATION","slot"]
MODELS=["raw","onset_only"]
YEAR=2019
def read(path,cols):
    q=pd.read_csv(path,usecols=cols,dtype={"STATION":str},low_memory=False)
    q.slot=pd.to_datetime(q.slot,utc=True,errors="raise")
    return q

def build(parent,sensitivity):
    s=json.loads((parent/"summary.json").read_text());t=json.loads((sensitivity/"summary.json").read_text())
    if s["status"]!="frozen_2021_era5_transition_external_2019" or t["status"]!="exploratory_source_prior_transition_sensitivity":raise ValueError("wrong pinned parents")
    p=read(parent/"predictions.csv.gz",KEYS+["block","window","hour_in_window","ELEVATION","elevation_band","fog","lag1","baseline","recursive","q01","q11","hours_since_reset"])
    v=read(sensitivity/"point_sensitivity.csv.gz",KEYS+["panel","fog","previous","raw","onset_only"])
    v=v[v.panel.eq("external2019")].drop(columns="panel").copy()
    if len(p)!=561600 or len(v)!=len(p) or p.duplicated(KEYS).any() or v.duplicated(KEYS).any() or not p.slot.dt.year.eq(YEAR).all():raise ValueError("wrong calendar")
    q=p.merge(v,on=KEYS,validate="one_to_one",suffixes=("","_s"))
    for a,b in [("fog","fog_s"),("lag1","previous"),("recursive","raw")]:
        if not np.allclose(q[a],q[b],equal_nan=True,rtol=0,atol=1e-10):raise ValueError("source replay mismatch "+a)
    if len(q)!=len(p) or int(q.fog.notna().sum())!=171929 or int(q.fog.eq(1).sum())!=1314:raise ValueError("wrong known-label denominator")
    if q.STATION.nunique()!=520 or q.groupby(["STATION","window"]).size().ne(45).any() or not q.hour_in_window.between(3,47).all():raise ValueError("wrong feature lattice")
    q=q.sort_values(KEYS).reset_index(drop=True)
    q["half"]=np.where(q.window.str[-2:].eq("03"),"first","second")
    if q.groupby(["STATION","half"]).size().ne(540).any():raise ValueError("wrong fixed replicate half")
    groups=q.groupby(["STATION","window"],sort=False)
    q["linked"]=(q.slot-groups.slot.shift()).eq(pd.Timedelta(hours=1))
    if not q.linked.eq(q.hours_since_reset.gt(0)).all():raise ValueError("reset replay mismatch")
    q["previous_y"]=groups.fog.shift()
    known=q.linked&q.fog.isin([0,1])&q.lag1.isin([0,1])&q.previous_y.isin([0,1])
    if not q.loc[known,"lag1"].eq(q.loc[known,"previous_y"]).all():raise ValueError("observed edge replay mismatch")
    q["known_edge"]=known
    q["y_onset"]=np.where(known,(1-q.previous_y)*q.fog,np.nan)
    q["y_retained"]=np.where(known,q.previous_y*q.fog,np.nan)
    q["y_previous"]=q.previous_y.where(known)
    offset=float(t["offsets"]["q01"]["offset"])
    if not np.isclose(offset,-.8083789683808877,rtol=0,atol=1e-12):raise ValueError("offset changed")
    q["q01_corrected"]=shift_odds(q.q01,offset)
    for name,hazard in [("raw","q01"),("onset_only","q01_corrected")]:
        a=groups[name].shift()
        linked=q.linked
        onset,ret=expected_flows(a[linked],q.loc[linked,name],q.loc[linked,hazard],q.loc[linked,"q11"])
        q[name+"_previous"]=a.where(linked)
        q[name+"_onset"]=np.nan;q[name+"_retained"]=np.nan
        q.loc[linked,name+"_onset"]=onset;q.loc[linked,name+"_retained"]=ret
    return q

def aggregate(q,by):
    rows=[]
    for key,g in q.groupby(by,sort=True):
        key=(key,) if not isinstance(key,tuple) else key
        row=dict(zip(by,key));k=g.fog.isin([0,1]);e=g.known_edge;l=g.linked
        row.update(planned=len(g),known=int(k.sum()),observed_fog=int(g.fog.eq(1).sum()),planned_edges=int(l.sum()),
            known_edges=int(e.sum()),observed_previous_fog=int(g.y_previous.sum()),
            observed_onsets=int(g.y_onset.sum()),observed_retained=int(g.y_retained.sum()),
            positive_windows=int(g.loc[g.y_previous.eq(1),"window"].nunique()))
        row["observed_frequency"]=float(g.loc[k,"fog"].mean()) if k.any() else np.nan
        row["observed_onset_rate"]=float(g.loc[e,"y_onset"].mean()) if e.any() else np.nan
        row["observed_joint_rate"]=float(g.loc[e,"y_retained"].mean()) if e.any() else np.nan
        row["observed_persistence"]=float(ratio(row["observed_retained"],row["observed_previous_fog"]))
        row["label_coverage"]=row["known"]/row["planned"]
        row["edge_coverage"]=row["known_edges"]/row["planned_edges"]
        row["observed_lower"]=row["observed_fog"]/row["planned"]
        row["observed_upper"]=(row["observed_fog"]+row["planned"]-row["known"])/row["planned"]
        for name in ["baseline",*MODELS]:
            row[name+"_full_frequency"]=float(g[name].mean())
            row[name+"_frequency"]=float(g.loc[k,name].mean()) if k.any() else np.nan
        for name in MODELS:
            for mask,den in [(l,"full"),(e,"matched")]:
                n=int(mask.sum())
                on=float(g.loc[mask,name+"_onset"].sum());ret=float(g.loc[mask,name+"_retained"].sum());prev=float(g.loc[mask,name+"_previous"].sum())
                row[name+"_"+den+"_onset_rate"]=on/n if n else np.nan
                row[name+"_"+den+"_joint_rate"]=ret/n if n else np.nan
                row[name+"_"+den+"_persistence"]=float(ratio(ret,prev))
                row[name+"_"+den+"_expected_onsets"]=on
            pos=e&g.y_previous.eq(1)
            row[name+"_observed_start_persistence"]=float(g.loc[pos,"q11"].mean()) if pos.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

def summarize(s):
    r=dict(sites=len(s),known_labels=int(s.known.sum()),known_edges=int(s.known_edges.sum()),
      observed_positive_edges=int(s.observed_previous_fog.sum()),
      sites_without_labels=int(s.known.eq(0).sum()),sites_without_known_edges=int(s.known_edges.eq(0).sum()),
      label_coverage=float(s.known.sum()/s.planned.sum()),edge_coverage=float(s.known_edges.sum()/s.planned_edges.sum()),
      groups={})
    for key,g in [("known_ge30",s[s.known.ge(30)]),("coverage_ge80",s[s.label_coverage.ge(.8)]),
                  ("edges_ge30",s[s.known_edges.ge(30)]),("persistence_ge10_starts_3_windows",s[s.observed_previous_fog.ge(10)&s.positive_windows.ge(3)])]:
        z=dict(sites=len(g),positive_sites=int(g.observed_fog.gt(0).sum()),metrics={},gain={})
        if key.startswith("known") or key.startswith("coverage"):
            for name in ["baseline",*MODELS]:
                z["metrics"][name]={"matched":rate_metrics(g.observed_frequency,g[name+"_frequency"]),
                                    "full_vs_known":rate_metrics(g.observed_frequency,g[name+"_full_frequency"])}
            z["gain"]=site_bootstrap_gain(g.observed_frequency,g.raw_frequency,g.onset_only_frequency)
        elif key.startswith("edges"):
            for name in MODELS:
                z["metrics"][name]={f:rate_metrics(g["observed_"+f],g[name+"_matched_"+f]) for f in ("onset_rate","joint_rate")}
            z["gain"]={f:site_bootstrap_gain(g["observed_"+f],g["raw_matched_"+f],g["onset_only_matched_"+f]) for f in ("onset_rate","joint_rate")}
        else:
            for name in MODELS:
                z["metrics"][name]={"matched_model_start":rate_metrics(g.observed_persistence,g[name+"_matched_persistence"]),
                    "observed_start_oracle":rate_metrics(g.observed_persistence,g[name+"_observed_start_persistence"])}
            z["observed_frequency_persistence_rho"]=rho(g.observed_frequency,g.observed_persistence)
            z["corrected_frequency_persistence_rho"]=rho(g.onset_only_frequency,g.onset_only_matched_persistence)
            z["gain"]=site_bootstrap_gain(g.observed_persistence,g.raw_matched_persistence,g.onset_only_matched_persistence)
        r["groups"][key]=z
    # Full-score ranks are fixed; observational missingness remains bounded.
    # Compare only pairs whose OBSERVED ordering is determined for all fills.
    for name in MODELS:
        x=s.assign(score_lower=s[name+"_full_frequency"],score_upper=s[name+"_full_frequency"])
        r[name+"_observation_bound_order"]=compare_ranks(x)
    return r

def repeatability(h):
    a=h[h.half.eq("first")].drop(columns="half");b=h[h.half.eq("second")].drop(columns="half")
    q=a.merge(b,on="STATION",validate="one_to_one",suffixes=("_first","_second"))
    r={}
    for name,mask,cols in [
        ("occupancy",q.known_first.ge(30)&q.known_second.ge(30),["observed_frequency","raw_frequency","onset_only_frequency","raw_full_frequency","onset_only_full_frequency"]),
        ("onset",q.known_edges_first.ge(30)&q.known_edges_second.ge(30),["observed_onset_rate","raw_matched_onset_rate","onset_only_matched_onset_rate","raw_full_onset_rate","onset_only_full_onset_rate"]),
        ("persistence",q.observed_previous_fog_first.ge(5)&q.observed_previous_fog_second.ge(5)&q.positive_windows_first.ge(2)&q.positive_windows_second.ge(2),["observed_persistence","raw_matched_persistence","onset_only_matched_persistence","raw_full_persistence","onset_only_full_persistence"])]:
        z=q[mask]
        r[name]=dict(sites=len(z),rank_repeatability={c:rho(z[c+"_first"],z[c+"_second"]) for c in cols})
    return r

def run(parent,sensitivity,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    q=build(pathlib.Path(parent),pathlib.Path(sensitivity))
    s=aggregate(q,["STATION","elevation_band"])
    h=aggregate(q,["STATION","half"])
    report=dict(status="descriptive_site_temporal_exposure_audit",source_runs=[49047898112,49057915346],
        all=summarize(s),elevation={k:summarize(v) for k,v in s.groupby("elevation_band")},
        paired_calendar_halves=repeatability(h))
    s.to_csv(out/"station_exposure.csv.gz",index=False)
    h.to_csv(out/"station_calendar_halves.csv.gz",index=False)
    report["warning"]="Previously inspected 2019 panel; descriptive equal-site rates, not an independent confirmation or annual exposure validation. Full 45 target hours/window after three-hour warmup. Observed frequency conditional on known labels; onset/joint rates conditional on known actual adjacent transitions and matched model edges. Full scores need not be calibrated; full-vs-known comparison may be biased by reporting. Persistence is ratio of expected joint positive edges to expected previous positives, not physical duration; observed-start oracle uses labels and is nondeployable. Separate known/coverage gates and fixed monthly calendar halves (3rd vs 17th) quantify support and temporal repeatability, not independent annual reliability. Observation bounds use worst-case unlabelled hours, fixed score ordering not an error interval. No ecology-map release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","sensitivity","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.parent,a.sensitivity,a.out)
