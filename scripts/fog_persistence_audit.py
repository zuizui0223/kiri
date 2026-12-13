"""V0.50 observed fog persistence; no weather model fit or downloads.

Reuses outcome-blind V0.29 station geometry and complete routine hourly
report shards. Missing hours, ambiguous labels and abnormal actual report
spacing break observed runs. No claim of continuous atmospheric fog.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from kiri.fog_persistence import lag_stats,positive_runs,sampling_capture
from kiri.satellite_metrics import solar_elevation
from scripts.satellite_station_panel import heldout
YEAR=2021
LAGS=(1,3,6,12,24)
SUMS=("pairs","previous_fog","next_fog","both_fog","clear_to_fog","fog_to_clear","expected_previous_fog","expected_next_fog","expected_both_fog")

def safe_ratio(a,b):
    return float(a/b) if b>0 else None

def summarize_lags(d):
    if not len(d):return {"stations":0}
    sums={k:float(d[k].sum()) for k in SUMS}
    r=dict(stations=int(d.STATION.nunique()),blocks=int(d.block.nunique()),
        stations_previous_fog=int(d.previous_fog.gt(0).sum()),**sums)
    r.update(observed_p11=safe_ratio(sums["both_fog"],sums["pairs"]),
        expected_p11=safe_ratio(sums["expected_both_fog"],sums["pairs"]),
        joint_fog_lift=safe_ratio(sums["both_fog"],sums["expected_both_fog"]),
        observed_persistence=safe_ratio(sums["both_fog"],sums["previous_fog"]),
        null_persistence=safe_ratio(sums["expected_both_fog"],sums["expected_previous_fog"]),
        observed_onset=safe_ratio(sums["clear_to_fog"],sums["pairs"]-sums["previous_fog"]),
        null_onset=safe_ratio(sums["expected_next_fog"]-sums["expected_both_fog"],sums["pairs"]-sums["expected_previous_fog"]))
    # Cluster sensitivity for observed minus exact null joint fraction.
    # This is a descriptive block bootstrap, not a permutation p-value.
    a=d.groupby("block")[["pairs","both_fog","expected_both_fog"]].sum().to_numpy(float)
    a=a[a[:,0]>0]
    if len(a)>=5:
        rng=np.random.default_rng(50)
        s=a[rng.integers(0,len(a),size=(1000,len(a)))].sum(axis=1)
        diff=(s[:,1]-s[:,2])/s[:,0]
        lift=np.divide(s[:,1],s[:,2],out=np.full(len(s),np.nan),where=s[:,2]>0)
        r["block_bootstrap_joint_excess95"]=np.quantile(diff,[.025,.975]).tolist()
        r["block_bootstrap_lift95"]=np.quantile(lift[np.isfinite(lift)],[.025,.975]).tolist() if np.isfinite(lift).any() else None
    return r

def summarize_runs(d):
    if not len(d):return {"runs":0}
    bounded=d[d.bounded_by_clear.eq(True)]
    r=dict(runs=len(d),stations=int(d.STATION.nunique()),positive_reports=int(d.positive_reports.sum()),
        bounded_runs=len(bounded),left_censored=int((~d.left_clear).sum()),right_censored=int((~d.right_clear).sum()),
        median_positive_reports=float(d.positive_reports.median()),
        positive_reports_in_runs_ge3=int(d.loc[d.positive_reports.ge(3),"positive_reports"].sum()),
        positive_reports_in_runs_ge6=int(d.loc[d.positive_reports.ge(6),"positive_reports"].sum()),
        bounded_length_distribution={str(k):int(v) for k,v in bounded.positive_reports.value_counts().sort_index().items()},
        phase_capture={})
    r["fraction_positive_reports_in_runs_ge3"]=safe_ratio(r["positive_reports_in_runs_ge3"],r["positive_reports"])
    r["fraction_positive_reports_in_runs_ge6"]=safe_ratio(r["positive_reports_in_runs_ge6"],r["positive_reports"])
    if len(bounded):
        r["bounded_median_reports"]=float(bounded.positive_reports.median())
        r["bounded_median_positive_span_hours"]=float(bounded.positive_span_hours.median())
        r["bounded_median_clear_bracket_hours"]=float(bounded.observed_clear_bracket_hours.median())
        for step in (3,6,12):
            r["phase_capture"][str(step)]={k:float(bounded[f"{k}_{step}h"].mean()) for k in ("any","two")}
    return r

def run(planroot,root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    plan=pd.read_csv(pathlib.Path(planroot)/"station_plan.csv",dtype={"id":str})
    if len(plan)!=240 or plan.id.duplicated().any():raise ValueError("wrong pinned station plan")
    files=sorted(pathlib.Path(root).rglob("hourly.csv.gz"))
    if len(files)!=4:raise ValueError("four pinned hourly shards required")
    use=["STATION","slot","time","fog","block","heldout_block"]
    d=pd.concat([pd.read_csv(f,usecols=use,dtype={"STATION":str}) for f in files],ignore_index=True)
    for k in ("slot","time"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or set(d.STATION)-set(plan.id) or not d.slot.dt.year.eq(YEAR).all():raise ValueError("wrong archive identity")
    if int(d.fog.notna().sum())!=1152639 or not d.fog.dropna().isin([0,1]).all():raise ValueError("wrong label archive")
    first=pd.Timestamp(f"{YEAR}-01-01",tz="UTC")
    times=pd.date_range(first,periods=8760,freq="h")
    group=(np.asarray(times.month)-1)*24+np.asarray(times.hour)
    by={k:v for k,v in d.groupby("STATION")}
    lag_rows=[];runs=[];station_rows=[]
    for row in plan.to_dict("records"):
        sid=row["id"];q=by.get(sid,d.iloc[:0])
        if len(q) and (not q.block.eq(row["block"]).all() or not q.heldout_block.eq(heldout(row["block"])).all()):raise ValueError("station block mismatch")
        idx=((q.slot-first).dt.total_seconds()/3600).to_numpy()
        if not np.equal(idx,idx.astype(int)).all() or ((idx<0)|(idx>=8760)).any():raise ValueError("hour lattice")
        idx=idx.astype(int)
        y=np.full(8760,np.nan);t=y.copy()
        y[idx]=q.fog.to_numpy(float);t[idx]=(q.time-first).dt.total_seconds().to_numpy()/60
        elev=float(row["elevation_m"])
        info=dict(STATION=sid,block=row["block"],heldout=heldout(row["block"]),elevation_m=elev)
        sun=np.asarray(solar_elevation(times,float(row["LON"]),float(row["LAT"])))
        if sun.shape!=y.shape:raise ValueError("solar shape")
        for lag in LAGS:
            for regime,mask in [("all",None),("night",sun<=-5),("day",sun>=10)]:
                lag_rows.append(dict(**info,lag_hours=lag,regime=regime,**lag_stats(y,t,group,lag,mask)))
        rr=positive_runs(y,t)
        for r in rr:
            r.update(info,start_slot=times[r["start"]].isoformat(),end_slot=times[r["end"]].isoformat())
            for step in (3,6,12):
                a,b=sampling_capture(r["start"],r["end"],step)
                r[f"any_{step}h"]=a;r[f"two_{step}h"]=b
        runs.extend(rr)
        bounded=[r for r in rr if r["bounded_by_clear"]]
        known=int(np.isfinite(y).sum());fg=int((y==1).sum())
        station_rows.append(dict(**info,planned_hours=8760,reported_hours=len(q),known_hours=known,positive_reports=fg,
            known_fraction=known/8760,observed_fog_fraction=safe_ratio(fg,known),runs=len(rr),bounded_runs=len(bounded),
            bounded_mean_reports=float(np.mean([r["positive_reports"] for r in bounded])) if bounded else None,
            fraction_positive_reports_in_runs_ge3=safe_ratio(sum(r["positive_reports"] for r in rr if r["positive_reports"]>=3),fg)))
    a=pd.DataFrame(lag_rows);b=pd.DataFrame(runs);s=pd.DataFrame(station_rows)
    if not len(b) or b.positive_reports.sum()!=d.fog.eq(1).sum():raise ValueError("run totals mismatch")
    a.to_csv(out/"station_lag_statistics.csv.gz",index=False)
    b.to_csv(out/"observed_runs.csv.gz",index=False)
    s.to_csv(out/"station_summary.csv",index=False)
    report=dict(status="observed_hourly_persistence_not_continuous_fog",source_run=48977944829,
       planned_stations=len(plan),known_labels=int(d.fog.notna().sum()),positive_reports=int(d.fog.eq(1).sum()),groups={})
    for name,sa,ra in [("all",a,b),("inherited_heldout_blocks",a[a.heldout],b[b.heldout]),
                        ("elevation_ge500",a[a.elevation_m.ge(500)],b[b.elevation_m.ge(500)]),
                        ("elevation_lt500",a[a.elevation_m.lt(500)],b[b.elevation_m.lt(500)])]:
        report["groups"][name]=dict(lags={f"{r}_{l}h":summarize_lags(g) for (r,l),g in sa.groupby(["regime","lag_hours"])},
             runs=summarize_runs(ra))
    eligible=s[s.known_fraction.ge(.7)&s.positive_reports.ge(20)&s.bounded_runs.ge(5)].copy()
    rho=spearmanr(eligible.observed_fog_fraction,eligible.bounded_mean_reports).statistic if len(eligible)>=3 and eligible.observed_fog_fraction.nunique()>1 and eligible.bounded_mean_reports.nunique()>1 else np.nan
    report["frequency_vs_run_length_descriptive"]=dict(stations=len(eligible),rho=float(rho) if np.isfinite(rho) else None,
      fixed_gate=">=70% known nominal hourly labels, >=20 positive reports, >=5 bounded runs")
    report["warning"]="Observed consecutive routine reports, not continuous fog duration; unknown labels/gaps/abnormal actual spacing censor runs. Exact permutation expectations condition on station-month-UTC-hour marginal label counts and observation mask. Long-lag pairs do not establish continuous fog. Block bootstrap descriptive, not a randomization p-value. Complete-run sampling capture assumes fixed hourly phase and known positives; selection may favor well-observed shorter runs. Not a global or annual-hour climatology, causal mechanism, or inverse-SDM covariate release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={k:{"lags":{n:{f:z.get(f) for f in ("pairs","both_fog","expected_both_fog","joint_fog_lift","observed_persistence","null_persistence","block_bootstrap_lift95")} for n,z in v["lags"].items()},"runs":v["runs"]} for k,v in report["groups"].items()}
    print(json.dumps(dict(status=report["status"],known_labels=report["known_labels"],positive_reports=report["positive_reports"],groups=compact,frequency_vs_run_length=report["frequency_vs_run_length_descriptive"]),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("planroot","root","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.planroot,a.root,a.out)
