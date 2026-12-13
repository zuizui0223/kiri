"""V0.76 endpoint-specific transitions at fixed common 1/3-hour observations."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_endpoint_transition import valid_edges,measure,LAGS,METRICS,GATES
from scripts.fog_pair_local_weather_balance import metadata,lattice
from scripts.fog_pair_year_recurrence import frozen,YEARS

KEYS=["station_a","station_b","caliper","method","year"]
def summarize(v):
    def stat(q):
        a=q.direction*q.delta
        return dict(evaluable=len(q),same=int(a.gt(1e-12).sum()),opposite=int(a.lt(-1e-12).sum()),
            ties=int(a.abs().le(1e-12).sum()),median_aligned=float(a.median()) if len(q) else None,
            median_edges=float(q.edges.median()) if len(q) else None,
            positive_block_lower=int(q.aligned_lower.gt(0).sum()))
    q=v[v.gate]
    return dict(selected=len(v),support=stat(q),event_informative=stat(q[q.event_gate]))
def recurrence(v,gate):
    a=v.assign(aligned=(v.direction*v.delta).where(gate)).pivot(index=["station_a","station_b"],columns="year",values="aligned").reindex(columns=YEARS).to_numpy(float)
    ok=np.isfinite(a).all(axis=1)
    return dict(selected=len(a),both_evaluable=int(ok.sum()),both_same_direction=int((ok&(a>1e-12).all(axis=1)).sum()),
        both_any_reversal=int((ok&(a< -1e-12).any(axis=1)).sum()),both_any_tie=int((ok&(abs(a)<=1e-12).any(axis=1)).sum()))
def run(root,reports,weather,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,q=frozen(root)
    old=pd.read_csv(pathlib.Path(prior)/"pair_transition_contrasts.csv.gz",dtype={"station_a":str,"station_b":str})
    old=old[old.prior_state.eq("all")&old.weather_mode.eq("all_valid")]
    if len(old)!=140 or len(q)!=70 or p["unique_pairs"]!=39:raise ValueError("frozen denominator")
    pieces=[]
    for year in YEARS:
        d=metadata(reports,year)
        w=pd.read_csv(pathlib.Path(weather)/f"frozen-pair-local-weather-v074-{year}"/"weather.csv.gz",dtype={"STATION":str})
        a=lattice(d,w,s,year);rows=[]
        for sa,sb in q[["station_a","station_b"]].drop_duplicates().itertuples(index=False,name=None):
            x,y=a[sa],a[sb]
            masks={lag:valid_edges(x,y,lag) for lag in LAGS}
            both=masks[1]&masks[3]
            for lag in LAGS:
                for subset,m in [("all",masks[lag]),("common_terminal",both)]:
                    z=measure(x,y,lag,m);metrics=z.pop("metrics")
                    for k,r in metrics.items():
                        r=dict(r);ci=r.pop("block95")
                        rows.append(dict(station_a=sa,station_b=sb,lag=lag,subset=subset,metric=k,**z,**r,
                            lower=ci[0] if ci else None,upper=ci[1] if ci else None))
        z=q.merge(pd.DataFrame(rows),on=["station_a","station_b"],validate="many_to_many").assign(year=year)
        if len(z)!=70*2*2*len(METRICS) or z.duplicated(KEYS+["lag","subset","metric"]).any():raise ValueError("pair result denominator")
        chk=z[z.lag.eq(1)&z.subset.eq("all")&z.metric.eq("current")].merge(old[old.year.eq(year)][KEYS+["edges","a_only","b_only"]],on=KEYS,validate="one_to_one",suffixes=("","_old"))
        if len(chk)!=70 or not chk.edges.eq(chk.edges_old).all():raise ValueError("V0.75 edge replay")
        m=chk.edges.gt(0)
        if not np.allclose(chk.loc[m,"delta"],(chk.loc[m,"a_only"]-chk.loc[m,"b_only"])/chk.loc[m,"edges"],atol=1e-12,rtol=0):raise ValueError("V0.75 flow replay")
        pieces.append(z)
    d=pd.concat(pieces,ignore_index=True)
    for k in ("delta","lower","upper"):d[k]=pd.to_numeric(d[k],errors="raise").astype(float)
    d["aligned_lower"]=np.where(d.direction.eq(1),d.lower,-d.upper)
    d["aligned_upper"]=np.where(d.direction.eq(1),d.upper,-d.lower)
    d.to_csv(out/"pair_endpoint_transition_decomposition.csv.gz",index=False)
    report=dict(status="marginal_endpoint_transition_decomposition",source_runs=[49074252627,49071012236,49070245428],
        gates=GATES,groups={})
    for (c,m),v in d.groupby(["caliper","method"]):
        r={}
        for (lag,subset,metric),z in v.groupby(["lag","subset","metric"]):
            r[f"{lag}h__{subset}__{metric}"]=dict(years={str(y):summarize(g) for y,g in z.groupby("year")},
                recurrence=recurrence(z,z.gate),event_recurrence=recurrence(z,z.gate&z.event_gate))
        report["groups"][c+"__"+m]=r
    report["warning"]="V0.75 joint-prior-state/meteorology gates remain blocked; this is a new marginal estimand. Frozen 2017 discovery directions, 2018/19 observed synchronous start and end reports at common nominal slots, actual pair lag <=20min, actual within-site intervals 60 or180min ±20min. Three-hour q01/q11 are endpoint net transitions; unknown or observed intervening fog not constrained, never continuous duration. All common edges and common terminal timestamps for 1/3h sensitivity. Each endpoint conditions on its OWN prior state (different time subsets); no equivalent antecedent weather or causal effect. Exact current-state occupancy difference equals onset-flow plus retained-flow difference. Symmetric decomposition on identical valid edges: (1-pbar)delta q01 + pbar delta q11 + delta previous prevalence*(q11bar-q01bar); algebraic, not stationary equilibrium or causal attribution. Gates for q01 >=100 clear starts/30 days/10 blocks each endpoint, q11 >=20 fog starts/10 days/5 blocks each, overall >=100 edges/30 days/10 blocks. Separate event sensitivity >=5 onset or loss days across both endpoints. Components gated on both conditional rates. Ten-day block bootstrap fixed seed conditional on observed support; no independent pair inference, no simultaneous confidence. Reuse observed weather artifacts for exact geometry/time replay, no new weather matching. No annual extrapolation, no new independent years or biological results."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={g:{k:dict(recurrence=r["recurrence"],event=r["event_recurrence"],years={y:x["support"] for y,x in r["years"].items()}) for k,r in v.items() if "__all__" in k} for g,v in report["groups"].items()}
    print(json.dumps(dict(status=report["status"],groups=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","reports","weather","prior","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.root,a.reports,a.weather,a.prior,a.out)
