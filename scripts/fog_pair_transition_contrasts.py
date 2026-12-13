"""V0.75 direct formation/retention contrasts after simultaneous prior states."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scripts.fog_pair_local_weather_balance import metadata,lattice
from scripts.fog_pair_year_recurrence import frozen,YEARS
from kiri.fog_transition_contrast_support import evaluate,STATES,MODES,MIN_EDGES,MIN_DAYS,MIN_BLOCKS,MIN_DISCORDANT_DAYS

KEYS=["station_a","station_b","caliper","method","year"]
def summarize(g):
    v=g[g.support_gate].copy()
    w=v[v.event_gate]
    def counts(q):
        z=q.direction*q.delta
        return dict(pairs=len(q),same=int(z.gt(1e-12).sum()),opposite=int(z.lt(-1e-12).sum()),
            ties=int(z.abs().le(1e-12).sum()),median_aligned_delta=float(z.median()) if len(q) else None,
            median_edges=float(q.edges.median()) if len(q) else None)
    r=dict(selected=len(g),support=counts(v),event_informative=counts(w),
        all_edges=int(g.edges.sum()),all_a_only=int(g.a_only.sum()),all_b_only=int(g.b_only.sum()))
    if len(v):
        r["aligned_block_lower_positive"]=int((v.aligned_lower>0).sum())
        r["aligned_block_upper_negative"]=int((v.aligned_upper<0).sum())
    return r

def recurrence(g,gate):
    z=g.copy();z["aligned"]=(z.direction*z.delta).where(g[gate])
    w=z.pivot(index=["station_a","station_b"],columns="year",values="aligned").reindex(columns=YEARS)
    a=w.to_numpy(float);ok=np.isfinite(a).all(axis=1)
    return dict(selected=len(w),both_evaluable=int(ok.sum()),
      both_same_direction=int((ok&(a>1e-12).all(axis=1)).sum()),
      both_any_reversal=int((ok&(a< -1e-12).any(axis=1)).sum()),
      both_any_tie=int((ok&(abs(a)<=1e-12).any(axis=1)).sum()))

def run(root,reportroot,weatherroot,local,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,q=frozen(root)
    meta=json.loads((pathlib.Path(local)/"summary.json").read_text())
    if meta["status"]!="frozen_pair_observed_local_weather_sensitivity" or len(q)!=70 or p["unique_pairs"]!=39 or len(s)!=71:
        raise ValueError("wrong parent")
    rows=[]
    for year in YEARS:
        d=metadata(reportroot,year)
        wroot=pathlib.Path(weatherroot)/f"frozen-pair-local-weather-v074-{year}"
        w=pd.read_csv(wroot/"weather.csv.gz",dtype={"STATION":str})
        info=json.loads((wroot/"summary.json").read_text())
        if info!=meta["support"][str(year)]:raise ValueError("V0.74 weather support changed")
        a=lattice(d,w,s,year)
        pairrows=[]
        for sa,sb in q[["station_a","station_b"]].drop_duplicates().itertuples(index=False,name=None):
            pairrows.extend(dict(station_a=sa,station_b=sb,**r) for r in evaluate(a[sa],a[sb]))
        z=q.merge(pd.DataFrame(pairrows),on=["station_a","station_b"],validate="many_to_many").assign(year=year)
        if len(z)!=70*len(STATES)*len(MODES) or z.duplicated(KEYS+["prior_state","weather_mode"]).any():
            raise ValueError("pair-state denominator")
        lo=z.block95.map(lambda x:x[0] if x is not None else np.nan)
        hi=z.block95.map(lambda x:x[1] if x is not None else np.nan)
        z["aligned_lower"]=np.where(z.direction.eq(1),lo,-hi)
        z["aligned_upper"]=np.where(z.direction.eq(1),hi,-lo)
        z["event_support"]=z.support_gate&z.event_gate
        rows.append(z.drop(columns="block95"))
    d=pd.concat(rows,ignore_index=True);d.to_csv(out/"pair_transition_contrasts.csv.gz",index=False)
    report=dict(status="conditional_synchronous_fog_transition_contrast",source_runs=[49071725808,49071012236,49069648423],
      support_gate=dict(edges=MIN_EDGES,days=MIN_DAYS,blocks=MIN_BLOCKS),event_gate_discordant_days=MIN_DISCORDANT_DAYS,groups={})
    for (c,m),g in d.groupby(["caliper","method"]):
        r={}
        for (state,mode),v in g.groupby(["prior_state","weather_mode"]):
            r[state+"__"+mode]=dict(years={str(y):summarize(w) for y,w in v.groupby("year")},
              recurrence_support=recurrence(v,"support_gate"),recurrence_event_informative=recurrence(v,"event_support"))
        # Contribution of each previous-state category to signed current
        # occupancy on the SAME valid transition subset, not annual rates.
        r["transition_subset_decomposition"]={}
        for (year,mode),v in g.groupby(["year","weather_mode"]):
            a=v[v.prior_state.eq("all")&v.support_gate]
            x=v[v.prior_state.ne("all")].merge(a[["station_a","station_b","edges"]],on=["station_a","station_b"],suffixes=("","_total"),validate="many_to_one")
            if len(x):
                x["contribution"]=x.direction*(x.a_only-x.b_only)/x.edges_total
                v0=x.groupby("prior_state").contribution.median()
                r["transition_subset_decomposition"][f"{year}_{mode}"]=dict(pairs=len(a),median_contribution={k:float(z) for k,z in v0.items()})
            else:r["transition_subset_decomposition"][f"{year}_{mode}"]=dict(pairs=0)
        report["groups"][c+"__"+m]=r
    report["warning"]="New conditional estimand, not repair or relaxation of V0.74 annual support. Reuse frozen 2017 discovery directions and exact 2018/19 report/weather keys. Both current and prior labels known, simultaneous reports within20min and actual prior intervals40–80min; prior both clear estimates formation, both fog estimates retention, mixed prior is descriptive occupancy difference. Weather calipers unchanged from V0.74, use only prior-hour weather; previous clear does not guarantee no fog between reports. All valid vs complete vs primary/strict matched weather subsets, edge-weighted conditional differences, not annual or same seasonal composition across pairs. Report all pair-year denominators including zero support, fixed gate100 edges/30 days/10 ten-day blocks, separate event informativeness >=5 discordant days. Event-selected summaries not representative. Within-pair ten-day block bootstrap descriptive, not simultaneous inference or adjustment for selecting prior pairs. Counts across pairs not independent regional replicates. Median component contributions need not sum to median total. Reused years, no new independent validation, no causal residual fog mechanism or species effect."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for g,v in report["groups"].items():
        compact[g]={k:dict(recurrence=z["recurrence_support"],event=z["recurrence_event_informative"],years={y:dict(support=x["support"],event=x["event_informative"],all_edges=x["all_edges"]) for y,x in z["years"].items()}) for k,z in v.items() if k.startswith(("both_clear__","both_fog__"))}
    print(json.dumps(dict(status=report["status"],groups=compact),allow_nan=False))
if __name__=="__main__":
    a=argparse.ArgumentParser()
    for k in ("root","reportroot","weatherroot","local","out"):a.add_argument("--"+k,required=True)
    q=a.parse_args();run(q.root,q.reportroot,q.weatherroot,q.local,q.out)
