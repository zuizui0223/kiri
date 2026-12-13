"""V0.77 illumination/season structure of frozen recurrent fog contrasts."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_calendar_partition import evaluate,HOURS,MIN_HOURS,MIN_DAYS,MIN_BLOCKS
from kiri.satellite_metrics import solar_elevation
from scripts.fog_pair_year_recurrence import frozen,YEARS
from scripts.fog_pair_local_weather_balance import metadata
from scripts.fog_pair_report_ascertainment import lattice

KEYS=["station_a","station_b","caliper","method","year"]
PAIR=KEYS[:-1]
def summary(g,field,gate):
    q=g[g[gate]&g[field].notna()]
    z=q[field]
    r=dict(selected=len(g),evaluable=len(q),same=int(z.gt(1e-12).sum()),opposite=int(z.lt(-1e-12).sum()),ties=int(z.abs().le(1e-12).sum()))
    if len(q):r.update(median_aligned=float(z.median()),median_mass=float(q.mass.median()),median_hours=float(q.hours.median()))
    return r
def recur(g,field,gate):
    z=g.assign(value=g[field].where(g[gate])).pivot(index=["station_a","station_b"],columns="year",values="value").reindex(columns=YEARS).to_numpy(float)
    ok=np.isfinite(z).all(axis=1)
    return dict(selected=len(z),both_evaluable=int(ok.sum()),both_same=int((ok&(z>1e-12).all(axis=1)).sum()),
        both_gap_ge005=int((ok&(z>=.005).all(axis=1)).sum()),both_any_reversal=int((ok&(z< -1e-12).any(axis=1)).sum()))
def run(root,reports,recurrence,climate,bounds,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,q=frozen(root)
    if len(q)!=70 or p["unique_pairs"]!=39:raise ValueError("frozen pairs")
    old=pd.read_csv(pathlib.Path(recurrence)/"pair_year_recurrence.csv.gz",dtype={"station_a":str,"station_b":str})
    c=pd.read_csv(pathlib.Path(climate)/"pair_year_climate_recurrence.csv.gz",dtype={"station_a":str,"station_b":str})
    b=pd.read_csv(pathlib.Path(bounds)/"pair_classification_bounds.csv.gz",dtype={"station_a":str,"station_b":str})
    b=b[b.year.isin(YEARS)&b.frame.eq("full")]
    if any(len(x)!=140 or x.duplicated(KEYS).any() for x in (old,c,b)):raise ValueError("parent pair-year identity")
    c["climate_both_years"]=c.groupby(PAIR).climate_caliper_ok.transform("all")
    rows=[]
    for year in YEARS:
        d=metadata(reports,year);a=lattice(d,s,year)
        t=pd.date_range(f"{year}-01-01",periods=HOURS,freq="h",tz="UTC")
        sun={r["id"]:np.asarray(solar_elevation(t,r["LON"],r["LAT"]),float) for r in s.to_dict("records")}
        z=[]
        for sa,sb in q[["station_a","station_b"]].drop_duplicates().itertuples(index=False,name=None):
            z.extend(dict(station_a=sa,station_b=sb,**r) for r in evaluate(a[sa],a[sb],sun[sa],sun[sb]))
        x=q.merge(pd.DataFrame(z),on=["station_a","station_b"],validate="many_to_many").assign(year=year)
        if len(x)!=70*2*20 or x.duplicated(KEYS+["basis","partition","category"]).any():raise ValueError("partition rows")
        rows.append(x)
    d=pd.concat(rows,ignore_index=True)
    for k in ("fog","confirmed","low_visibility","lower","upper"):
        for typ in ("contribution","conditional"):
            f=k+"_"+typ;d[f]=pd.to_numeric(d[f],errors="raise").astype(float)
    for typ in ("contribution","conditional"):
        for k in ("fog","confirmed","low_visibility"):
            d["aligned_"+k+"_"+typ]=d.direction*d[k+"_"+typ]
        d["aligned_lower_"+typ]=np.where(d.direction.eq(1),d["lower_"+typ],-d["upper_"+typ])
        d["aligned_upper_"+typ]=np.where(d.direction.eq(1),d["upper_"+typ],-d["lower_"+typ])
    # Replay full-year original contrast and conditional classification bounds.
    z=d[d.partition.eq("annual")&d.basis.eq("known_fog")].merge(old[KEYS+["full_gate","full_delta"]],on=KEYS,validate="one_to_one")
    if len(z)!=140 or not z.annual_gate.eq(z.full_gate).all() or not np.allclose(z.fog_contribution,z.full_delta,rtol=0,atol=1e-12,equal_nan=True):
        raise ValueError("V0.71 annual replay")
    z=d[d.partition.eq("annual")&d.basis.eq("valid_visibility")].merge(b[KEYS+["evaluable","aligned_lower","aligned_upper"]],on=KEYS,validate="one_to_one")
    if len(z)!=140 or not z.annual_gate.eq(z.evaluable).all() or not np.allclose(z.aligned_lower_contribution,z.aligned_lower,rtol=0,atol=1e-12,equal_nan=True) or not np.allclose(z.aligned_upper_contribution,z.aligned_upper,rtol=0,atol=1e-12,equal_nan=True):
        raise ValueError("V0.73 bound replay")
    d=d.merge(c[KEYS+["climate_caliper_ok","climate_both_years"]],on=KEYS,validate="many_to_one")
    if d.climate_both_years.isna().any():raise ValueError("climate key coverage")
    d.to_csv(out/"pair_calendar_partition.csv.gz",index=False)
    report=dict(status="recurrent_fog_solar_and_season_partition",source_runs=[49069648423,49069984825,49070734753],
        conditional_support=dict(hours=MIN_HOURS,days=MIN_DAYS,blocks=MIN_BLOCKS),groups={})
    for (cal,method),g in d.groupby(["caliper","method"]):
        r={}
        for selection,v in [("all_frozen",g),("climate_both_years",g[g.climate_both_years])]:
            rr={}
            for (basis,part,cat),x in v.groupby(["basis","partition","category"]):
                fields=["fog"] if basis=="known_fog" else ["confirmed","low_visibility","lower","upper"]
                z={}
                for f in fields:
                    for typ,gate in [("contribution","annual_gate"),("conditional","conditional_gate")]:
                        col="aligned_"+f+"_"+typ
                        z[f+"_"+typ]=dict(years={str(y):summary(a,col,gate) for y,a in x.groupby("year")},recurrence=recur(x,col,gate))
                rr[f"{basis}__{part}__{cat}"]=z
            r[selection]=rr
        report["groups"][cal+"__"+method]=r
    report["warning"]="Frozen 2017 discovery directions, reused 2018/19 report outcomes. Same V0.71 simultaneous known-hour support, actual pair time <=20min, 48 month-UTC6h strata min10 days, exact positive calendar weights; valid-visibility support separately replays V0.73 classification bounds. Nominal-slot astronomical solar elevation at fixed metadata: both >=10deg day, both <=-5deg night, other includes twilight/mixed; not measured irradiance. DJF/MAM/JJA/SON UTC quarters, not hemisphere-specific biological seasons. Contributions use total annual conditional support and sum exactly across categories; conditional differences divide by category mass and require >=100 hours/30 days/10 blocks, not annual exposure, and may vary in calendar support. Zero category contribution indicates no matched support there or zero contrast, not absence of fog in nature; mass and conditional gate reported. Classification bounds orient worst case on observed valid visibility only, assume correct known positives, not sensor bias or missing visibility. Climate-both-years subset from V0.72 is descriptive, not newly independent selection or causal controls. No biological data, no annual physical fog hours, no independent validation. No tuning or rematching."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for g,v in report["groups"].items():
        compact[g]={sel:{k:{f:z for f,z in x.items() if f in ("fog_contribution","fog_conditional","lower_contribution","lower_conditional")} for k,x in rr.items() if "__solar__" in k or "__season__" in k or "__annual__" in k} for sel,rr in v.items()}
    print(json.dumps(dict(status=report["status"],groups=compact),allow_nan=False))
if __name__=="__main__":
    a=argparse.ArgumentParser()
    for k in ("root","reports","recurrence","climate","bounds","out"):a.add_argument("--"+k,required=True)
    q=a.parse_args();run(q.root,q.reports,q.recurrence,q.climate,q.bounds,q.out)
