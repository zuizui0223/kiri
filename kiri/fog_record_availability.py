"""Weather-first recording availability audit; never an ecological absence test.

Zeros are no qualifying records in the fixed GBIF snapshot/catchment, not
absence of a species, a survey, or an observer. Reference nulls are descriptive
conditional randomization calculations, not causal or independent trial tests.
"""
import numpy as np
import pandas as pd
from scipy.special import gammaln
from kiri.fog_daily import match_days

def logchoose(n,k):
    if k<0 or k>n:return -np.inf
    return float(gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1))

def conditional_reference(days):
    """Fog counts and recording-date counts fixed within station x calendar
    month-year x weekday/weekend. Uniform date exchange is a reference only."""
    q=days.copy()
    t=pd.to_datetime(q.day,errors="raise")
    q["month"]=t.dt.strftime("%Y-%m")
    q["weekend"]=t.dt.dayofweek.ge(5)
    expected=0.;logp=0.;obs=0;strata=0;informative=0
    ninfo=finfo=rinfo=0
    for _,g in q.groupby(["station","month","weekend"],sort=True):
        n=len(g);f=int(g.fog.sum());a=int(g.recorded.sum())
        k=int((g.fog.eq(1)&g.recorded).sum())
        obs+=k;expected+=f*a/n;strata+=1
        logp+=logchoose(n-f,a)-logchoose(n,a)
        if f and f<n and a and a<n:
            informative+=1;ninfo+=n;finfo+=f;rinfo+=a
    return dict(observed_fog_recorded_days=obs,expected_fog_recorded_days=float(expected),
        observed_to_expected=float(obs/expected) if expected>0 else None,
        reference_probability_zero=float(np.exp(logp)),
        calendar_strata=strata,informative_calendar_strata=informative,
        informative_days=ninfo,informative_fog_days=finfo,informative_recorded_days=rinfo,
        reference_assumption="Uniform dates conditional on station/month-year/weekend margins; serial dependence, weather/effort confounding remain; not a calibrated p-value.")

def make_days(weather,counts):
    if weather.duplicated(["station","day"]).any():raise ValueError("duplicate weather day")
    if not weather.fog.isin([0,1]).all():raise ValueError("invalid weather label")
    if counts.duplicated(["station","day","sp"]).any():raise ValueError("duplicate species-day")
    n=counts.n.to_numpy(float)
    if not np.isfinite(n).all() or (n<=0).any() or (n!=np.floor(n)).any():raise ValueError("invalid counts")
    a=counts.groupby(["station","day"]).n.sum().rename("n").reset_index()
    q=weather.merge(a,on=["station","day"],how="left",validate="one_to_one")
    q["n"]=q.n.fillna(0).astype(int);q["recorded"]=q.n.gt(0)
    return q

def match_summary(days,pairs,sites):
    """Compare weather-selected pairs including zero-record outcomes."""
    if pairs.empty:
        return dict(status="blocked",reason="no_weather_pairs",pairs=0),pd.DataFrame()
    lut=days.set_index(["station","day"]).n
    x=pd.MultiIndex.from_frame(pairs[["station","fog_day"]].rename(columns={"fog_day":"day"}))
    y=pd.MultiIndex.from_frame(pairs[["station","clear_day"]].rename(columns={"clear_day":"day"}))
    a,b=lut.reindex(x).to_numpy(float),lut.reindex(y).to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("unmatched pair")
    q=pairs.merge(sites[["station","region","split"]],on="station",validate="many_to_one")
    q["fog_n"]=a;q["clear_n"]=b
    q["fog_recorded"]=a>0;q["clear_recorded"]=b>0
    q["difference"]=q.fog_recorded.astype(float)-q.clear_recorded.astype(float)
    q["count_difference"]=a-b
    def summary(p):
        n=len(p)
        if not n:return dict(pairs=0,stations=0,regions=0)
        sa=p.groupby(["region","station"]).difference.mean().groupby("region").mean()
        sc=p.groupby(["region","station"]).count_difference.mean().groupby("region").mean()
        return dict(pairs=n,stations=int(p.station.nunique()),regions=int(p.region.nunique()),
            fog_recorded=int(p.fog_recorded.sum()),clear_recorded=int(p.clear_recorded.sum()),
            both_recorded=int((p.fog_recorded&p.clear_recorded).sum()),
            fog_only=int((p.fog_recorded&~p.clear_recorded).sum()),
            clear_only=int((~p.fog_recorded&p.clear_recorded).sum()),
            neither=int((~p.fog_recorded&~p.clear_recorded).sum()),
            risk_fog=float(p.fog_recorded.mean()),risk_clear=float(p.clear_recorded.mean()),
            pair_weighted_difference=float(p.difference.mean()),
            region_balanced_difference=float(sa.mean()),
            region_balanced_count_difference=float(sc.mean()),
            informative_stations=int(p.loc[p.difference.ne(0),"station"].nunique()),
            informative_regions=int(p.loc[p.difference.ne(0),"region"].nunique()),
            negative_regions=int((sa<0).sum()),positive_regions=int((sa>0).sum()))
    a=summary(q);by={k:summary(q[q.split.eq(k)]) for k in ("discovery","validation")}
    # Separate audit gate, not species SDM eligibility. No inferential p-values:
    # few discordant pairs and correlated sites cannot support them.
    ok=all(v["pairs"]>=30 and v["stations"]>=8 and v["regions"]>=4 and
           v.get("fog_only",0)+v.get("clear_only",0)>=10 and
           v.get("informative_stations",0)>=5 and v.get("informative_regions",0)>=3
           for v in by.values())
    a.update(status="tested" if ok else "descriptive_only",
        reason="" if ok else "insufficient_discordant_recording_support",
        by_split=by,negative_both_splits=bool(ok and all(v["region_balanced_difference"]<0 and
         v["negative_regions"]>v["positive_regions"] for v in by.values())))
    return a,q

def evaluate(weather,counts,sites,pairs_by_scheme=None):
    days=make_days(weather,counts)
    a=days[days.fog.eq(1)];b=days[days.fog.eq(0)]
    r=dict(weather_days=len(days),fog_days=len(a),clear_days=len(b),
        fog_recorded_days=int(a.recorded.sum()),clear_recorded_days=int(b.recorded.sum()),
        unconditional_risk_fog=float(a.recorded.mean()) if len(a) else None,
        unconditional_risk_clear=float(b.recorded.mean()) if len(b) else None,
        calendar_reference=conditional_reference(days),
        weather_only_matches={})
    if pairs_by_scheme is None:
        pairs_by_scheme={"temperature_wind":match_days(weather,False),
            "temperature_wind_moisture":match_days(weather,True)}
    for scheme,pairs in pairs_by_scheme.items():
        out,q=match_summary(days,pairs,sites)
        r["weather_only_matches"][scheme]=out
    return r
