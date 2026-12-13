"""Observed fog rate sensitivity to missing labels and common calendar support.

All rates refer to the four scheduled UTC reports per day. Bounds concern
unknown binary labels conditional on the existing decoder, not true physical fog.
"""
import calendar,itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DELTAS=(0.,.001,.005,.01,.02,.05,1.)
TRANSITIONS=(2016,2017,2018,2019,2020,2022,2023,2024)
COMMON=pd.date_range("2021-01-01","2022-01-01",freq="6h",inclusive="left",tz="UTC")

def nslots(y):
    return 1464 if calendar.isleap(int(y)) else 1460

def validate_ledger(f):
    if f.duplicated(["station","year"]).any():raise ValueError("duplicate station-year")
    d=f[f.status.eq("supported")].copy()
    d["n"]=d.year.map(nslots)
    if not (d.positive.between(0,d.labelled)&d.labelled.between(1,d.n)&d.rate.between(0,1)).all():
        raise ValueError("invalid label counts")
    checks=[(d.labelled/d.n,d.coverage),(d.positive/d.labelled,d.rate),
        (d.positive/d.n,d.lower),((d.positive+d.n-d.labelled)/d.n,d.upper)]
    if not all(np.allclose(a,b,atol=1e-12,rtol=1e-10) for a,b in checks):
        raise ValueError("ledger bounds replay")
    if not (d.coverage.ge(.8)&d.min_stratum_coverage.ge(.75)).all():
        raise ValueError("supported label coverage")
    return d

def bands(d,delta):
    if not 0<=delta<=1:raise ValueError("invalid missing-rate tolerance")
    p=d.rate;c=d.coverage
    return c*p+(1-c)*np.maximum(0,p-delta),c*p+(1-c)*np.minimum(1,p+delta)

def ordering(alo,ahi,blo,bhi):
    return np.where(np.asarray(blo)>np.asarray(ahi)+1e-12,1,
        np.where(np.asarray(alo)>np.asarray(bhi)+1e-12,-1,0))

def changes(f,historical_ids):
    q=f[f.station.isin(historical_ids)].copy()
    prev=q.copy();prev["year"]+=1
    z=q.merge(prev,on=["station","year"],suffixes=("","_prior"),validate="one_to_one")
    return z[z.year.isin(TRANSITIONS)].copy()

def change_bounds(z):
    before=z[["rate_prior","coverage_prior"]].rename(columns={"rate_prior":"rate","coverage_prior":"coverage"})
    after=z[["rate","coverage"]]
    s=np.sign(after.rate.to_numpy()-before.rate.to_numpy())
    rows=[]
    for delta in DELTAS:
        x=ordering(*bands(before,delta),*bands(after,delta))
        if ((x!=0)&(x!=s)).any():raise ValueError("bounds exclude known rate")
        rows.append(dict(delta=delta,identified=int((x!=0).sum())))
    return dict(changes=len(z),nonzero=int((s!=0).sum()),
        median_abs_change=float(np.median(np.abs(after.rate.to_numpy()-before.rate.to_numpy()))),bounds=rows)

def with_bands(d):
    d=d.copy()
    for i,k in enumerate(DELTAS):
        d["l"+str(i)],d["u"+str(i)]=bands(d,k)
    return d

def phase_means(d,lo,hi):
    return d[d.year.between(lo,hi)].groupby("station")[["rate"]+
        [p+str(i) for i in range(len(DELTAS)) for p in ("l","u")]].mean()

def joint_order(early,late,a,b):
    rows=[]
    for i,delta in enumerate(DELTAS):
        results=[]
        for d in (early,late):
            x,y=d.loc[a],d.loc[b]
            results.append(ordering(x["l"+str(i)],x["u"+str(i)],y["l"+str(i)],y["u"+str(i)]))
        s,t=results;j=(s!=0)&(t!=0)
        rows.append(dict(delta=delta,early_identified=int((s!=0).sum()),
            late_identified=int((t!=0).sum()),joint_identified=int(j.sum()),
            concordant=int((j&(s==t)).sum())))
    return rows

def decade(d,historical_ids):
    q=d[d.station.isin(historical_ids)].copy()
    ids=q.groupby("station").year.nunique().loc[lambda x:x.eq(10)].index
    q=with_bands(q[q.station.isin(ids)])
    e=phase_means(q,2015,2020);l=phase_means(q,2021,2024)
    if not e.index.equals(l.index) or len(e)!=len(ids):raise ValueError("decade cohort")
    pairs=list(itertools.combinations(e.index,2))
    a,b=zip(*pairs)
    return dict(stations=len(ids),pairs=len(pairs),spearman=float(spearmanr(e.rate,l.rate).statistic),
        bounds=joint_order(e,l,list(a),list(b)))

def climate_pair_bounds(d,p):
    q=with_bands(d[d.year.between(2021,2024)])
    e=phase_means(q,2021,2022);l=phase_means(q,2023,2024)
    for x,name in [(e,"early_difference"),(l,"late_difference")]:
        if not np.allclose(x.loc[p.a].rate.to_numpy()-x.loc[p.b].rate.to_numpy(),p[name],atol=1e-12,rtol=1e-9):
            raise ValueError("archived weather-pair contrast replay")
    return dict(pairs=len(p),bounds=joint_order(e,l,p.a.tolist(),p.b.tolist()))

def align_calendar(d,year):
    """Remove leap day; retain all unknowns on a fixed 365-day UTC calendar."""
    cal=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="6h",inclusive="left",tz="UTC")
    a=d.reindex(cal)
    a=a[~((a.index.month==2)&(a.index.day==29))]
    if len(a)!=len(COMMON):raise ValueError("common calendar")
    return a.to_numpy(float)

def common_contrast(arrays,coefficients):
    """Only compare identical month/day/hour slots known in all arrays."""
    z=np.asarray(arrays,float);k=np.asarray(coefficients,float)
    if z.shape!=(len(k),len(COMMON)):raise ValueError("calendar shape")
    if not np.isfinite(z[~np.isnan(z)]).all() or not np.isin(z[~np.isnan(z)],[0.,1.]).all():
        raise ValueError("binary labels")
    ok=np.isfinite(z).all(axis=0)
    strata=[ok[COMMON.hour==h].mean() for h in (0,6,12,18)]
    strata += [ok[COMMON.month.isin(m)].mean() for m in ((12,1,2),(3,4,5),(6,7,8),(9,10,11))]
    r=dict(common_slots=int(ok.sum()),coverage=float(ok.mean()),min_stratum=float(min(strata)),
        supported=bool(ok.mean()>=.8 and min(strata)>=.75),contrast=None)
    if r["supported"]:r["contrast"]=float(k@z[:,ok].mean(axis=1))
    return r
