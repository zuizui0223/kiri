"""Retrospective pre-2021 check of the frozen British climate-pair orientation.

Weather only. Do not reselect a pair using the historical direction.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from kiri.fog_observation_support import validate_ledger,DELTAS

PERIODS=(tuple(range(2015,2021)),(2021,2022),(2023,2024))

def period_contrast(p,rate,coverage,years,delta):
    a=rate.reindex(p.a)[list(years)].to_numpy(float)
    b=rate.reindex(p.b)[list(years)].to_numpy(float)
    ca=coverage.reindex(p.a)[list(years)].to_numpy(float)
    cb=coverage.reindex(p.b)[list(years)].to_numpy(float)
    ok=np.isfinite(a)&np.isfinite(b)
    n=ok.sum(axis=1)
    if not np.isfinite(ca[ok]).all() or not np.isfinite(cb[ok]).all():
        raise ValueError("coverage missing on supported rates")
    def bounds(v,c):
        return c*v+(1-c)*np.maximum(0,v-delta),c*v+(1-c)*np.minimum(1,v+delta)
    al,au=bounds(a,ca);bl,bu=bounds(b,cb)
    def mean(x):
        return np.divide(np.where(ok,x,0.).sum(axis=1),n,out=np.full(len(n),np.nan),where=n>0)
    point=mean(a-b);lo=mean(al-bu);hi=mean(au-bl)
    direction=np.where(lo>1e-12,1,np.where(hi<-1e-12,-1,0))
    return n,point,direction

def audit(p,rate,coverage):
    if pd.concat([p.a,p.b]).duplicated().any():raise ValueError("station reused")
    n,hist,_=period_contrast(p,rate,coverage,PERIODS[0],0)
    for years,key in zip(PERIODS[1:],("early_difference","late_difference")):
        k,x,_=period_contrast(p,rate,coverage,years,0)
        if not (k==2).all() or not np.allclose(x,p[key],rtol=1e-9,atol=1e-12):
            raise ValueError("recent contrast replay")
    report=[]
    for label,mask in [("all",np.ones(len(p),bool)),("stable",p.same_direction.to_numpy(bool)),
            ("strong_stable",(p.same_direction&p.early_strong).to_numpy(bool))]:
        for minimum in (3,6):
            eligible=mask&(n>=minimum)
            s=np.sign(hist[eligible])
            e=np.sign(p.early_difference.to_numpy()[eligible])
            l=np.sign(p.late_difference.to_numpy()[eligible])
            r=dict(subset=label,minimum_common_historical_years=minimum,original_pairs=int(mask.sum()),
                historical_supported=int(eligible.sum()),early_direction_agreement=int(((s==e)&(s!=0)).sum()),
                late_direction_agreement=int(((s==l)&(s!=0)).sum()),
                median_oriented_past_pp=float(100*np.median(hist[eligible]*e)) if len(s) else None,
                sensitivities=[])
            x=hist[eligible];y=p.early_difference.to_numpy()[eligible]
            r["past_early_spearman"]=float(spearmanr(x,y).statistic) if len(x)>=3 and np.std(x)>0 and np.std(y)>0 else None
            for delta in DELTAS:
                signs=[period_contrast(p,rate,coverage,period,delta)[2] for period in PERIODS]
                a,b,c=signs;j=eligible&(a!=0)&(b!=0)&(c!=0)
                r["sensitivities"].append(dict(delta=delta,jointly_identified=int(j.sum()),
                    all_three_same_direction=int((j&(a==b)&(b==c)).sum())))
            report.append(r)
    return report

def run(a):
    out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    read=lambda p:pd.read_csv(p,dtype={"station":str,"a":str,"b":str})
    h=read(pathlib.Path(a.historical)/"historical_station_year_ledger.csv")
    o=read(pathlib.Path(a.original)/"station_year_ledger.csv")
    x=read(pathlib.Path(a.weather)/"additional_station_years.csv")
    if (len(h),len(o),len(x))!=(456,512,276):raise ValueError("ledger sizes")
    f=validate_ledger(pd.concat([h,o,x],ignore_index=True))
    rate=f.pivot(index="station",columns="year",values="rate").reindex(columns=range(2015,2025))
    coverage=f.pivot(index="station",columns="year",values="coverage").reindex(columns=range(2015,2025))
    result={}
    for name,n,stable in [("annual_climate",30,24),("annual_plus_seasonality",32,26)]:
        p=read(pathlib.Path(a.pairs)/(name+"_pairs.csv"))
        p=p[p.study_region.eq("british_isles")].copy()
        if len(p)!=n or int(p.same_direction.sum())!=stable:raise ValueError("pair roster")
        result[name]=audit(p,rate,coverage)
    summary=dict(status="retrospective_weather_pair_recurrence",source_runs=[49015422983,49017050538,49048072597,49060310758],
        results=result,warning="Retrospective prior-period check, not independent selection of weather pairs. Original stable subset selected on 2021-24 recurrence. Earlier station availability was survey-geography targeted; no replacement. Same calendar years at both endpoints, not identical report slots. Assumed missing-rate bounds, not confidence intervals or true fog exposure. No biological inference.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("HISTORICAL_PAIR_SUMMARY "+json.dumps(summary,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("historical","original","weather","pairs","out"):p.add_argument("--"+k,required=True)
    run(p.parse_args())
