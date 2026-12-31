"""Prespecified quarter x hour comparison: 2019 external Oyama plot.
No recalibration, use RF32's fixed season-hour gate and the same sampled ERA5.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
import rf28_physical_transfer as r
import rf32_observed_period as b
from rf32c_oyama_digitize import digitize
OUT=Path("rf32c");OUT.mkdir(exist_ok=True)
def main():
    measured=digitize("fig/page-53.png");frozen=pd.read_csv("data/realfog32_oyama_2019_digitized.csv")
    assert np.allclose(measured.select_dtypes("number"),frozen.select_dtypes("number"),atol=5e-8)
    labels=frozen[frozen.hour.isin(b.HOURS)].copy()
    assert len(labels)==32 and labels.groupby("quarter").size().eq(8).all()
    W=pd.read_csv("rf32input/sampled_period_predictions.csv.gz")
    C=pd.read_csv("rf32input/site_season_hour_features_and_gate.csv")
    W=W[(W.site=="Tanzawa_Oyama")&(W.year==2019)].copy()
    W["quarter"]=(W.month-1)//3+1
    C=C[C.site=="Tanzawa_Oyama"].copy()
    P=[]
    for (q,s,h),x in W.groupby(["quarter","season","hour"]):
        p=b.weighted(x,["period_coarse","native_direct"])
        c=C[(C.season==s)&(C.hour==h)].iloc[0]
        for name in b.EXPERTS:p[name]=float(expit(r.log(p["period_coarse"])+c["shift_"+name]))
        p["switch_contact"]=(1-c.gate)*p["subgrid_elevation"]+c.gate*p["cloud_only"]
        p["warm_day_only"]=p["switch_contact"] if s=="warm" and h in [9,12,15] else p["period_coarse"]
        P.append(dict(quarter=q,hour=h,season=s,weight=x.weight.sum(),n=len(x),**p))
    D=pd.DataFrame(P)
    A=pd.DataFrame([dict(quarter=q,hour=h,n=x.n.sum(),**b.weighted(x,b.ARMS)) for (q,h),x in D.groupby(["quarter","hour"])])
    A=A.merge(labels,on=["quarter","hour"],validate="1:1")
    assert len(A)==32 and A.n.eq(6).all()
    A["daypart"]=np.select([A.hour.isin([9,12,15]),A.hour.isin([0,3,21])],["day","night"],default="twilight bins")
    A.to_csv(OUT/"quarter_hour_predictions.csv",index=False)
    rows=[]
    for label,sub in [("all",A),*list(A.groupby("daypart")), *((f"Q{q}",x) for q,x in A.groupby("quarter"))]:
        for arm in b.ARMS:
            err=100*(sub[arm]-sub.observed)
            rows.append(dict(panel=label,arm=arm,n=len(sub),mae_pp=abs(err).mean(),rmse_pp=np.sqrt(np.mean(err**2)),bias_pp=err.mean()))
    E=pd.DataFrame(rows);E.to_csv(OUT/"quarter_hour_scores.csv",index=False)
    print(E.pivot(index="panel",columns="arm",values="mae_pp").round(2).to_string())
    # Direct diurnal contrast by quarter, matched across three daylight/night bins.
    Q=A[A.daypart.isin(["day","night"])].groupby(["quarter","daypart"])[["observed",*b.ARMS]].mean().unstack()
    contrasts=Q.xs("night",axis=1,level=1)-Q.xs("day",axis=1,level=1)
    (100*contrasts).to_csv(OUT/"night_minus_day_pp.csv")
    print("night minus day (pp)");print((100*contrasts).round(2).to_string())
    frozen.to_csv(OUT/"independent_digitized_observations.csv",index=False)
if __name__=="__main__":main()
