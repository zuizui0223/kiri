"""Audit target sensitivity on pinned historical station panels; no refit."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.visibility_label_audit import labels,codes,HIST_MW,HIST_AW,PATCH_MW,PATCH_AW,RECENT_MW,RECENT_AW,DISTANT_MW

def summary(d,k):
    a=d[k];known=a.isin([0,1]);p=a.eq(1)
    return dict(records=len(d),known=int(known.sum()),positive=int(p.sum()),negative=int(a.eq(0).sum()),
        unknown=int((~known).sum()),positive_sites=int(d.loc[p,"STATION"].nunique()),
        conditional_fraction=float(p.sum()/known.sum()) if known.any() else None,
        missing_weather_code_negative=int((a.eq(0)&~d.explicit_code).sum()),
        all_observed_record_bounds=[float(p.mean()),float((p|~known).mean())] if len(d) else None)
def audit(path,year,role,out):
    d=pd.read_csv(path,dtype={"STATION":str,"manual_weather_codes":str,"automated_weather_codes":str})
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or not d.slot.dt.year.eq(year).all():raise ValueError("pinned panel identity")
    d["explicit_code"]=[bool(codes(m) or codes(a)) for m,a in zip(d.manual_weather_codes,d.automated_weather_codes)]
    if not d.explicit_code.eq(d.weather_code_available).all():raise ValueError("retained code flag mismatch")
    q=pd.DataFrame([labels(v,m,a) for v,m,a in zip(d.visibility_m,d.manual_weather_codes,d.automated_weather_codes)],index=d.index)
    same=(q.historical.eq(d.fog)|(q.historical.isna()&d.fog.isna()))
    if not same.all():raise ValueError("historical label replay mismatch "+str((~same).sum()))
    d=pd.concat([d,q],axis=1)
    d["patch_code"]=[bool(codes(m)&PATCH_MW or codes(a)&PATCH_AW) for m,a in zip(d.manual_weather_codes,d.automated_weather_codes)]
    d["recent_or_distant_code"]=[bool(codes(m)&(RECENT_MW|DISTANT_MW) or codes(a)&RECENT_AW) for m,a in zip(d.manual_weather_codes,d.automated_weather_codes)]
    d["current_standard_code"]=[bool(codes(m)&HIST_MW or codes(a)&HIST_AW) for m,a in zip(d.manual_weather_codes,d.automated_weather_codes)]
    groups={"all":d}
    if "split" in d:groups.update({"split_"+str(k):g for k,g in d.groupby("split")})
    if "illumination" in d:groups.update({"illum_"+str(k):g for k,g in d.groupby("illumination")})
    groups.update({"report_"+str(k):g for k,g in d.groupby("REPORT_TYPE")})
    result=dict(role=role,year=year,replayed=len(d),groups={})
    for name,g in groups.items():
        result["groups"][name]=dict(targets={k:summary(g,k) for k in q.columns},
            patch_code=int(g.patch_code.sum()),recent_or_distant=int(g.recent_or_distant_code.sum()),
            current_standard_code=int(g.current_standard_code.sum()),
            patch_added_positive=int((g.patch_inclusive.eq(1)&~g.historical.eq(1)).sum()),
            current_code_positive_vis_ge1000=int((g.current_code_only.eq(1)&g.visibility_m.ge(1000)).sum()))
    keep=["STATION","slot","visibility_m","explicit_code","patch_code","recent_or_distant_code","current_standard_code"]+list(q.columns)
    d[keep].to_csv(out/(role+"_label_sensitivity.csv.gz"),index=False)
    return result

def run(train,test,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    r=dict(status="actual_pinned_label_definition_sensitivity_not_new_skill",
       train=audit(train,2024,"train_cal",out),test=audit(test,2020,"calendar_test",out),
       warning="Historical MW/AW codes were already QC-filtered; other ISD fields (AU etc.) and discarded QC codes not audited. Explicit-code negatives are a selection-sensitive alternative, not necessarily a representative clear-weather population. Record-level bounds do not cover unsampled times or unobserved sites. No model refitting, calibration, liquid phase or annual frequency claim.")
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False));print(json.dumps(r,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("train","test","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.train,a.test,a.out)
