"""V0.78 spatial transfer of diel contrast beyond pooled frequency."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from kiri.fog_diel_profile import evaluate,HOURS
from kiri.satellite_metrics import solar_elevation
from kiri.temporal_exposure import rho,rate_metrics
from kiri.exposure_climate_cv import zone_gain
from scripts.synchronous_fog_contrast_audit import lattice
from scripts.fresh_onset_transfer import read_plan
from scripts.fresh_global_calendar import blocks,zones

FEATURES={"pooled":["log_mean"],"pooled_geo":["log_mean","abs_lat","log_elev"],
          "diel":["log_mean","asinh_contrast"],"diel_geo":["log_mean","abs_lat","log_elev","asinh_contrast"]}

def frame(s,y,year,phase,coverage):
    t=pd.date_range(f"{year}-01-01",periods=HOURS,freq="h",tz="UTC")
    rows=[]
    for i,r in enumerate(s.to_dict("records")):
        sun=solar_elevation(t,r["LONGITUDE"],r["LATITUDE"])
        a,b=evaluate(y[i],sun,phase,coverage)
        rows.append(dict(STATION=r["STATION"],block=r["global_block"],zone=r["zone"],LATITUDE=r["LATITUDE"],ELEVATION=r["ELEVATION"],
            **{"a_"+k:v for k,v in a.items()},**{"b_"+k:v for k,v in b.items()}))
    return pd.DataFrame(rows)
def support(q):
    z=q[q.a_gate&q.b_gate]
    return dict(planned=len(q),a_eligible=int(q.a_gate.sum()),b_eligible=int(q.b_gate.sum()),both=len(z),
      blocks=int(z.block.nunique()),zones=int(z.zone.nunique()),
      positive_both=int(((z.a_mean_rate>0)&(z.b_mean_rate>0)).sum()) if len(z) else 0)
def features(q,split):
    q=q.copy()
    q["log_mean"]=np.log1p(q[split+"_mean_rate"].to_numpy(float)/.01)
    q["asinh_contrast"]=np.arcsinh(q[split+"_contrast"].to_numpy(float)/.01)
    q["abs_lat"]=q.LATITUDE.abs()/90
    q["log_elev"]=np.log1p(q.ELEVATION.clip(lower=0))
    return q
def compare(source,target,first,second):
    a=source[source.a_gate&source.b_gate].copy()
    b=target[target.a_gate&target.b_gate].copy()
    r=dict(source=support(source),target=support(target),gate=False)
    if len(a)<30 or a.block.nunique()<15 or len(b)<30 or b.zone.nunique()<5 or (a[second+"_mean_rate"]>0).sum()<5 or (b[second+"_mean_rate"]>0).sum()<5:
        return r,b.iloc[0:0]
    for q in (a,b):
        for k in ("a_contrast","b_contrast","a_mean_rate","b_mean_rate","a_contrast_lower","a_contrast_upper","b_contrast_lower","b_contrast_upper"):
            if not np.isfinite(q[k].to_numpy(float)).all():raise ValueError("eligible values")
    a=features(a,first);b=features(b,first)
    y=a[second+"_contrast"].to_numpy(float);ref=b[second+"_contrast"].to_numpy(float)
    b["pred_constant"]=float(np.mean(y))
    b["pred_raw_profile"]=b[first+"_contrast"]
    for name,fs in FEATURES.items():
        model=make_pipeline(StandardScaler(),Ridge(alpha=10.))
        model.fit(a[fs],y)
        b["pred_"+name]=np.clip(model.predict(b[fs]),-1,1)
    r.update(gate=True,models={k[5:]:rate_metrics(ref,b[k]) for k in b if k.startswith("pred_")},contrasts={},
      repeatability={k:rho(b[first+"_"+k],b[second+"_"+k]) for k in ("mean_rate","contrast","day_rate","night_rate")})
    for x,z in [("pooled","diel"),("pooled_geo","diel_geo")]:
        r["contrasts"][x+"__"+z]=zone_gain(ref,b["pred_"+x],b["pred_"+z],b.zone)
    # Worst-case missing-label bounds for each *planned split*; no assumptions
    # on unobserved binary labels. Report separately from conditional rates.
    d1=b[first+"_contrast"].to_numpy(float);d2=ref
    sign1=np.sign(d1);sign2=np.sign(d2)
    robust1=np.where(b[first+"_contrast_lower"]>0,1,np.where(b[first+"_contrast_upper"]<0,-1,0))
    robust2=np.where(b[second+"_contrast_lower"]>0,1,np.where(b[second+"_contrast_upper"]<0,-1,0))
    r["signs"]=dict(nonzero_both=int(((sign1!=0)&(sign2!=0)).sum()),same_nonzero=int(((sign1==sign2)&(sign1!=0)).sum()),
        bounds_both_identified=int(((robust1!=0)&(robust2!=0)).sum()),bounds_same_nonzero=int(((robust1==robust2)&(robust1!=0)).sum()))
    return r,b[["STATION","block","zone",first+"_mean_rate",first+"_contrast",second+"_contrast",*[k for k in b if k.startswith("pred_")]]]

def run(source_plan,source,plan,annual,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a=pd.read_csv(pathlib.Path(source_plan)/"station_plan.csv",dtype={"id":str,"block":str}).rename(columns={"id":"STATION","LAT":"LATITUDE","LON":"LONGITUDE","elevation_m":"ELEVATION"})
    b,_,_=read_plan(plan);b=b.rename(columns={"id":"STATION","LAT":"LATITUDE","LON":"LONGITUDE","ELEV(M)":"ELEVATION"})
    for q in (a,b):
        q["global_block"]=blocks(q.LONGITUDE,q.LATITUDE)
        q["zone"]=zones(q.LONGITUDE,q.LATITUDE)
    if len(a)!=240 or len(b)!=412 or a.STATION.duplicated().any() or b.STATION.duplicated().any() or set(a.STATION)&set(b.STATION):
        raise ValueError("source target identity")
    # Recompute both block definitions on one common geographic grid;
    # explicitly remove source blocks overlapping target (if any).
    overlap=set(a.global_block)&set(b.global_block)
    y,_=lattice(source,"hourly.csv.gz",2021,a,(1152639,9018))
    u,_=lattice(annual,"annual_reports.csv.gz",2017,b,(1184365,11085))
    report=dict(status="diel_profile_information_beyond_pooled_rate",source_runs=[48977944829,49066003702],
        source_sites=len(a),target_sites=len(b),overlapping_blocks=len(overlap),excluded_source_sites=int(a.global_block.isin(overlap).sum()),groups={})
    profiles=[];pred=[]
    for coverage in (.5,.3):
        for phase in (0,2):
            s=frame(a,y,2021,phase,coverage);t=frame(b,u,2017,phase,coverage)
            s=s[~s.block.isin(overlap)].copy()
            for z,yr in ((s,2021),(t,2017)):
                profiles.append(z.assign(year=yr,coverage=coverage,phase=phase))
            for first,second in (("a","b"),("b","a")):
                k=f"coverage{coverage}_phase{phase}_{first}_to_{second}"
                r,z=compare(s,t,first,second)
                report["groups"][k]=r
                if len(z):pred.append(z.assign(scenario=k))
    pd.concat(profiles,ignore_index=True).to_csv(out/"station_diel_profiles.csv.gz",index=False)
    if pred:pd.concat(pred,ignore_index=True).to_csv(out/"diel_profile_predictions_2017.csv.gz",index=False)
    report["warning"]="2021 regional source-only fit, 2017 global previously inspected target; source and target IDs disjoint, remove overlapping 2deg blocks before fit. All original stations, no contrast-selected pairs. Fixed guard-separated 4-day split calendars phase0 primary, phase2 sensitivity. Each month separately requires >=5 observed days and >=50% nominal day/night hours known (30% sensitivity), solar >=10deg or <=-5deg at nominal station metadata. Month-length weighting within each regime, equal day/night average M=(D+N)/2 is deliberately not actual all-hour annual fog frequency; twilight omitted. Target contrast C=N-D conditional on valid reports. Ridge alpha10 fit only source B from A with log1p(M/.01) vs adding asinh(C/.01), and fixed latitude/elevation sensitivity; raw contrast and source mean comparators. Reverse splits separate sensitivity, never choose on target. Compare paired target MSE and geographic zone resampling; not independent replications or global climate adjustment. Missing-label bounds on planned split hours, not all physical fog. Source-to-target geographic/year transfer, reused labels, no new independent year or biological effect, no inference of actual fog water/deposition."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source-plan","source","plan","annual","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.source_plan,a.source,a.plan,a.annual,a.out)
