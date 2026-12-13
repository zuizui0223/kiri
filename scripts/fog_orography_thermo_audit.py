"""V0.85 fixed lapse/moisture corrections using actual native ERA5 ground.

Validate thermodynamics against the exact V0.74 station-report keys,
then replay the unchanged V0.55/V0.58 models on common supported sites.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score
from kiri.fog_orography_thermo import corrected_weather,common_complete,MODES,MAX_DZ
from kiri.fog_model_diel_validation import MODELS as POINT_MODELS,HOURS
from kiri.fog_calendar_partition import weights
from kiri.fog_pair_model_contrast import weighted_diff
from kiri.temporal_exposure import rate_metrics
from kiri.exposure_climate_cv import zone_gain
from kiri.transition_prior import offsets_from_summary
from scripts.fog_model_diel_recurrence import weather_frame,predict_calendar
from scripts.fog_pair_year_recurrence import frozen,YEARS
from scripts.fog_pair_local_weather_balance import metadata,lattice as weather_lattice
from scripts.fog_pair_report_ascertainment import lattice
from scripts.fresh_onset_transfer import PRIMARY_OFFSET
from scripts.fog_transition_benchmark import FS

KEYS=["STATION","slot"]
PAIR=["station_a","station_b","caliper","method"]
POINTS=tuple(m+"__"+p for m in MODES for p in ("baseline","onset_only"))
SCORES=("t_K","td_K","depression_K")
TOL=1e-12

def native(root,s):
    p=pathlib.Path(root)
    r=json.loads((p/"summary.json").read_text())
    q=pd.read_csv(p/"native.csv.gz",dtype={"STATION":str})
    if r["status"]!="actual_era5_surface_geopotential" or r["supported"]!=511 or len(q)!=511 or q.STATION.duplicated().any() or not q.native_gate.all():
        raise ValueError("V0.84 actual native height support")
    z=s.rename(columns={"id":"STATION","ELEV(M)":"ELEVATION"}).merge(q,on="STATION",validate="one_to_one")
    if len(z)!=71 or not np.allclose(z.ELEVATION-z.era5_ground_m,z.station_minus_era5_ground_m,atol=1e-9,rtol=0):
        raise ValueError("height identity")
    return z.set_index("STATION").station_minus_era5_ground_m

def prepare(w,dz):
    z=w.copy()
    z["dz"]=z.STATION.map(dz)
    if z.dz.isna().any():raise ValueError("height coverage")
    c=corrected_weather(z.t_K,z.td_K,z.dz)
    for name,v in c.items():
        for k,x in v.items():z[name+"_"+k]=x
    good=common_complete(z)
    return z,good

def score_weather(y,p):
    a,b=np.asarray(y,float),np.asarray(p,float)
    if a.shape!=b.shape or not np.isfinite(np.r_[a,b]).all():raise ValueError("weather support")
    if not len(a):return dict(n=0)
    e=b-a
    return dict(n=len(a),bias=float(e.mean()),rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.abs(e).mean()))

def weather_audit(s,arr,z,year,good,dz):
    t=pd.Timestamp(year=year,month=1,day=1,tz="UTC")
    rows=[]
    for sid,g in z[z.STATION.isin(good)].groupby("STATION",sort=True):
        a=arr[sid];h=((g.slot-t).dt.total_seconds()/3600).to_numpy()
        if not np.equal(h,h.astype(int)).all():raise ValueError("slot")
        h=h.astype(int)
        # Use exact selected routine report at nominal slot; geometry and
        # report-time keys have already been checked against V0.73/74.
        obs={"t_K":a["t_K"][h],"depression_K":a["depression_K"][h],
             "td_K":a["t_K"][h]-a["depression_K"][h]}
        actual=a["time"][h]
        common=np.isfinite(np.column_stack(list(obs.values()))).all(axis=1)&np.isfinite(actual)&(abs(actual-h*60)<=20)
        for k in SCORES:
            for mode in MODES:
                v=score_weather(obs[k][common],g[mode+"_"+k].to_numpy(float)[common])
                rows.append(dict(STATION=sid,year=year,metric=k,weather_mode=mode,dz=float(dz[sid]),**v))
    q=pd.DataFrame(rows)
    if not len(q):return q,{}
    report={}
    for label,m in (("le500",q.dz.abs().le(500)),("le250",q.dz.abs().le(250)),("abs_dz_ge100",q.dz.abs().ge(100))):
        r={}
        for (metric,mode),v in q[m&q.n.ge(30)].groupby(["metric","weather_mode"]):
            r[metric+"__"+mode]=dict(sites=len(v),hours=int(v.n.sum()),equal_site_rmse=float(np.sqrt(np.mean(v.rmse**2))),
                pooled_rmse=float(np.sqrt(np.average(v.rmse**2,weights=v.n))),
                median_site_mae=float(v.mae.median()),equal_site_bias=float(v.bias.mean()))
        report[label]=r
    return q,report

def point_score(g):
    if not len(g):return {"n":0,"positive":0}
    y=g.fog.to_numpy(float)
    r=dict(n=len(g),positive=int(y.sum()),stations=int(g.STATION.nunique()),models={})
    for k in POINTS:
        p=g[k].to_numpy(float)
        if not np.isfinite(p).all():raise ValueError("point support")
        e=(p-y)**2
        r["models"][k]=dict(brier=float(e.mean()),equal_site_brier=float(pd.Series(e,index=g.index).groupby(g.STATION).mean().mean()),
            auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,mean_predicted=float(p.mean()))
    return r

def pair_summaries(q):
    r={}
    for k in POINTS:
        v=q[q.reference_gate&q[k].notna()]
        y=v.reference.to_numpy(float);p=v[k].to_numpy(float)
        sign=np.where(abs(y)>TOL,np.sign(y),0);pred=np.where(abs(p)>TOL,np.sign(p),0)
        r[k]=dict(**rate_metrics(y,p),evaluable=len(v),correct=int(((sign==pred)&(sign!=0)).sum()),
            reversed=int((sign*pred<0).sum()),ties=int((pred==0).sum()))
    return r

def recurrence(q):
    y=q.pivot(index=["station_a","station_b"],columns="year",values="reference").reindex(columns=YEARS).to_numpy(float)
    r={}
    for k in POINTS:
        x=q.pivot(index=["station_a","station_b"],columns="year",values=k).reindex(columns=YEARS).to_numpy(float)
        ok=np.isfinite(x).all(axis=1)&np.isfinite(y).all(axis=1)
        d=ok&(abs(y)>TOL).all(axis=1)
        r[k]=dict(selected=len(y),both_evaluable=int(ok.sum()),both_distinct=int(d.sum()),
          both_correct=int((d&(x*y>TOL*abs(y)).all(axis=1)).sum()))
    return r

def run(root,plan,weather,climate,native_root,model,reports,local_weather,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    _,s,q=frozen(root);dz=native(native_root,s)
    if len(q)!=70 or len(s)!=71:raise ValueError("frozen denominator")
    ar=pd.read_csv(pathlib.Path(climate)/"site_year_climate.csv.gz",dtype={"STATION":str,"zone":str,"block":str})
    pp=pd.read_csv(pathlib.Path(prior)/"pair_model_common_calendar.csv.gz",dtype={"station_a":str,"station_b":str})
    if len(pp)!=140 or pp.duplicated(PAIR+["year"]).any():raise ValueError("V0.82 pairs")
    m=pathlib.Path(model);bundle=joblib.load(m/"transition_models.joblib")
    if bundle["features"]!=FS or bundle["status"]!="2021_replayed_era5_transition_models" or json.loads((m/"replay.json").read_text())["status"]!="verified_2021_frozen_replay":
        raise ValueError("fixed model")
    offsets=offsets_from_summary(json.loads((m/"summary.json").read_text()))
    if not np.isclose(offsets["q01"]["offset"],PRIMARY_OFFSET,atol=TOL,rtol=0):raise ValueError("offset")
    report=dict(status="native_orography_thermodynamic_sensitivity",source_runs=[49088121051,49069984825,49071012236,49086712636],
      height=dict(sites=len(dz),abs_le500=int(dz.abs().le(500).sum()),abs_le250=int(dz.abs().le(250).sum()),abs_ge100=int(dz.abs().ge(100).sum()),quantiles_m=dz.quantile([0,.25,.5,.75,1]).tolist()),support={},weather={},point={},sites={},pairs={})
    pairs=[];sites=[];ww=[];point=[]
    for year in YEARS:
        f,w,cl=weather_frame(s,plan,weather,year,ar)
        z,good=prepare(w,dz)
        report["support"][str(year)]=dict(sites=len(good),planned=71,excluded=sorted(set(s.id)-good))
        if not good:
            raise ValueError("no common terrain correction support")
        ff=f[f.STATION.isin(good)]
        pred=None
        for mode in MODES:
            a=z[z.STATION.isin(good)][KEYS+["wind_ms"]+[mode+"_"+k for k in SCORES]].rename(columns={mode+"_"+k:k for k in SCORES})
            v,info=predict_calendar(ff,a,bundle,offsets)
            if len(v)!=len(good)*1080 or info["complete_sites"]!=len(good):raise ValueError("corrected model support")
            v=v[KEYS+["baseline","onset_only"]].rename(columns={k:mode+"__"+k for k in ("baseline","onset_only")})
            pred=v if pred is None else pred.merge(v,on=KEYS,validate="one_to_one")
        if len(pred)!=len(good)*1080:raise ValueError("common model calendar")
        # Score predictions BEFORE opening any local thermodynamic or fog labels.
        obs=metadata(reports,year)
        local=pd.read_csv(pathlib.Path(local_weather)/f"frozen-pair-local-weather-v074-{year}"/"weather.csv.gz",dtype={"STATION":str})
        arrw=weather_lattice(obs,local,s,year)
        t,info=weather_audit(s,arrw,z,year,good,dz);ww.append(t);report["weather"][str(year)]=info
        arr=lattice(obs,s,year)
        frame=pred.merge(obs[KEYS+["fog"]],on=KEYS,how="left",validate="one_to_one")
        frame["dz"]=frame.STATION.map(dz)
        known=frame.fog.isin([0,1])
        report["point"][str(year)]={}
        for name,mask in (("le500",frame.dz.abs().le(500)),("le250",frame.dz.abs().le(250)),("abs_dz_ge100",frame.dz.abs().ge(100))):
            report["point"][str(year)][name]=point_score(frame[known&mask])
        point.append(frame.assign(year=year))
        t=pd.date_range(f"{year}-01-01",periods=HOURS,freq="h",tz="UTC")
        planned=t.isin(f.slot.unique());target=t.isin(f.loc[f.hour_in_window.ge(3),"slot"].unique())
        if (planned.sum(),target.sum())!=(1152,1080):raise ValueError("fixed calendar")
        pa={};site=[]
        for sid,g in pred.groupby("STATION"):
            h=((g.slot-t[0]).dt.total_seconds()/3600).to_numpy(int)
            if len(h)!=1080 or not target[h].all():raise ValueError("score hours")
            p={}
            for k in POINTS:
                x=np.full(HOURS,np.nan);x[h]=g[k].to_numpy(float);p[k]=x
            pa[sid]=p
            y=arr[sid]["fog"];known=np.isfinite(y)&~planned
            wt,_=weights(known,10);wp,_=weights(target,2)
            row=dict(STATION=sid,year=year,zone=str(s.set_index("id").loc[sid,"zone"]),dz=float(dz[sid]),reference_gate=wt is not None,
              reference=float(np.dot(wt[known],y[known])) if wt is not None else np.nan)
            for k,x in p.items():row[k]=float(np.dot(wp[target],x[target])) if wp is not None else np.nan
            site.append(row)
        ss=pd.DataFrame(site);sites.append(ss);report["sites"][str(year)]={}
        for label,v in (("le500",ss),("le250",ss[ss.dz.abs().le(250)]),("abs_dz_ge100",ss[ss.dz.abs().ge(100)])):
            v=v[v.reference_gate];r=dict(sites=len(v),zones=int(v.zone.nunique()),models={},gains={})
            if len(v)>=20 and v.zone.nunique()>=5 and v.reference.gt(0).sum()>=5:
                r["models"]={k:rate_metrics(v.reference,v[k]) for k in POINTS}
                r["gains"]={k:zone_gain(v.reference,v["raw__"+k.split("__")[1]],v[k],v.zone) for k in POINTS if not k.startswith("raw__")}
            report["sites"][str(year)][label]=r
        v=pp[pp.year.eq(year)].copy()
        for k in POINTS:v[k]=np.nan
        v["dz_a"]=v.station_a.map(dz);v["dz_b"]=v.station_b.map(dz)
        for i,r in v.iterrows():
            a,b=r.station_a,r.station_b
            if a not in good or b not in good:continue
            for k in POINTS:
                x=weighted_diff(pa[a][k],pa[b][k],target,2)
                if not x["gate"]:raise ValueError("full modeled contrast gate")
                v.loc[i,k]=x["delta"]
        eligible=v.station_a.isin(good)&v.station_b.isin(good)
        for k in ("baseline","onset_only"):
            if not np.allclose(v.loc[eligible,"raw__"+k],v.loc[eligible,k],rtol=0,atol=TOL):
                raise ValueError("V0.82 raw contrast replay")
        pairs.append(v)
    d=pd.concat(pairs,ignore_index=True);d.to_csv(out/"terrain_corrected_pair_contrasts.csv.gz",index=False)
    pd.concat(sites,ignore_index=True).to_csv(out/"terrain_corrected_site_rates.csv.gz",index=False)
    pd.concat(ww,ignore_index=True).to_csv(out/"station_weather_errors.csv.gz",index=False)
    pd.concat(point,ignore_index=True).to_csv(out/"point_predictions.csv.gz",index=False)
    for (cal,method),g in d.groupby(["caliper","method"]):
        r={}
        for sub,v in (("all",g),("climate_both_years",g[g.climate_both_years])):
            r[sub]=dict(years={str(y):pair_summaries(z) for y,z in v.groupby("year")},both_years=recurrence(v))
        report["pairs"][cal+"__"+method]=r
    report["warning"]="V0.84 actual static surface geopotential / g, station nominal elevation minus native height. Fixed environmental lapse6.5K/km, constant RH, dewpoint lapse1.8K/km, hydrostatic constant mixing ratio; cap hypothetical corrected dewpoint at corrected temperature (except zero dz identity). No wind correction, no condensation model or fit; temperature/moisture closures are hypotheses. Restrict abs dz<=500m and complete all1152 hours across all closures, >=200K to330K for thermodynamic formulas. Compare identical site/time support; abs dz<=250m and >=100m descriptive subsets. Weather observations from V0.74 exact report keys, no use in prediction; validation at nominal hours ±20min, not identical instant. Fixed model V0.55/58 with corrected lagged fields, original elevation feature, no target training, replay original V0.82 raw contrast. Point scores conditional on known labels; site annual reference and pair synchronous reference disjoint from all1152 input hours. Same selected71 endpoints, reuse observed years; not global independent validation or causal terrain effect. No release of physical fog/water layer."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={k:{s:{n:v for n,v in r["both_years"].items() if n.endswith("__onset_only")} for s,r in z.items()} for k,z in report["pairs"].items()}
    print(json.dumps(dict(status=report["status"],height=report["height"],support=report["support"],weather=report["weather"],point=report["point"],sites=report["sites"],pairs=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","plan","weather","climate","native-root","model","reports","local-weather","prior","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
