"""V0.48: same-row physics-score, ML and fixed-logit-offset comparison.

Historical station visibility target, not liquid occupancy. Existing ERA5
collocations retain nearest liquid level but not complete layer geometry.
This benchmark therefore uses an explicit *proxy*, not core.contact_probability.
No 2020/2023 fitting, tuning, or extrapolation to unsupported observations.
"""
import argparse
import json
import pathlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost as xgb
import joblib
from scipy.special import logit, expit
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from scripts.weather_only_transfer import load, REQ, SETS, fit as hgb_fit, predict as hgb_predict
from scripts.geographic_augmentation import combine, low_complexity_fit, extra_support, outside
from scripts.satellite_station_panel import heldout
from scripts.external_profile_benchmark import counts, enough, paired_delta
from scripts.weather_calibrate import metrics
from kiri.transfer_decomposition import auc_parts, brier_parts
from kiri.probability_diagnostics import calibration_diagnostics

FS = SETS["full_weather"]
PROXY = "physics_proximity"
EPS = 1e-6
MODELS = ["physics_calibrated", "logistic", "random_forest", "hgb", "xgb", "xgb_offset"]
XGB_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", max_depth=2,
                  eta=.05, min_child_weight=3, reg_lambda=5, subsample=1.,
                  colsample_bytree=1., seed=12, nthread=2, tree_method="hist")
ROUNDS = 120

def physics_proxy(d, sigma=100.):
    """Fixed nearest-liquid-level proximity at station +2m.
    Profile OK means all archived lowest-18-level LWC values were finite.
    Missing nearest level on such a profile means no level >= .01 g/m3
    in those levels, NOT absence of true fog. Missing/invalid profile stays NaN.
    No Gaussian layer-boundary or cloud-fraction probability is asserted.
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("invalid sigma")
    h = pd.to_numeric(d.era5_nearest_liquid_level_offset_m, errors="coerce").to_numpy(float)
    ok = d.era5_profile_ok.eq(True).to_numpy() & ~np.isinf(h)
    ans = np.full(len(d), np.nan)
    ans[ok & np.isnan(h)] = 0.
    valid = ok & np.isfinite(h)
    ans[valid] = np.exp(-.5*((h[valid]-2.)/sigma)**2)
    return ans

def prepare(d):
    d = d.copy()
    d[PROXY] = physics_proxy(d)
    return d

def supported(d):
    return d.dropna(subset=REQ+[PROXY]).copy()

def safe_logit(p):
    return logit(np.clip(np.asarray(p,float), EPS, 1-EPS))

def monotone_prior(score, y):
    """Training-only logistic calibration, nonnegative slope.
    The penalty stabilizes sparse labels; an uninformative score can flatten.
    """
    z=safe_logit(score); y=np.asarray(y,float)
    if len(y)==0 or len(np.unique(y)) != 2:
        raise ValueError("prior needs both classes")
    def fun(b):
        f=b[0]+b[1]*z
        loss=np.mean(np.logaddexp(0.,f)-y*f)+.001*b[1]**2/2
        r=expit(f)-y
        return loss,np.array([r.mean(),np.mean(r*z)+.001*b[1]])
    o=minimize(fun,[float(safe_logit(y.mean())),.1],jac=True,
               method="L-BFGS-B",bounds=[(None,None),(0.,None)])
    if not o.success or not np.isfinite(o.x).all():
        raise RuntimeError("prior calibration failed: "+o.message)
    return o.x

def prior_margin(d, prior):
    return prior[0]+prior[1]*safe_logit(d[PROXY])

def dm(d, prior=None, labelled=False):
    kw={}
    if labelled: kw["label"]=d.fog.to_numpy()
    if prior is not None: kw["base_margin"]=prior_margin(d,prior)
    return xgb.DMatrix(d[FS],feature_names=FS,**kw)

def raw_xgb(model,d,prior=None):
    return model.predict(dm(d,prior),output_margin=True).astype(float)

def calibrator(z,y):
    return LogisticRegression(C=1.,max_iter=1000).fit(np.asarray(z).reshape(-1,1),y)

def apply_cal(c,z):
    return c.predict_proba(np.asarray(z).reshape(-1,1))[:,1]

def fit_all(tr,ca):
    prior=monotone_prior(tr[PROXY],tr.fog)
    rf=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
        RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=30,
                               max_features="sqrt",random_state=12,n_jobs=2))
    rf.fit(tr[FS],tr.fog)
    x=xgb.train(XGB_PARAMS,dm(tr,labelled=True),num_boost_round=ROUNDS)
    h=xgb.train(XGB_PARAMS,dm(tr,prior,labelled=True),num_boost_round=ROUNDS)
    cals={
      "physics_calibrated":calibrator(prior_margin(ca,prior),ca.fog),
      "random_forest":calibrator(safe_logit(rf.predict_proba(ca[FS])[:,1]),ca.fog),
      "xgb":calibrator(raw_xgb(x,ca),ca.fog),
      "xgb_offset":calibrator(raw_xgb(h,ca,prior),ca.fog)}
    return dict(prior=prior,rf=rf,xgb=x,offset=h,cals=cals,
                logistic=low_complexity_fit(tr,ca,FS),hgb=hgb_fit(tr,ca,FS))

def predict_all(bundle,d):
    prior=bundle["prior"];c=bundle["cals"]
    return dict(
      physics_calibrated=apply_cal(c["physics_calibrated"],prior_margin(d,prior)),
      logistic=hgb_predict(bundle["logistic"],d),
      random_forest=apply_cal(c["random_forest"],safe_logit(bundle["rf"].predict_proba(d[FS])[:,1])),
      hgb=hgb_predict(bundle["hgb"],d),
      xgb=apply_cal(c["xgb"],raw_xgb(bundle["xgb"],d)),
      xgb_offset=apply_cal(c["xgb_offset"],raw_xgb(bundle["offset"],d,prior)))

def raw_rank(d, col):
    d=d.dropna(subset=[col])
    r=dict(counts=counts(d),passes_label_gate=enough(d,30))
    if d.fog.nunique()==2:
        r.update(roc_auc=float(roc_auc_score(d.fog,d[col])),
                 average_precision=float(average_precision_score(d.fog,d[col])))
    return r

def auc_delta(d,a,b,group,draws=400):
    y=d.fog.to_numpy(); p=d[a].to_numpy(); q=d[b].to_numpy()
    if len(np.unique(y))!=2:return None
    ids=list(d.groupby(group,sort=True).indices.values())
    if len(ids)<5:return None
    rng=np.random.default_rng(131);v=[]
    for _ in range(draws):
        i=np.concatenate([ids[j] for j in rng.integers(0,len(ids),len(ids))])
        if len(np.unique(y[i]))==2:
            v.append(float(roc_auc_score(y[i],q[i])-roc_auc_score(y[i],p[i])))
    return dict(delta=float(roc_auc_score(y,q)-roc_auc_score(y,p)),
                clusters=len(ids),valid_draws=len(v),
                interval=np.quantile(v,[.025,.975]).tolist() if len(v)>=.8*draws else None)

def station_rank(d,p,min_slots=30):
    g=d.groupby("STATION").agg(n=("fog","size"),obs=("fog","mean"),pred=(p,"mean"))
    g=g[g.n>=min_slots]
    rho=spearmanr(g.obs,g.pred).statistic if len(g)>2 and g.obs.nunique()>1 and g.pred.nunique()>1 else np.nan
    return dict(stations=len(g),positive_stations=int(g.obs.gt(0).sum()),
                spearman=float(rho) if np.isfinite(rho) else None)

def assess(d,prev):
    r=dict(counts=counts(d),passes_label_gate=enough(d,30),models={})
    if not len(d):return r
    r["raw_physics_proxy"]=raw_rank(d,PROXY)
    r["raw_direct_height_lwc"]=raw_rank(d,"era5_lwc_at_2m")
    for k in MODELS:
        p="p_"+k
        r["models"][k]=dict(metrics=metrics(d.fog,d[p],prev),
             calibration=calibration_diagnostics(d.fog,d[p]),
             station_rank=station_rank(d,p))
        if enough(d,30):
            r["models"][k].update(
                within_station=auc_parts(d,p,"STATION"),
                within_native_cell_time=auc_parts(d,p,"native_cell_time"),
                brier_station=brier_parts(d,p,"STATION")[0])
    return r

def run(regional,globaltrain,trainplan,regionaltest,globaltest,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a,g,b,c=[load(p,y) for p,y in [(regional,2024),(globaltrain,2024),(regionaltest,2020),(globaltest,2023)]]
    plan=json.loads(pathlib.Path(trainplan).read_text())
    if plan["year"]!=2024:raise ValueError("wrong training plan")
    forbidden={str(x["id"]) for x in plan["sites"]}
    if not set(a.STATION)<=forbidden:raise ValueError("regional training station outside plan")
    g=g[~g.STATION.isin(forbidden)].copy()
    a,g,combined,changed=combine(a,g)
    ids=forbidden|set(combined.STATION)
    if set(b.STATION)&ids or not b.block.map(heldout).all():raise ValueError("regional test leakage")
    c=c[outside(c)&~c.STATION.isin(ids)].copy()
    if set(c.STATION)&ids:raise ValueError("external test leakage")
    a,g,combined,b,c=[prepare(z) for z in (a,g,combined,b,c)]
    report=dict(status="exploratory_physics_ml_offset_benchmark",source_runs=[48977007071,48959971143,48979996982],
                versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                              sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__),
                changed_date_roles=changed,features=FS,physics_proxy_sigma_m=100,
                xgb_params=XGB_PARAMS,xgb_rounds=ROUNDS,regimes={})
    preds=[];bundles={}
    for regime in ("day","night"):
        aa=supported(a[a.nominal_illumination.eq(regime)])
        gg=supported(g[g.nominal_illumination.eq(regime)])
        cc=supported(combined[combined.nominal_illumination.eq(regime)])
        rt=aa[aa.split.eq("train")];rc=aa[aa.split.eq("cal")]
        rr=dict(status="blocked_regional_fit",regional_train=counts(rt),regional_cal=counts(rc),scopes={})
        report["regimes"][regime]=rr
        if not enough(rt,30) or not enough(rc,15):continue
        prev=float(rt.fog.mean());rr.update(status="fit",reference_prevalence=prev)
        bundles[regime]={}
        for scope,panel in [("regional",aa),("augmented",cc)]:
            tr=panel[panel.split.eq("train")];ca=panel[panel.split.eq("cal")]
            r=dict(status="blocked_fit",train=counts(tr),cal=counts(ca),panels={})
            rr["scopes"][scope]=r
            if not enough(tr,30) or not enough(ca,15):continue
            if scope=="augmented" and not all(extra_support(gg[gg.split.eq(k)]) for k in ("train","cal")):continue
            bundle=fit_all(tr,ca);bundles[regime][scope]=bundle
            r.update(status="fit",prior_coefficients=bundle["prior"].tolist(),
                     calibration_slopes={k:float(v.coef_[0,0]) for k,v in bundle["cals"].items()})
            for name,parent in [("regional_2020",b),("outside_region_2023",c)]:
                p0=parent[parent.nominal_illumination.eq(regime)]
                te=supported(p0)
                v=dict(parent=counts(p0),supported=counts(te),
                       coverage=len(te)/len(p0) if len(p0) else None,status="blocked_test_support")
                r["panels"][name]=v
                if not len(te):continue
                te["native_cell_time"]=(te.era5_native_lat.astype(str)+":"+te.era5_native_lon.astype(str)+":"+te.slot.astype(str))
                for k,p in predict_all(bundle,te).items():te["p_"+k]=p
                # Output identical rows for each model, even where the support gate fails.
                if len(te)>=.8*len(p0) and enough(te,30):
                    v["status"]="evaluated_reused_panel"
                    v["groups"]={k:assess(z,prev) for k,z in [
                        ("all",te),("direct_height",te[te.era5_lwc_at_2m.notna()]),
                        ("elevation_ge500",te[te.ELEVATION.ge(500)]),
                        ("elevation_ge1500",te[te.ELEVATION.ge(1500)])]}
                    v["paired"]={}
                    for x,y in [("physics_calibrated","xgb_offset"),("hgb","xgb_offset"),("xgb","xgb_offset")]:
                        pa,pb="p_"+x,"p_"+y
                        v["paired"][x+"__"+y]={k:dict(brier=paired_delta(te,pa,pb,k,draws=400),
                            auc=auc_delta(te,pa,pb,k)) for k in ("STATION","day","transfer_block")}
                preds.append(te[["STATION","slot","day","fog","ELEVATION","transfer_block","native_cell_time",PROXY,
                    "era5_lwc_at_2m"]+["p_"+k for k in MODELS]].assign(regime=regime,scope=scope,panel=name))
    report["warning"]="Previously inspected 2020/2023 panels; no new independent confirmation. Proxy is nearest modeled liquid level, not actual cloud boundary contact, true liquid occupancy, fine spatial validation, or climatological exposure. Raw proximity and LWC are ranked only; probability scores are separately calibrated. Model candidates not selected on these outcomes; future frozen validation required. Cluster intervals separate, not crossed."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    if preds:pd.concat(preds,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
    if bundles:joblib.dump(bundles,out/"models.joblib")
    compact={}
    for regime,r in report["regimes"].items():
        compact[regime]={}
        for scope,s in r["scopes"].items():
            compact[regime][scope]={}
            for name,v in s["panels"].items():
                q=v.get("groups",{}).get("all",{})
                compact[regime][scope][name]=dict(status=v["status"],coverage=v["coverage"],counts=v["supported"],
                    raw=q.get("raw_physics_proxy"),models={k:dict(auc=m["metrics"].get("roc_auc"),
                    ap=m["metrics"].get("average_precision"),bss=m["metrics"].get("brier_skill"),
                    station_rank=m["station_rank"],cell_time=m.get("within_native_cell_time",{}).get("within_auc"))
                    for k,m in q.get("models",{}).items()})
    print(json.dumps(dict(status=report["status"],versions=report["versions"],regimes=compact),allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("regional","globaltrain","trainplan","regionaltest","globaltest","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.regional,a.globaltrain,a.trainplan,a.regionaltest,a.globaltest,a.out)
