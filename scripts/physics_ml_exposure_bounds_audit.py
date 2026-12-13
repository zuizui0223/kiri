"""ML-v0.13: partial identification and geographic influence of site-skill gains.

Use only the archived 2018 V0.11 cross-fitted predictions. Bounds condition
on fixed predictions and binary potential reports, not physical truth.
No refit, no site selection on outcomes, no new weather.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import brentq

CONTRASTS=[("rich","rich_fog"),("rich_profile","rich_profile_fog"),
           ("rich","rich_profile"),("rich","rich_profile_fog"),
           ("rich","direct_half"),("direct_hgb","direct_half")]
GROUPS=("target_coverage_ge80_zone_cv","target_known_ge30_zone_cv")
DELTAS=(0.,.005,.01,.025,.05,.1,.25,1.)

def rate_bounds(fog,known,n):
    f,k,n=np.broadcast_arrays(np.asarray(fog,float),np.asarray(known,float),np.asarray(n,float))
    if not np.isfinite(f+k+n).all() or np.any((f<0)|(k<f)|(n<k)|(n<=0)|(k<=0)):
        raise ValueError("invalid observed counts")
    return f/n,(f+n-k)/n

def loss_gain_bounds(a,b,lo,hi):
    """Exact min/max of squared-loss gain over independent rate intervals."""
    a,b,lo,hi=np.broadcast_arrays(*[np.asarray(v,float) for v in (a,b,lo,hi)])
    if not np.isfinite(a+b+lo+hi).all() or np.any((a<0)|(a>1)|(b<0)|(b>1)|(lo<0)|(hi>1)|(lo>hi)):
        raise ValueError("invalid probabilities or bounds")
    x=(a-lo)**2-(b-lo)**2
    y=(a-hi)**2-(b-hi)**2
    return np.minimum(x,y),np.maximum(x,y)

def sensitivity_bounds(f,k,n,delta):
    """Missing-slot rate within delta of the observed rate (scenario only)."""
    if not 0<=delta<=1:raise ValueError("invalid sensitivity")
    f,k,n=map(lambda x:np.asarray(x,float),(f,k,n))
    rate_bounds(f,k,n)
    y=f/k;miss=n-k
    return (f+miss*np.clip(y-delta,0,1))/n,(f+miss*np.clip(y+delta,0,1))/n

def weighted_mean(v,w):
    return float(np.average(np.asarray(v,float),weights=np.asarray(w,float)))

def sensitivity(d,a,b,w):
    f=d.observed_fog.to_numpy();k=d.known_n.to_numpy();n=d.n.to_numpy()
    a,b=d[a].to_numpy(),d[b].to_numpy()
    def bound(delta):
        lo,hi=sensitivity_bounds(f,k,n,delta)
        l,h=loss_gain_bounds(a,b,lo,hi)
        return weighted_mean(l,w),weighted_mean(h,w)
    values={str(x):dict(zip(("lower","upper"),bound(x))) for x in DELTAS}
    start=bound(0.)[0];end=bound(1.)[0]
    if start<=0:tip=0.
    elif end>=0:tip=None
    else:tip=float(brentq(lambda x:bound(x)[0],0.,1.,xtol=1e-12))
    return dict(bounds=values,first_delta_allowing_nonpositive_gain=tip,
                positive_under_unrestricted_missingness=end>0)

def pair_order(a,b,lo,hi):
    a,b,lo,hi=map(lambda x:np.asarray(x,float),(a,b,lo,hi))
    i,j=np.triu_indices(len(a),1)
    o=np.where(lo[i]>hi[j]+1e-12,1,np.where(lo[j]>hi[i]+1e-12,-1,0))
    ok=o!=0
    def concord(v):
        z=np.sign(v[i]-v[j]);r=np.where(z==0,.5,(z==o).astype(float))
        return float(r[ok].mean()) if ok.any() else None
    return dict(all_pairs=len(i),identified_pairs=int(ok.sum()),
                identified_fraction=float(ok.mean()) if len(i) else None,
                concordance_a=concord(a),concordance_b=concord(b))

def influence(d,a,b):
    d=d.copy()
    d["gain"]=(d[a]-d.observed_rate)**2-(d[b]-d.observed_rate)**2
    z=d.groupby("zone",sort=True).gain.agg(["sum","size","mean"]).reset_index()
    total=float(z["sum"].sum());n=len(d)
    pos=z["sum"].clip(lower=0);den=float(pos.sum())
    positive_zone_share=float(pos.max()/den) if den else None
    z["gain_without_zone"]=(total-z["sum"])/(n-z["size"])
    rng=np.random.default_rng(613);arr=z[["sum","size"]].to_numpy(float)
    draws=arr[rng.integers(0,len(z),size=(2000,len(z)))].sum(axis=1)
    w=1./d.groupby("zone").gain.transform("size")
    equal_zone=float(z["mean"].mean())
    zones=z[["zone","sum","size","mean","gain_without_zone"]].to_dict("records")
    return dict(equal_site_gain=float(d.gain.mean()),equal_zone_gain=equal_zone,
        paired_zone_interval=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist(),
        zones_positive=int(z["sum"].gt(0).sum()),zones_total=len(z),
        max_zone_share_positive_gain=positive_zone_share,
        leave_zone_out_fixed_prediction_gain_min=float(z.gain_without_zone.min()),
        leave_zone_out_fixed_prediction_gain_max=float(z.gain_without_zone.max()),
        leave_zone_out_nonpositive=int(z.gain_without_zone.le(0).sum()),
        bounds_equal_site=sensitivity(d,a,b,np.ones(len(d))),
        bounds_equal_zone=sensitivity(d,a,b,w),zones=zones)

def assess(d):
    # Use every included site and no outcome-based pruning.
    if d.STATION.duplicated().any() or d.zone.isna().any() or d.zone.nunique()<5:raise ValueError("site/zone support")
    if not d.weather_coverage.eq(1).all() or not d.known_n.eq(d.matched_n).all():
        raise ValueError("2018 complete-score replay required")
    if not np.allclose(d.observed_rate,d.observed_fog/d.known_n,atol=1e-12,rtol=0):
        raise ValueError("observed rate replay")
    lo,hi=rate_bounds(d.observed_fog,d.known_n,d.n)
    report=dict(sites=len(d),zones=int(d.zone.nunique()),positive_sites=int(d.observed_rate.gt(0).sum()),
        known_slots=int(d.known_n.sum()),scheduled_slots=int(d.n.sum()),
        median_label_coverage=float(d.label_coverage.median()),contrasts={})
    for a,b in CONTRASTS:
        aa,bb="pred_"+a,"pred_"+b
        r=influence(d,aa,bb)
        r["orders"]=pair_order(d[aa],d[bb],lo,hi)
        report["contrasts"][a+"__"+b]=r
    return report

def run(root,out):
    root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((root/"summary.json").read_text())
    if p["status"]!="retrospective_vertical_information_beyond_climate":raise ValueError("wrong parent")
    s=pd.read_csv(root/"site_predictors.csv.gz",dtype={"STATION":str},low_memory=False)
    s=s[s.year.eq(2018)].copy()
    if len(s)!=357 or int(s.known_n.sum())!=13908 or int(s.observed_fog.sum())!=205:
        raise ValueError("wrong archived target")
    d=pd.read_csv(root/"predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    if d.duplicated(["group","STATION"]).any():raise ValueError("duplicate archived predictions")
    report=dict(status="retrospective_exposure_gain_partial_identification",parent_run=49064881154,
        groups={},warning="Fixed 2018 OOF models already inspected. Partial-identification bounds on hypothetical binary scheduled reports, conditional on the archived predictions; not calibrated intervals, refitted-model bounds, physical fog, annual climatology or ecological effects. Missing-slot sensitivity imposes a hypothetical absolute rate difference, not an estimated missingness mechanism. Zone omission keeps fitted predictions unchanged. No new fit.")
    tables=[]
    for name,n in zip(GROUPS,(141,183)):
        q=d[d.group.eq(name)].copy()
        if len(q)!=n:raise ValueError("archived group count")
        check=q[["STATION","observed_rate","known_n","n","observed_fog"]].merge(
            s[["STATION","observed_rate","known_n","n","observed_fog"]],on="STATION",validate="one_to_one",suffixes=("","_saved"))
        if len(check)!=len(q):raise ValueError("site keys")
        for k in ("observed_rate","known_n","n","observed_fog"):
            if not np.allclose(check[k],check[k+"_saved"],rtol=0,atol=1e-12):raise ValueError("site replay "+k)
        for k in ("hgb","physics","half"):q["pred_direct_"+k]=q[k+"_mean"]
        r=assess(q);report["groups"][name]=r
        compact={}
        for k,v in r["contrasts"].items():
            compact[k]={x:v[x] for x in ("equal_site_gain","equal_zone_gain","paired_zone_interval","zones_positive",
                "zones_total","max_zone_share_positive_gain","leave_zone_out_fixed_prediction_gain_min",
                "leave_zone_out_nonpositive","orders")}
            compact[k]["bounds"]=v["bounds_equal_site"]
        print(json.dumps(dict(group=name,sites=r["sites"],zones=r["zones"],median_coverage=r["median_label_coverage"],
            contrasts=compact),allow_nan=False),flush=True)
        for k,v in r["contrasts"].items():
            tables.extend(dict(group=name,contrast=k,**z) for z in v["zones"])
    pd.DataFrame(tables).to_csv(out/"zone_influence.csv",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.root,a.out)
