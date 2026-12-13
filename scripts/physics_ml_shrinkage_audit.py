"""ML-v0.6: isolate physical information from probability shrinkage.
No fitting or new data. All panels already inspected; diagnostic only.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from kiri.transfer_decomposition import brier_parts,auc_parts
from kiri.exposure_bounds import summarize_stations,summarize,rank_rho
from scripts.physics_ml_residual import auc_delta

KEYS=["STATION","slot"]
LEARNERS=("hgb","xgb","xgb_offset")
PHYS="p_physics_calibrated"

def probability_mixtures(d,learner,w,train_rate,full_calendar):
    """Build equal-weight controls, using no observed fog to form a prediction."""
    if not 0<=w<=1 or not 0<=train_rate<=1:raise ValueError("invalid mixture parameters")
    d=d.copy();p=d[PHYS];q=d["p_"+learner]
    if not p.isna().equals(q.isna()):raise ValueError("unequal support")
    ok=p.notna()
    if not p[ok].between(0,1).all() or not q[ok].between(0,1).all():raise ValueError("invalid probabilities")
    d["pure"]=q
    d["physics_mix"]=(1-w)*p+w*q
    d["prior_mix"]=((1-w)*train_rate+w*q).where(ok)
    # Constant matched to the marginal physical mean, not fitted to labels.
    # For old matched panels only, this is label-availability-conditioned.
    d["mean_mix"]=((1-w)*p.mean()+w*q).where(ok)
    if full_calendar:
        s=d.groupby("STATION")[PHYS].transform("mean")
        d["site_mix"]=((1-w)*s+w*q).where(ok)
    return d

def loss_identity(d,learner,w):
    p=d[PHYS].to_numpy();q=d["p_"+learner].to_numpy();y=d.fog.to_numpy()
    bp=float(np.mean((p-y)**2));bq=float(np.mean((q-y)**2))
    disagreement=float(w*(1-w)*np.mean((p-q)**2))
    bm=float(np.mean((d.physics_mix-y)**2))
    if not np.isclose(bm,(1-w)*bp+w*bq-disagreement,atol=1e-12):raise RuntimeError("mixture identity")
    return dict(physics_brier=bp,ml_brier=bq,mix_brier=bm,weighted_disagreement=disagreement,
        component_penalty=(1-w)*(bp-bq),gain_vs_ml=bq-bm)

def rank_delta(a,b,obs,draws=400):
    a,b,obs=map(lambda x:np.asarray(x,float),(a,b,obs))
    if not(len(a)==len(b)==len(obs)):raise ValueError("unmatched rank input")
    ok=np.isfinite(a)&np.isfinite(b)&np.isfinite(obs);a,b,obs=a[ok],b[ok],obs[ok]
    def delta(i):
        x=rank_rho(a[i],obs[i]);y=rank_rho(b[i],obs[i])
        return None if x is None or y is None else y-x
    actual=delta(np.arange(len(a)))
    rng=np.random.default_rng(514)
    v=[delta(rng.integers(0,len(a),len(a))) for _ in range(draws)] if len(a)>=5 and actual is not None else []
    v=[x for x in v if x is not None]
    return dict(stations=len(a),delta=actual,valid_draws=len(v),
        interval=np.quantile(v,[.025,.975]).tolist() if len(v)>=.8*draws else None)

def compare(d,a,b,prev):
    pa,sa=brier_parts(d,a,"STATION");pb,sb=brier_parts(d,b,"STATION")
    if not sa.STATION.equals(sb.STATION):raise ValueError("unequal stations")
    g=sa[sa.n>=30];h=sb[sb.n>=30]
    ref,_=brier_parts(d.assign(reference=prev),"reference","STATION")
    # Differences in squared residuals exactly separate mean-site and within-site terms.
    gain=pa["brier"]-pb["brier"]
    mean=pa["group_mean_bias_squared"]-pb["group_mean_bias_squared"]
    centered=pa["centered_error"]-pb["centered_error"]
    if not np.isclose(gain,mean+centered,atol=1e-12):raise RuntimeError("Brier decomposition")
    rng=np.random.default_rng(514)
    by=sa.brier.to_numpy()-sb.brier.to_numpy()
    v=[float(by[rng.integers(0,len(by),len(by))].mean()) for _ in range(400)]
    rr=dict(gain=gain,mean_site_gain=mean,centered_gain=centered,
        equal_station_gain=float(by.mean()),equal_station_interval=np.quantile(v,[.025,.975]).tolist(),
        equal_station_skill_a=1-pa["equal_group_brier"]/ref["equal_group_brier"],
        equal_station_skill_b=1-pb["equal_group_brier"]/ref["equal_group_brier"],
        rank_delta=rank_delta(g.predicted,h.predicted,g.observed))
    for name,flag in [("fog",d.fog.eq(1)),("nonfog",d.fog.eq(0))]:
        rr[name+"_gain_contribution"]=float((((d[a]-d.fog)**2-(d[b]-d.fog)**2).where(flag,0)).mean())
    rr["paired"]={k:dict(brier=paired_delta(d,a,b,k,draws=400),auc=auc_delta(d,a,b,k)) for k in ("STATION","day","transfer_block")}
    return rr

def half_repeatability(d,names):
    dates=sorted(d.day.unique())
    a=d[d.day.isin(dates[::2])];b=d[d.day.isin(dates[1::2])]
    ag=lambda z:z.groupby("STATION").agg(n=("fog","size"),obs=("fog","mean"),**{k:(k,"mean") for k in names})
    g=ag(a).join(ag(b),lsuffix="_a",rsuffix="_b",how="inner")
    g=g[g.n_a.ge(15)&g.n_b.ge(15)]
    r=dict(stations=len(g),positive_a=int(g.obs_a.gt(0).sum()),positive_b=int(g.obs_b.gt(0).sum()),
        observed_half_rho=rank_rho(g.obs_a,g.obs_b),models={})
    for k in names:
        r["models"][k]=dict(model_a_vs_observed_b=rank_rho(g[k+"_a"],g.obs_b),
            model_b_vs_observed_a=rank_rho(g[k+"_b"],g.obs_a))
    return r

def assess(q,learner,w,rate,prev,calendar):
    q=probability_mixtures(q,learner,w,rate,calendar)
    names=["pure","physics_mix","prior_mix","mean_mix"]+(["site_mix"] if calendar else [])
    # All candidate probabilities have identical supported slots.
    for k in names:
        if not q[k].isna().equals(q.pure.isna()):raise ValueError("unequal candidate support")
    z=q[q.fog.notna()&q.pure.notna()].copy()
    r=dict(counts=counts(z),passes_label_gate=enough(z,30),models={},contrasts={},calendar={})
    if len(z):
        r["identity"]=loss_identity(z,learner,w)
        for k in names:
            r["models"][k]=dict(metrics=metrics(z.fog,z[k],prev),within=auc_parts(z,k,"STATION"))
        if r["passes_label_gate"]:
            for k in names:
                if k=="physics_mix":continue
                r["contrasts"][k+"__physics_mix"]=compare(z,k,"physics_mix",prev)
            r["half_repeatability"]=half_repeatability(z,names)
    if calendar:
        st={}
        for k in names:
            s=summarize_stations(q[KEYS+["fog",k]].rename(columns={k:"p"}).assign(supported=q[k].notna().to_numpy()))
            st[k]=s;r["calendar"][k]=summarize(s)
        common=st["pure"].n_known.ge(30)&st["pure"].n_model.gt(0)
        for k in names:
            if not st[k].STATION.equals(st["pure"].STATION):raise ValueError("site mismatch")
        a=st["pure"].loc[common]
        r["calendar_rank_delta"]={k:rank_delta(a.score_raw_available_mean,
            st[k].loc[common,"score_raw_available_mean"],a.observed_known_mean) for k in names if k!="pure"}
    return r

def read(path,full):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if full:
        if not d.slot.dt.year.eq(2018).all():raise ValueError("wrong 2018 year")
        d["panel"]="fresh2018";d["regime"]="night";d["transfer_block"]=d.block
    elif not d.slot.dt.year.isin([2019,2020,2023]).all():raise ValueError("wrong archived year")
    if d.duplicated(["panel","regime","scope"]+KEYS).any():raise ValueError("duplicate predictions")
    if not d.fog.dropna().isin([0,1]).all():raise ValueError("invalid labels")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    # Older tables retain no transfer block in V0.4, recovered by exact join later.
    return d

def run(parent,context,fresh,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);context=pathlib.Path(context);fresh=pathlib.Path(fresh)
    p=json.loads((parent/"summary.json").read_text());g=json.loads((context/"gates.json").read_text())
    f=json.loads((fresh/"summary.json").read_text())
    if p["status"]!="exploratory_physics_ml_offset_benchmark" or f["status"]!="frozen_2018_night_transfer":
        raise ValueError("wrong archived provenance")
    d=read(fresh/"predictions.csv.gz",True)
    if len(d)!=f["planned_slots"]*len(f["scopes"]):raise ValueError("calendar denominator mismatch")
    report=dict(status="retrospective_physical_information_vs_shrinkage",source_run=49047884070,groups={},
        warning="2018 already inspected. Fixed equal mixtures and frozen weights; constant matched physical mean is label-free for 2018. No new fit, no independent confirmation or annual/fine-grid claim. Full-calendar ranks use incomplete observed report fractions; bounds conditional on model scores.")
    for scope,v in d.groupby("scope",sort=True):
        spec=p["regimes"]["night"];prev=spec["reference_prevalence"]
        c=spec["scopes"][scope]["train"]
        rate=c["fog"]/c["n"]
        for learner in LEARNERS:
            for weight_name,w in [("half",.5),("global",g["night:"+scope][learner]["global_weight"])]:
                for group,q in [("all",v),("high1500",v[v.ELEVATION.ge(1500)]),
                                ("low500",v[v.ELEVATION.lt(500)])]:
                    label=":".join((scope,learner,weight_name,group))
                    r=assess(q,learner,w,rate,prev,True)
                    report["groups"][label]=r
                    print(json.dumps(dict(group=label,counts=r["counts"],weight=w,gate=r["passes_label_gate"],
                        identity=r.get("identity"),models={k:dict(auc=m["metrics"].get("roc_auc"),bss=m["metrics"].get("brier_skill"),
                        within=m["within"].get("within_auc"),rank=r["calendar"][k].get("rate_diagnostics",{}).get("raw_mean_vs_known_observed_rho"),
                        observed_coverage=r["calendar"][k].get("pooled_observed_coverage"),
                        model_coverage=r["calendar"][k].get("pooled_score_coverage"),
                        identified=r["calendar"][k].get("order_all")) for k,m in r["models"].items()},
                        contrasts={k:dict(gain=v["gain"],mean=v["mean_site_gain"],within=v["centered_gain"],
                        equal_station=v["equal_station_gain"],site_interval=v["paired"]["STATION"]["brier"]["bootstrap_95"],
                        rank_delta=v["rank_delta"]) for k,v in r["contrasts"].items()},
                        calendar_rank_delta=r.get("calendar_rank_delta"),half_repeatability=r.get("half_repeatability")),allow_nan=False),flush=True)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","context","fresh","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
