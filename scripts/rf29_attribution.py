"""RF29: attribution audit of frozen RF28, without any holdout tuning."""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
import rf28_physical_transfer as r

B=list(r.BLOCKS)
FULL=(1<<len(B))-1
NBOOT=1000
def subset_cols(mask,hier=False):
    selected=[b for i,b in enumerate(B) if mask&(1<<i)]
    cols=[v for b in selected for v in r.BLOCKS[b]]
    if hier and "flux_lift" in cols and "terrain" not in selected:
        cols.remove("flux_lift")
    return cols
def names(tag):return [f"{tag}{i:02d}" for i in range(FULL+1)]
def shapley(errors):
    """Each subset is on last axis. Positive = lower error attributable to block."""
    e=np.asarray(errors)
    assert e.shape[-1]==FULL+1
    a=[]
    for i in range(len(B)):
        v=np.zeros(e.shape[:-1])
        for mask in range(FULL+1):
            if mask&(1<<i):continue
            k=mask.bit_count()
            w=math.factorial(k)*math.factorial(len(B)-k-1)/math.factorial(len(B))
            v+=w*(e[...,mask]-e[...,mask|(1<<i)])
        a.append(v)
    out=np.stack(a,axis=-1)
    assert np.allclose(out.sum(axis=-1),e[...,0]-e[...,FULL],atol=1e-9)
    return out

def predictions(train,test,mode,fold):
    assert train.region.nunique()>=4
    assert not set(train.region)&set(test.region)
    q=test.copy()
    q["mode"]=mode;q["fold"]=fold
    q["training_regions"]=";".join(sorted(train.region.unique()))
    for tag,hier in [("p",False),("h",True)]:
        for mask,k in enumerate(names(tag)):
            q[k]=r.predict(train,test,subset_cols(mask,hier))
    q["elevation"]=r.predict(train,test,["z"])
    for f in r.FEATURES:
        q["drop_"+f]=r.predict(train,test,[x for x in r.FEATURES if x!=f])
    assert np.allclose(q.p15,q.h15)
    return q

def attribute(summary,keys):
    o=[]
    for row in summary.to_dict("records"):
        base={k:row[k] for k in keys}
        for tag in ("p","h"):
            e=np.array([row[k] for k in names(tag)])
            v=shapley(e)
            o.append(dict(**base,partition=("RF28_original" if tag=="p" else "interaction_hierarchical"),
                     baseline_error=row["baseline"],uniform_error=e[0],physical_error=e[FULL],
                     uniform_gain=row["baseline"]-e[0],physical_increment=e[0]-e[FULL],
                     total_gain=row["baseline"]-e[FULL],**dict(zip(B,v))))
    return pd.DataFrame(o)

def frame_bootstrap(frames,P):
    """Resample observed 14-day blocks within camera/year; identical draws for all arms.
    Predictions are fixed; uncertainty is conditional on the fitted models.
    """
    rng=np.random.default_rng(20261231)
    predcols=["baseline",*names("p"),*names("h")]
    metrics=["baseline_gain","uniform_gain","physical_increment",
             *["shapley_"+b for b in B],*["hier_"+b for b in B],
             *["drop_"+b for b in B]]
    collected={};point={}
    for cam,q in P.groupby("cam",sort=True):
        q=q.sort_values(r.KEY).reset_index(drop=True)
        k=q[r.KEY].assign(_k=np.arange(len(q)))
        F=frames[frames.cam==cam].merge(k,on=r.KEY,validate="m:1")
        F["t0"]=pd.to_datetime(F.t0)
        F["block"]=(F.t0.dt.dayofyear-1)//14
        F=F.groupby(["year","block","_k"]).seen.agg(["sum","size"]).reset_index()
        obs=np.zeros((NBOOT,len(q)));den=np.zeros_like(obs)
        for _,g in F.groupby("year"):
            idx=np.sort(g.block.unique());n=len(idx)
            sums=g.pivot(index="block",columns="_k",values="sum").reindex(index=idx,columns=range(len(q))).fillna(0).to_numpy()
            ns=g.pivot(index="block",columns="_k",values="size").reindex(index=idx,columns=range(len(q))).fillna(0).to_numpy()
            a=rng.multinomial(n,np.ones(n)/n,size=NBOOT)
            obs+=a@sums;den+=a@ns
        ok=(den>0).all(axis=1)
        obs=np.divide(obs,den,out=np.full_like(obs,np.nan),where=den>0)
        obs[~ok]=np.nan
        orig=frames[frames.cam==cam].merge(k,on=r.KEY,validate="m:1").groupby("_k").seen.mean().reindex(range(len(q)))
        assert np.allclose(orig,q.seen,atol=1e-8)
        def transform(E):
            p=E[...,1:17];h=E[...,17:33];bl=E[...,0]
            full=p[...,FULL];u=p[...,0]
            drop=np.stack([p[...,FULL^(1<<i)]-full for i in range(len(B))],axis=-1)
            return np.concatenate([np.stack([bl-full,bl-u,u-full],axis=-1),shapley(p),shapley(h),drop],axis=-1)
        z=q[predcols].to_numpy(float)
        E=100*np.mean(np.abs(z[None,:,:]-obs[:,:,None]),axis=1)
        E0=100*np.mean(np.abs(z-q.seen.to_numpy()[:,None]),axis=0)
        # shapley identities hold only on finite draws; explicitly mask missing bands.
        oo=np.full((NBOOT,len(metrics)),np.nan)
        oo[ok]=transform(E[ok])
        collected[q.site.iloc[0]]=oo
        point[q.site.iloc[0]]=transform(E0)
    collected["panel"]=np.mean(list(collected.values()),axis=0)
    point["panel"]=np.mean(list(point.values()),axis=0)
    out=[]
    for s,x in collected.items():
        for j,m in enumerate(metrics):
            v=x[:,j];v=v[np.isfinite(v)]
            assert len(v)>=100,(s,m,len(v))
            a,b=np.quantile(v,[.025,.975])
            out.append(dict(site=s,metric=m,estimate_pp=point[s][j],q025=a,q975=b,
                            positive_fraction=(v>0).mean(),valid_draws=len(v)))
    return pd.DataFrame(out)

def run():
    F=pd.read_csv("input/features.csv")
    orig=pd.read_csv("input/predictions.csv")
    decision=json.loads(Path("input/decision.json").read_text())
    assert decision["baseline_release_sha256"]==r.G12
    assert set(F.cam)==set(r.CAMS) and len(F)==462
    assert not F.duplicated(r.KEY).any()
    P=[]
    for fold in sorted(F.region.unique()):
        test=F[F.region==fold];train=r.exclusion(F,test)
        P.append(predictions(train,test,"group_cv",fold))
    test=F[F.cam.isin(r.TEST)]
    train=r.exclusion(F,test)
    P.append(predictions(train,test,"fixed_holdout","Tateyama-Hiuchi-Hiuchigatake"))
    P=pd.concat(P,ignore_index=True)
    ix=["mode","fold",*r.KEY]
    O=P.merge(orig[ix+["baseline","uniform","elevation","physical",*["minus_"+b for b in B]]],on=ix,validate="1:1",suffixes=("","_old"))
    assert len(O)==len(P)==len(orig)
    for a,b in [("baseline","baseline_old"),("elevation","elevation_old"),("p00","uniform"),
                ("p15","physical"),*[(f"p{FULL^(1<<i):02d}","minus_"+k) for i,k in enumerate(B)]]:
        assert np.allclose(O[a],O[b],atol=1e-8,rtol=1e-8),(a,b,np.max(abs(O[a]-O[b])))
    print("RF28 reproduction OK",len(P),"prediction groups",flush=True)
    cols=["baseline","elevation",*names("p"),*names("h"),*["drop_"+f for f in r.FEATURES]]
    E=P[["mode","region","site",*r.KEY]].copy()
    E[cols]=100*abs(P[cols].sub(P.seen,axis=0))
    S=E.groupby(["mode","region","site"],as_index=False)[cols].mean()
    R=S.groupby(["mode","region"],as_index=False)[cols].mean()
    A=R.groupby("mode",as_index=False)[cols].mean()
    at=pd.concat([attribute(S,["mode","region","site"]).assign(level="site"),
                  attribute(R,["mode","region"]).assign(level="region"),
                  attribute(A,["mode"]).assign(level="panel")],ignore_index=True)
    combo=[]
    for row in A.to_dict("records"):
        for tag in ("p","h"):
            for mask,k in enumerate(names(tag)):
                combo.append(dict(mode=row["mode"],partition=tag,mask=mask,
                    blocks="+".join(b for i,b in enumerate(B) if mask&(1<<i)) or "none",
                    mae_pp=row[k],gain_from_v12_pp=row["baseline"]-row[k],
                    gain_from_uniform_pp=row["p00"]-row[k]))
    drop=[]
    for row in S.to_dict("records"):
        for f in r.FEATURES:
            drop.append(dict(mode=row["mode"],region=row["region"],site=row["site"],feature=f,
                     full_mae_pp=row["p15"],without_mae_pp=row["drop_"+f],
                     conditional_gain_pp=row["drop_"+f]-row["p15"]))
    # Explicit training-region jackknife, all settings frozen.
    jack=[]
    for omit in [None,*sorted(train.region.unique())]:
        t=train if omit is None else train[train.region!=omit]
        q=predictions(t,test,"jackknife",omit or "all")
        for site,g in q.groupby("site"):
            e=100*abs(g[names("p")].sub(g.seen,axis=0)).mean().to_numpy()
            base=100*abs(g.baseline-g.seen).mean()
            v=shapley(e)
            jack.append(dict(omit=omit or "none",site=site,n_train_regions=t.region.nunique(),
                        baseline_mae_pp=base,physical_mae_pp=e[-1],gain_pp=base-e[-1],
                        **dict(zip(B,v))))
    jk=pd.DataFrame(jack)
    jkpanel=jk.groupby(["omit","n_train_regions"],as_index=False)[["baseline_mae_pp","physical_mae_pp","gain_pp",*B]].mean()
    boot=frame_bootstrap(pd.read_csv("prep/frames.csv"),P[P["mode"]=="fixed_holdout"])
    out=Path("results");out.mkdir(exist_ok=True)
    for n,d in dict(subset_predictions=P,site_errors=S,region_errors=R,panel_errors=A,shapley=at,
        subset_scores=pd.DataFrame(combo),feature_drop=pd.DataFrame(drop),train_region_jackknife=jk,
        train_region_jackknife_panel=jkpanel,paired_block_bootstrap=boot).items():
        d.to_csv(out/(n+".csv"),index=False)
    strict=S[S["mode"]=="fixed_holdout"]
    v=at[(at.level=="panel")&(at["mode"]=="fixed_holdout")]
    print("FIXED SITES",strict[["site","baseline","p00","elevation","p15",*["p%02d"%(FULL^(1<<i)) for i in range(len(B))]]].round(3).to_string(index=False))
    print("ATTRIBUTION",v[["partition","baseline_error","uniform_error","physical_error","uniform_gain","physical_increment","total_gain",*B]].round(3).to_string(index=False))
    print("BOOTSTRAP",boot[boot.site=="panel"].round(3).to_string(index=False))
    print("JACKKNIFE",jkpanel.round(3).to_string(index=False))
    summary=["# RF29 attribution of frozen RF28","","> Predictive error attribution, not causal effects. No subset selected for release.","",
             "RF28 decision: "+str(decision["pass_all"]),"","## Fixed holdout MAE (percentage points)","",
             "```",strict[["site","baseline","p00","elevation","p15"]].round(3).to_string(index=False),"```",
             "## Shapley allocation (positive = benefit)","",
             "```",v[["partition","uniform_gain","physical_increment","total_gain",*B]].round(3).to_string(index=False),"```",
             "## Conditional paired 14-day-block bootstrap","", "```",
             boot[boot.site=="panel"].round(3).to_string(index=False),"```",
             "## Leave-one-training-region sensitivity","","```",jkpanel.round(3).to_string(index=False),"```"]
    (out/"SUMMARY.md").write_text("\n".join(summary)+"\n")
    print("SUCCESS: all sixteen subsets, two interaction definitions, fixed-group tests")
def selftest():
    v=np.array([1.5,.5,-.3,.2])
    e=np.array([10-sum(v[i] for i in range(4) if m&(1<<i)) for m in range(16)])
    assert np.allclose(shapley(e),v)
    assert "flux_lift" not in subset_cols(2,True) and "flux_lift" in subset_cols(6,True)
    assert subset_cols(15)==r.FEATURES
    print("RF29 selftest passed")
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="selftest":selftest()
    else:run()
