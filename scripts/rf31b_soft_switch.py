"""RF31b diagnostic soft-switch of elevation and cloud relative geometry experts.
No new weather, no changed support or release. RF31 outcomes already observed,
so this is an exploratory attribution comparison, not a fresh validation.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge
import rf28_physical_transfer as r
import rf31_subgrid_cloud as a
OUT=Path("rf31b");OUT.mkdir(exist_ok=True)
BASE=["baseline",*a.arms()]
EXTRA=["cloud_only","equal_mix","switch_above","switch_transition","switch_relative","switch_region","switch_contact","learned_relative"]
COLS=[*BASE,*EXTRA]
def fit(train,test,cols):
    w=r.weights(train)
    target=r.log(train.seen.to_numpy())-r.log(train.raw_baseline.to_numpy())
    x=train[cols].to_numpy(float);xt=test[cols].to_numpy(float)
    mu=np.average(x,axis=0,weights=w);sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),1e-6)
    m=Ridge(alpha=4).fit((x-mu)/sd,target,sample_weight=w)
    sh=np.clip(m.predict(np.clip((xt-mu)/sd,-3,3)),-.5,.5)
    return np.where(test.eligible,expit(r.log(test.baseline.to_numpy())+sh),test.baseline)
def learned_gate(train,test):
    # Cross-fitted counterfactual training predictions. Gate sees only outer
    # training regions, never outer test labels or published external aggregates.
    from scipy.optimize import minimize
    ecols=a.arms()["elevation_subgrid"];ccols=["native_contact","native_base_gap","native_top_gap"]
    C=[]
    for group in train.region.unique():
        val=train[train.region==group].copy();tr=r.exclusion(train,val)
        if tr.region.nunique()<4:continue
        val["baseline"]=val.raw_baseline;val["eligible"]=True
        val["e"]=fit(tr,val,ecols);val["c"]=fit(tr,val,ccols)
        C.append(val)
    if not C:return np.full(len(test),.5)
    D=pd.concat(C,ignore_index=True)
    if D.region.nunique()<4:return np.full(len(test),.5)
    cols=["native_contact","native_base_gap","native_top_gap","native_no_layer","contact_delta","dz"]
    w=r.weights(D);w=w/w.sum();x=D[cols].to_numpy(float);z=test[cols].to_numpy(float)
    mu=np.average(x,axis=0,weights=w);sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),1e-6)
    x=np.c_[np.ones(len(x)),(x-mu)/sd];z=np.c_[np.ones(len(z)),np.clip((z-mu)/sd,-3,3)]
    y=D.seen.to_numpy();e=D.e.to_numpy();c=D.c.to_numpy()
    def loss(b):
        g=expit(x@b)
        return np.sum(w*(y-(e+(c-e)*g))**2)+.01*np.sum(b*b)
    res=minimize(loss,np.zeros(x.shape[1]),method="BFGS")
    assert np.isfinite(res.fun)
    return expit(z@res.x)

def predict(train,test,panel):
    q=a.model(train,test,panel)
    q["cloud_only"]=fit(train,test,["native_contact","native_base_gap","native_top_gap"])
    A=q.elevation_subgrid.to_numpy();C=q.cloud_only.to_numpy()
    # Physics-derived mixture weights, not selected by observed labels:
    # - how often the coarse mountain lies above nearest cloud layer
    # - change in layer contact between native and coarse heights
    # - union-like sum clipped to [0,1], and mountain-average version
    above=np.clip(q.coarse_above_layer.to_numpy(),0,1)
    transition=np.clip(abs(q.contact_delta.to_numpy()),0,1)
    g=np.clip(above+transition,0,1)
    region=pd.Series(g,index=q.index).groupby(q.region).transform("mean").to_numpy()
    conditional=np.clip(q.native_contact.to_numpy()/np.maximum(1-q.native_no_layer.to_numpy(),1e-6),0,1)
    learned=learned_gate(train,test)
    for name,w in [("equal_mix",np.full(len(q),.5)),("switch_above",above),("switch_transition",transition),
                   ("switch_relative",g),("switch_region",region),("switch_contact",conditional),("learned_relative",learned)]:
        q["gate_"+name]=np.where(q.eligible,w,0.)
        q[name]=np.where(q.eligible,(1-w)*A+w*C,q.baseline)
        assert np.array_equal(q.loc[~q.eligible,name],q.loc[~q.eligible,"baseline"])
    return q
def main():
    D=pd.read_csv(r.one("input/**/features.csv"));orig=pd.read_csv(r.one("input/**/predictions.csv"))
    F=D[D.kind=="camera"];H=F[F.cam.isin(r.TEST)]
    P=[]
    for z in F.region.unique():
        te=F[F.region==z];P.append(predict(r.exclusion(F,te),te,"old_LOMO"))
    P.append(predict(r.exclusion(F,H),H,"old_fixed_holdout"))
    for site,Q in D[D.kind=="visibility"].groupby("site"):
        tr=r.exclusion(F[~F.cam.isin(r.TEST)],pd.concat([Q,H],ignore_index=True))
        if tr.region.nunique()>=4:P.append(predict(tr,Q,"new_visibility"))
    Z=pd.concat(P,ignore_index=True)
    Q=Z.merge(orig[["panel",*r.KEY,*BASE]],on=["panel",*r.KEY],validate="1:1",suffixes=("","_orig"))
    assert len(Q)==len(Z)==len(orig)
    for col in BASE:assert np.allclose(Q[col],Q[col+"_orig"],atol=1e-8,rtol=1e-8),col
    Z.to_csv(OUT/"predictions.csv",index=False)
    V=Z[Z.eligible].copy();V[COLS]=100*abs(V[COLS].sub(V.seen,axis=0))
    S=V.groupby(["panel","region","site"],as_index=False)[COLS].mean();S.to_csv(OUT/"site_mae_pp.csv",index=False)
    R=S.groupby(["panel","region"],as_index=False)[COLS].mean()
    T=R.groupby("panel")[COLS].mean();T.to_csv(OUT/"panel_mae_pp.csv")
    G=Z[Z.eligible].groupby(["panel","region","site"],as_index=False)[["gate_switch_relative","gate_switch_region","gate_switch_above","gate_switch_transition","gate_switch_contact","gate_learned_relative"]].mean()
    G.to_csv(OUT/"gate_by_site.csv",index=False)
    E=D[D.kind.isin(["annual_visibility","seasonal_sensor"])]
    ext=[]
    for site,Y in E.groupby("site"):
        tr=r.exclusion(F[~F.cam.isin(r.TEST)],pd.concat([Y,H],ignore_index=True))
        if tr.region.nunique()<4:continue
        Q=predict(tr,Y,"external_aggregate")
        for col in COLS:
            a0=Y.benchmark_baseline.iloc[0];v=a0+(Q[col]-Q.baseline).sum()*Y.benchmark_weight.iloc[0];obs=Y.benchmark_obs.iloc[0]
            ext.append(dict(site=site,kind=Y.kind.iloc[0],model=col,obs=obs,pred=v,mae_pp=100*abs(v-obs)))
    pd.DataFrame(ext).to_csv(OUT/"external_aggregate_scores.csv",index=False)
    (OUT/"decision.json").write_text(json.dumps({"primary_new_visibility_regions":int(R[R.panel=="new_visibility"].region.nunique()),"adopt":False,"reason":"exploratory after RF31; no new independent matched visibility panel","release_modified":False},indent=2))
    print("RF31 exact reproduction verified",len(orig));print(T.round(4).to_string());print(S[S.panel=="old_fixed_holdout"].round(4).to_string(index=False))
    print(pd.DataFrame(ext).round(4).to_string(index=False));print(G[G.panel=="old_fixed_holdout"].round(4).to_string(index=False))
if __name__=="__main__":main()
