"""Cross-fitted mixture of experts added at the stacking stage of the contact CNN."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import map_coordinates
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.fog_cnn import load,outside,supported,prepare,assemble
from scripts.fog_transfer import wide_windows,fit
from scripts.fog_smooth import weights,interval,counts


from scripts.fog_uplift import check,features
from scripts.physics_ml_residual import PROXY
from scipy.special import softmax
from scipy.optimize import minimize
from sklearn.model_selection import LeaveOneGroupOut


def mixture(tr,ca,te,z,v,inputs,pred,meta,groups):
    f=pd.concat([tr,ca,te])
    n=len(ca)
    y=ca.fog.to_numpy(float)
    def scaled(X):
        X=np.asarray(X)
        assert np.isfinite(X).all()
        return StandardScaler().fit(X[:len(tr)]).transform(X[len(tr):]).clip(-3,3)
    calm=np.exp(-f.wind10_ms.to_numpy()/2)
    humid=f.surface_rh_water.to_numpy()
    stable=f.stability_proxy_K.to_numpy()
    profile=v[f.index]
    contact=(profile[:,2]*np.exp(-.5*((profile[:,1]-2)/100)**2)).max(1)
    prox=f[PROXY].to_numpy()
    up=groups["upwind"]
    cues=scaled(np.column_stack([up["water4050"],up["excess4050"],calm*humid,calm*stable,contact,prox]))
    design=[np.column_stack(list(up.values())),
            np.column_stack([calm,stable,humid,calm*stable,calm*humid,f.surface_depression_K]),
            np.column_stack([contact,prox,contact*humid,prox*humid])]
    oof=np.zeros((n,3))
    test=[]
    for j,(name,raw) in enumerate(zip(["upwind","calm","cloud"],design)):
        X=np.column_stack([inputs,.2*scaled(raw)])
        def fit_one(ix):
            return LogisticRegression(C=1,max_iter=1000,tol=1e-8).fit(X[ix],y[ix])
        for i,h in LeaveOneGroupOut().split(X[:n],y,ca.day):
            oof[h,j]=fit_one(i).predict_proba(X[h])[:,1]
        pred[name]=fit_one(np.arange(n)).predict_proba(X[n:])[:,1]
        test.append(pred[name])
    assert (oof>0).all()
    test=np.column_stack(test)
    pred["equal"]=test.mean(1)
    # Fixed, label-free weights on standardized process cues
    rule=softmax(cues[n:].reshape(-1,3,2).mean(2),axis=1)
    pred["rule"]=(test*rule).sum(1)
    for name,A in [("constant",np.ones((len(cues),1))),
                   ("adaptive",np.column_stack([np.ones(len(cues)),cues]))]:
        def objective(theta):
            b=theta.reshape(-1,3)
            w=softmax(A[:n]@b,axis=1)
            p=(w*oof).sum(1).clip(1e-10,1-1e-10)
            r=(p-y)/(p*(1-p))
            grad=A[:n].T@(r[:,None]*w*(oof-p[:,None]))
            loss=-np.sum(y*np.log(p)+(1-y)*np.log1p(-p))
            return loss+2*np.sum(b*b),(grad+4*b).ravel()
        opt=minimize(objective,np.zeros(3*A.shape[1]),jac=True,method="L-BFGS-B")
        if not opt.success: raise RuntimeError(opt.message)
        w=softmax(A[n:]@opt.x.reshape(-1,3),axis=1)
        np.testing.assert_allclose(w.sum(1),1.)
        pred[name]=(test*w).sum(1)
        meta[name]=opt.x.reshape(-1,3).tolist()
    return w


def evaluate(d,models):
    result = dict(**counts(d),sites=d.STATION.nunique(),metrics={},gains={})
    for key in models:
        err = (d[key]-d.fog)**2
        site = (d[key]-d.fog).groupby(d.STATION).mean()
        result["metrics"][key] = dict(brier=float(err.mean()),rmse=float(np.sqrt((site**2).mean())),
             auc=float(roc_auc_score(d.fog,d[key])),ap=float(average_precision_score(d.fog,d[key])),
             pos=float(err[d.fog==1].mean()),neg=float(err[d.fog==0].mean()))
    blocks,draw = weights(d,"transfer_block")
    days,dd = weights(d,"day")
    sites = d.groupby("STATION").transfer_block.nunique()
    assert sites.max()==1
    for base,key in [(b,"adaptive") for b in ["physical","stack_contact","equal","constant","rule"]]:
        diff = ((d[base]-d.fog)**2-(d[key]-d.fog)**2).to_numpy()
        a = {"gain":float(diff.mean())}
        for k,ids,draws in [("block",blocks,draw),("day",days,dd)]:
            a[k] = interval((draws@np.bincount(ids,weights=diff))/(draws@np.bincount(ids)))
        site = d.assign(b=blocks).groupby("STATION")
        ix = site.b.first().to_numpy()
        def rmse(k):
            err = (site[k].mean()-site.fog.mean()).to_numpy()
            return np.sqrt((draw@np.bincount(ix,weights=err**2))/(draw@np.bincount(ix)))
        a["site_block"] = interval(rmse(base)-rmse(key))
        result["gains"][base+"-"+key] = a
    return result


def main(regime):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=Path("audit")
    root.mkdir(exist_ok=True)
    d,v,_=assemble()
    z=wide_windows(d)
    src=d[d.panel.eq("source")]
    raw=load("data/globaltrain/surface_route_pairs.csv.gz",2024)
    pool=raw[outside(raw)&~raw.STATION.isin(d.STATION)&~raw.transfer_block.isin(src.transfer_block)]
    q=supported(prepare(pool)).copy()
    parts=[np.load(f"extra/profile{i}.npz") for i in range(8)]
    keys=pd.MultiIndex.from_arrays([np.concatenate([p[k] for p in parts]) for k in ("station","stamp")])
    idx=keys.get_indexer(pd.MultiIndex.from_arrays([q.STATION,q.slot.dt.strftime("%Y%m%d%H")]))
    assert (idx>=0).all() and len(set(idx))==len(q)
    u=np.concatenate([p["values"] for p in parts])[idx].astype(float)
    np.testing.assert_allclose(u[:,0,-1],q.era5_lowest_temperature_K,atol=.002)
    np.testing.assert_allclose(u[:,1,-1],q.era5_lowest_height_offset_m,atol=.002)
    u[:,0,:]-=u[:,0,-1:].copy()
    assert np.isfinite(u).all()
    parts=[np.load(f"extra/wide{i}.npz") for i in range(4)]
    ids=pd.Index(np.concatenate([p["station"] for p in parts]))
    j=ids.get_indexer(q.STATION)
    assert (j>=0).all()
    a=np.concatenate([p["values"] for p in parts])
    ok=(np.isfinite(a).mean(axis=(1,2))>=.95)&np.isfinite(a[:,48,48])
    ok &= np.isfinite(a[:,32:65,32:65]).mean(axis=(1,2))>=.95
    q["tid"]=j+len(z)
    q.index=np.arange(len(d),len(d)+len(q))
    z=torch.cat([z,torch.from_numpy(np.nan_to_num(a-a[:,48:49,48:49]))])
    v=np.concatenate([v,u])
    sub=src[src.dsm_ok&src.nominal_illumination.eq(regime)]
    tr,ca=sub[sub.split.eq("train")],sub[sub.split.eq("cal")]
    te=q[ok[j]&q.nominal_illumination.eq(regime)].copy()
    assert not set(te.STATION)&set(d.STATION)
    assert not set(te.transfer_block)&set(src.transfer_block)
    check()
    old=d[d.dsm_ok&d.nominal_illumination.eq(regime)&d.panel.ne("source")]
    te=pd.concat([old,te.assign(panel="extra")])
    pred,meta,inputs=fit(tr,ca,te,z,v,return_inputs=True)
    f=pd.concat([tr,ca,te])
    groups=features(f,z.numpy())
    w=mixture(tr,ca,te,z,v,inputs,pred,meta,groups)
    models=["physical","stack_contact","upwind","calm","cloud","equal","rule","constant","adaptive"]
    cols=["STATION","slot","day","transfer_block","panel","fog","ELEVATION","era5_lowest_height_offset_m"]
    t=te[cols].assign(**{k:pred[k] for k in models},**{k:a[-len(te):] for k,a in groups["upwind"].items()})
    t[["wu","ws","wc"]]=w
    assert not t.duplicated(["STATION","slot"]).any()
    assert t[models].apply(lambda a:a.between(0,1).all()).all()
    assert len(t)==(23793 if regime=="night" else 22755)
    t.to_csv(root/"scores.csv.gz",index=False)
    (root/"fit.json").write_text(json.dumps(meta))
    ids=["98328099999","96207099999","57776099999"]
    for key,q in t.groupby("panel"):
        for tag,g in [("all",q),("omit",q[~q.STATION.isin(ids)])]:
            if tag=="omit" and len(g)==len(q): continue
            r=evaluate(g,models)
            r["weights"]=g[["wu","ws","wc"]].mean().to_list()
            r["cases"]={}
            for sid,h in g[g.STATION.isin(ids)].groupby("STATION"):
                r["cases"][sid]=dict(n=len(h),fog=int(h.fog.sum()),avg=h[models+["wu","ws","wc"]].mean().to_dict())
            label=key+"_"+tag
            print("RESULT",label,json.dumps(r,separators=(",",":"),allow_nan=False))
            (root/(label+".json")).write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
