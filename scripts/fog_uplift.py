"""Directional uplift proxies added at the stacking stage of the contact CNN."""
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


def rise(z,tid,u,v,r,direction):
    # u points east, v north. Raster rows increase southwards.
    speed=np.hypot(u,v)
    x=-direction*u/np.maximum(speed,.5)
    y=direction*v/np.maximum(speed,.5)
    heights=[]
    for angle in np.deg2rad([-15,0,15]):
        j=48+(x*np.cos(angle)-y*np.sin(angle))*r/90
        i=48+(x*np.sin(angle)+y*np.cos(angle))*r/90
        heights.append(map_coordinates(z,[tid,i,j],order=1,mode="nearest"))
    return np.where(speed>=.5,-np.mean(heights,axis=0),0.)


def features(f,z):
    u,v=f.u10.to_numpy(),f.v10.to_numpy()
    speed=np.hypot(u,v)
    np.testing.assert_allclose(speed,f.wind10_ms,atol=1e-5)
    td=f.surface_td_K.to_numpy()-273.15
    rho=611.2*np.exp(17.67*td/(td+243.5))/(461.5*f.surface_t_K.to_numpy())
    lcl=125*np.maximum(f.surface_depression_K.to_numpy(),0)
    common=dict(lcl=lcl,transport=rho*speed)
    groups={"weather":common}
    for name,direction in [("upwind",1),("reverse",-1)]:
        a=common.copy()
        for r in [540,1620,4050]:
            h=rise(z,f.tid.to_numpy(),u,v,r,direction)
            w=speed*h/r
            a[f"w{r}"]=w
            a[f"water{r}"]=rho*np.maximum(w,0)
            a[f"excess{r}"]=np.maximum(h-lcl,0)
        groups[name]=a
    return groups


def check():
    z=np.indices((97,97))[1]-48
    for relief,u,v in [(z,1.,0.),(-z.T,0.,1.)]:
        for sign in [-1,1]:
            a=rise(relief[None].astype(float),np.array([0]),np.array([u]),np.array([v]),540,sign)
            assert 5.8<sign*a[0]<6
    assert rise(z[None],np.array([0]),np.zeros(1),np.zeros(1),540,1)[0]==0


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
    for base,key in [(b,"upwind") for b in ["physical","stack_contact","weather","reverse"]]:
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
    for name,values in groups.items():
        raw=np.column_stack(list(values.values()))
        assert np.isfinite(raw).all()
        scaled=StandardScaler().fit(raw[:len(tr)]).transform(raw[len(tr):]).clip(-3,3)
        X=np.column_stack([inputs,scaled*.2])
        model=LogisticRegression(C=1,max_iter=1000,tol=1e-8).fit(X[:len(ca)],ca.fog)
        pred[name]=model.predict_proba(X[len(ca):])[:,1]
        meta[name]=dict(zip(values,model.coef_[0,2:].tolist()))
    models=["physical","stack_contact","weather","upwind","reverse"]
    cols=["STATION","slot","day","transfer_block","panel","fog","ELEVATION","era5_lowest_height_offset_m"]
    t=te[cols].assign(**{k:pred[k] for k in models},**{k:a[-len(te):] for k,a in groups["upwind"].items()})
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
            r["cases"]={}
            for sid,h in g[g.STATION.isin(ids)].groupby("STATION"):
                r["cases"][sid]=dict(n=len(h),fog=int(h.fog.sum()),avg=h[models+["lcl","w4050","excess4050"]].mean().to_dict())
            label=key+"_"+tag
            print("RESULT",label,json.dumps(r,separators=(",",":"),allow_nan=False))
            (root/(label+".json")).write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
