"""Transfer diagnostics and source-only contextual recalibration."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import logit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.fog_wind import assemble,wide_windows,make_images,FS,calibrator,apply_cal,enough,counts

MET = ["surface_t_K","surface_depression_K","wind10_ms","solar_hour_sin",
       "solar_hour_cos","stability_proxy_K","era5_lowest_rh_water","era5_lowest_cloud_fraction"]
RH = "surface_rh_water"
KEY = ["STATION","slot"]


from scripts.physics_ml_residual import monotone_prior,prior_margin,PROXY
from scripts.fog_cnn import Fusion


def overlap(images,v,width):
    h = torch.tensor(v[:,1,:],dtype=torch.float32)
    c = torch.tensor(v[:,2,:],dtype=torch.float32)
    assert (h[:,:-1]>h[:,1:]).all() and c.min()>=-1e-5 and c.max()<=1.00001
    out = torch.empty_like(images)
    for i in range(0,len(v),128):
        k = slice(i,i+128)
        # Maximum cloud fraction weighted by distance from local surface +2m
        dist = (50*images[k].sinh()+2).unsqueeze(1)-h[k,:,None,None,None]
        out[k] = (dist.div_(width).square_().mul_(-.5).exp_()*c[k,:,None,None,None]).amax(1)
    ref = (c*torch.exp(-.5*((h-2)/width)**2)).amax(1)
    torch.testing.assert_close(out[:,:,16,16],ref[:,None].expand(-1,3),atol=.0001,rtol=.0001)
    return out


def fit(tr,ca,te,z,v,return_inputs=False, fixed_prior=None):
    frames = pd.concat([tr,ca,te])
    prior = monotone_prior(tr[PROXY],tr.fog) if fixed_prior is None else fixed_prior
    offset = torch.tensor(prior_margin(frames,prior),dtype=torch.float32)
    scores0 = prior_margin(ca,prior)
    pred = {"physical":apply_cal(calibrator(scores0,ca.fog),prior_margin(te,prior))}
    a = v[tr.index]
    col = (v[frames.index]-a.mean(axis=(0,2),keepdims=True))/a.std(axis=(0,2),keepdims=True).clip(1e-5)
    col = torch.tensor(col.clip(-8,8),dtype=torch.float32)
    pp = make_pipeline(SimpleImputer(strategy="median",add_indicator=True,
                                    keep_empty_features=True),StandardScaler()).fit(tr[FS])
    x = torch.tensor(pp.transform(frames[FS]).clip(-8,8),dtype=torch.float32)
    y = torch.tensor(tr.fog.to_numpy(float),dtype=torch.float32)
    images = make_images(frames,z,"north")
    meta = {"training":counts(tr),"calibration":counts(ca)}
    for mode,width in [("contact",100)]:
        cloud = overlap(images,v[frames.index],width)
        scores = []
        for seed in (17,39,71):
            torch.manual_seed(seed)
            net = Fusion(x.shape[1])
            net.land[0] = nn.Conv2d(6,4,5,stride=3)
            opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
            def f(ix):
                return offset[ix]+net(x[ix],col[ix],torch.cat([images[ix],cloud[ix]],1),True,True)
            for epoch in range(25):
                for ix in torch.randperm(len(tr)).split(256):
                    opt.zero_grad()
                    loss = nn.functional.binary_cross_entropy_with_logits(f(ix),y[ix])
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                scores.append(torch.cat([f(ix) for ix in torch.arange(len(tr),len(x)).split(512)]).numpy())
        mean = np.mean(scores,axis=0)
        cal = calibrator(mean[:len(ca)],ca.fog)
        pred[mode] = apply_cal(cal,mean[len(ca):]).astype(float)
        if mode in ("contact","frequency","grouped"):
            inputs = np.column_stack([np.r_[scores0,prior_margin(te,prior)],mean])
            m = LogisticRegression(C=1.,max_iter=1000,tol=1e-8).fit(inputs[:len(ca)],ca.fog)
            pred["stack_"+mode] = m.predict_proba(inputs[len(ca):])[:,1]
            meta[mode] = [float(m.intercept_[0]),*m.coef_[0].tolist()]
        print("fit",mode,flush=True)
    context = ["ELEVATION","era5_lowest_height_offset_m","surface_t_K",
               RH,"wind10_ms","stability_proxy_K"]
    both = pd.concat([ca,te])
    scaler = StandardScaler().fit(tr[context])
    u = scaler.transform(both[context]).clip(-3,3)
    # Common intercept and score penalties, stronger shrinkage on context.
    for name,features in [("terrain",u[:,:2]),("context",u)]:
        X = np.column_stack([inputs,features*.2])
        m = LogisticRegression(C=1.,max_iter=1000,tol=1e-8).fit(X[:len(ca)],ca.fog)
        pred[name] = m.predict_proba(X[len(ca):])[:,1]
        meta[name] = m.coef_[0].tolist()
    from scipy.spatial import cKDTree
    # Distance from each test case to available training conditions.
    tree = cKDTree(scaler.transform(tr[context]))
    dist = tree.query(scaler.transform(both[context]),k=5)[0][:,-1]
    cut = np.quantile(dist[:len(ca)],.95)
    te["remote"] = dist[len(ca):]>cut
    pred["fallback"] = np.where(te.remote,pred["physical"],pred["stack_contact"])
    meta["cut"] = float(cut)
    if return_inputs:
        return pred,meta,inputs
    return pred,meta


def weights(d,key):
    idx = pd.factorize(d[key],sort=True)[0]
    n = idx.max()+1
    return idx,np.random.default_rng(243).multinomial(n,np.full(n,1/n),size=2000)


def interval(x):
    v = x[np.isfinite(x)]
    return [len(v),*np.quantile(v,[.025,.975]).tolist()] if len(v) else None


def evaluate(d,models):
    result = dict(**counts(d),metrics={},gains={})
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
    for base,key in [(b,k) for b in ["physical","stack_contact"] for k in
                     ["stack_contact","terrain","context","fallback"] if b!=k]:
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
    out = Path("results/transfer")
    out.mkdir(exist_ok=True,parents=True)
    d,v,_ = assemble()
    z = wide_windows(d)
    p = d[d.dsm_ok & d.nominal_illumination.eq(regime)]
    src = p[p.panel=="source"]
    tr,ca = src[src.split=="train"],src[src.split=="cal"]
    te = p[p.panel!="source"].copy()
    assert enough(tr,30) and enough(ca,15)
    assert not set(te.STATION)&set(src.STATION) and not set(tr.day)&set(ca.day)
    pred,meta = fit(tr,ca,te,z,v)
    cols = KEY+["day","transfer_block","panel","ELEVATION","fog",RH,"LATITUDE","LONGITUDE",
                "remote","era5_lowest_height_offset_m"]+MET
    t = te[cols].assign(**pred)
    old = pd.read_csv("previous/predictions.csv.gz",dtype={"STATION":str},float_precision="round_trip")
    old.slot = pd.to_datetime(old.slot,utc=True)
    t = t.merge(old[KEY+["fog","physical","stack_contact"]],on=KEY,validate="one_to_one",suffixes=("","_old"))
    assert len(t)==len(te)==len(old) and t.fog.eq(t.fog_old).all()
    np.testing.assert_allclose(t.physical,t.physical_old,atol=1e-6)
    meta["drift"] = float(abs(t.stack_contact-t.stack_contact_old).max())
    t["delta"] = (t.stack_contact-t.fog)**2-(t.physical-t.fog)**2
    t.to_csv(out/"predictions.csv.gz",index=False)
    print("META",json.dumps(meta,separators=(",",":")))
    for panel,q in t.groupby("panel"):
        r = evaluate(q,list(pred))
        r["slices"] = {}
        axes = dict(elev=q.ELEVATION>=1500,latitude=q.LATITUDE.abs()>=45,
            cold=q.surface_t_K<273.15,humid=q[RH]>=.9,wind=q.wind10_ms>=5,
            stability=q.stability_proxy_K>=0,offset=q.era5_lowest_height_offset_m.abs()>=100,
            remote=q.remote,positive=q.fog.eq(1),highprob=q.stack_contact>=.1)
        def summary(g):
            return [len(g),g.STATION.nunique(),int(g.fog.sum()),float(g.physical.mean()),
                    float(g.stack_contact.mean()),float(g.delta.sum()/len(q))]
        for name,flag in axes.items():
            r["slices"][name]=[summary(q[sel]) if sel.any() else None for sel in [flag,~flag]]
        sites = q.groupby("STATION").delta.sum().sort_values(ascending=False)
        r["top"] = []
        for sid in sites.index[:5]:
            g=q[q.STATION==sid]
            r["top"].append([str(sid),float(g.ELEVATION.iloc[0]),*summary(g)])
        r["drop"] = [float(q[~q.STATION.isin(sites.index[:n])].delta.mean()) for n in [1,3,5]]
        (out/(panel+".json")).write_text(json.dumps(r,allow_nan=False))
        print("RESULT",panel,json.dumps(r,separators=(",",":"),allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
