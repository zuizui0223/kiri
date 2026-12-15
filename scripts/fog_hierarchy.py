"""Station frequency and within-station variation added at the stacking stage of the contact CNN."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import torch
from scipy.special import expit,logit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.fog_cnn import load,outside,supported,prepare,assemble
from scripts.fog_transfer import wide_windows,fit
from scripts.fog_smooth import weights,interval,counts



def solve_shift(raw,ids,target):
    # A single shift per site preserves all within-site rankings.
    lo=np.full(len(target),-80.)
    hi=-lo
    n=np.bincount(ids)
    for _ in range(60):
        mid=(lo+hi)/2
        avg=np.bincount(ids,weights=expit(raw+mid[ids]))/n
        lo=np.where(avg<target,mid,lo)
        hi=np.where(avg>=target,mid,hi)
    p=expit(raw+mid[ids])
    np.testing.assert_allclose(np.bincount(ids,weights=p)/n,target,atol=1e-10)
    return p


def hierarchy(ca,te,z,inputs,pred,meta):
    assert not set(ca.STATION)&set(te.STATION)
    beta=np.asarray(meta["contact"])
    raw=inputs@beta[1:]+beta[0]
    np.testing.assert_allclose(expit(raw[len(ca):]),pred["stack_contact"])
    f=pd.concat([ca,te],ignore_index=True)
    f["base"]=expit(raw)
    f["moist"]=(f.surface_depression_K<2).astype(float)
    f["calm"]=(f.wind10_ms<2).astype(float)
    ids,stations=pd.factorize(f.STATION,sort=False)
    n=ca.STATION.nunique()
    assert np.all(ids[:len(ca)]<n) and np.all(ids[len(ca):]>=n)
    site=f.groupby("STATION",sort=False)
    columns=["ELEVATION","era5_lowest_height_offset_m","surface_t_K","surface_depression_K",
             "wind10_ms","moist","calm","stability_proxy_K","era5_lowest_cloud_fraction"]
    desc=site[columns].mean()
    patches=z.numpy()[site.tid.first().to_numpy()]
    for radius in [6,18,45]:
        patch=patches[:,48-radius:49+radius,48-radius:49+radius]
        desc["position"+str(radius)]=-patch.mean(axis=(1,2))
        desc["rough"+str(radius)]=patch.std(axis=(1,2))
    base=site.base.mean().to_numpy().clip(1e-9,1-1e-9)
    y=ca.groupby("STATION",sort=False).fog.mean().to_numpy()
    assert np.isfinite(desc.to_numpy()).all()
    X=StandardScaler().fit(desc.iloc[:n]).transform(desc).clip(-3,3)
    offset=logit(base)
    meta["variables"]=list(desc.columns)
    test_ids=ids[len(ca):]-n
    for name in ["intercept","linear","neural"]:
        shifts=[]
        for seed in ([17,39,71] if name=="neural" else [17]):
            torch.manual_seed(seed)
            x=torch.tensor(X,dtype=torch.float64)
            if name=="intercept":
                x=x[:,:1]*0
            if name=="neural":
                net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],12),torch.nn.Tanh(),
                                        torch.nn.Linear(12,6),torch.nn.Tanh(),torch.nn.Linear(6,1))
            else:
                net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],1))
            net=net.double()
            torch.nn.init.zeros_(net[-1].weight)
            torch.nn.init.zeros_(net[-1].bias)
            opt=torch.optim.Adam(net.parameters(),lr=.01)
            for _ in range(180):
                opt.zero_grad()
                adj=net(x[:n]).ravel()
                prob=torch.sigmoid(torch.as_tensor(offset[:n])+adj)
                loss=((prob-torch.as_tensor(y))**2).mean()+.0002*adj.square().mean()
                loss=loss+1e-6*sum(w.square().sum() for w in net.parameters())
                loss.backward()
                opt.step()
            with torch.no_grad():
                shifts.append(net(x[n:]).ravel().numpy())
        shift=np.mean(shifts,axis=0).clip(-2,2)
        target=expit(offset[n:]+shift)
        pred[name]=solve_shift(raw[len(ca):],test_ids,target)
        meta[name]=np.quantile(shift,[0,.1,.5,.9,1]).tolist()
    return desc.iloc[n:]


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
    for base,key in [(b,"neural") for b in ["physical","stack_contact","intercept","linear"]]+[("stack_contact","linear")]:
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
    old=d[d.dsm_ok&d.nominal_illumination.eq(regime)&d.panel.ne("source")]
    te=pd.concat([old,te.assign(panel="extra")])
    pred,meta,inputs=fit(tr,ca,te,z,v,return_inputs=True)
    desc=hierarchy(ca,te,z,inputs,pred,meta)
    desc.to_csv(root/"station_features.csv")
    models=["physical","stack_contact","intercept","linear","neural"]
    cols=["STATION","slot","day","transfer_block","panel","fog","ELEVATION","era5_lowest_height_offset_m"]
    t=te[cols].assign(**{k:pred[k] for k in models})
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
                r["cases"][sid]=dict(n=len(h),fog=int(h.fog.sum()),avg=h[models].mean().to_dict())
            label=key+"_"+tag
            print("RESULT",label,json.dumps(r,separators=(",",":"),allow_nan=False))
            (root/(label+".json")).write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
