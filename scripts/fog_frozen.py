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
    info=site[["fog","base"]].mean()
    info["sparse_n"]=site.size()
    info["transfer_block"]=site.transfer_block.first()
    info["panel"]=site.panel.first()
    info["role"]=np.where(np.arange(len(info))<n,"source","test")
    assert not set(ca.STATION)&set(te.STATION)
    return desc.join(info).join(site.physical.mean())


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
    from scripts.physics_ml_residual import monotone_prior,prior_margin,PROXY
    from scripts.fog_wind import calibrator,apply_cal
    prior=monotone_prior(tr[PROXY],tr.fog)
    m=prior_margin(ca,prior)
    ca=ca.assign(physical=apply_cal(calibrator(m,ca.fog),m))
    te=te.assign(physical=pred["physical"])
    info=hierarchy(ca,te,z,inputs,pred,meta)
    assert len(info)==ca.STATION.nunique()+te.STATION.nunique()
    info.to_csv(root/"frozen.csv")
    print("FROZEN",info.groupby("panel").size().to_dict())


if __name__=="__main__":
    main(sys.argv[1])
