"""Reciprocal external CNN transfer. No test-time optimization."""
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




def compare(t):
    r={}
    y=t.fog.to_numpy(float)
    for key in ["physical","local_cnn","wide_cnn","local","wide"]:
        p=t[key].to_numpy()
        site=(t[key]-t.fog).groupby(t.STATION).mean()
        r[key]=[float(roc_auc_score(y,p)),float(average_precision_score(y,p)),
                float(np.mean((y-p)**2)),float(100*np.sqrt(np.mean(site**2)))]
    for unit in ["transfer_block","day"]:
        b,u=pd.factorize(t[unit])
        assert b.min()>=0
        w=np.random.default_rng(583).multinomial(len(u),np.full(len(u),1/len(u)),size=2000)
        for ref in ["local","physical"]:
            diff=(t[ref]-t.fog)**2-(t.wide-t.fog)**2
            gain=w@np.bincount(b,weights=diff)/(w@np.bincount(b))
            r[unit+ref]=np.quantile(gain,[.025,.975]).tolist()
    return r


def main(regime,target):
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

    other={"outside":"extra","extra":"outside"}[target]
    t=te[te.panel==target].copy()
    donor=te[te.panel==other].copy()
    def purge(d,x):
        return d[~d.transfer_block.isin(x.transfer_block)&~d.STATION.isin(x.STATION)].copy()
    tr,ca,donor=[purge(x,t) for x in (tr,ca,donor)]
    donor=purge(donor,ca)
    assert len(donor)>0
    expanded=pd.concat([tr,donor])
    # Historical calibration holds out dates at the same regional sites.
    assert not pd.concat([expanded,ca]).duplicated(["STATION","slot"]).any()
    assert not set(donor.STATION)&set(ca.STATION)
    for x in [expanded,ca]:
        assert not set(x.STATION)&set(t.STATION)
        assert not set(x.transfer_block)&set(t.transfer_block)
    assert pd.concat([expanded,ca,t]).index.is_unique
    r={"counts":{k:[len(x),x.STATION.nunique(),x.transfer_block.nunique(),int(x.fog.sum())]
       for k,x in zip(["train","cal","donor","test"],[tr,ca,donor,t])}}
    r["shared_cal_sites"]=len(set(tr.STATION)&set(ca.STATION))
    print("SPLIT",r,flush=True)
    from scripts.physics_ml_residual import monotone_prior,PROXY
    prior=monotone_prior(tr[PROXY],tr.fog)
    for key,x in [("local",tr),("wide",expanded)]:
        pred,meta=fit(x,ca,t,z,v,fixed_prior=prior)
        t[key]=pred["stack_contact"]
        t[key+"_cnn"]=pred["contact"]
        if key=="local":t["physical"]=pred["physical"]
        else:np.testing.assert_allclose(t.physical,pred["physical"])
        r[key+"_coef"]=meta["contact"]
    r.update(compare(t))
    refs=pd.concat([pd.read_csv(f"annual/ref{i}.csv",dtype={"STATION":str}) for i in range(8)])
    for step in [3,1]:
        ref=refs[(refs.regime==regime)&(refs.step==step)&refs.eligible.eq(True)&
                 refs.source.eq({"extra":"globaltrain","outside":"globaltest"}[target])]
        keys=["physical","local","wide"]
        annual=t.groupby("STATION")[keys].mean().join(ref.set_index("STATION")[["events","known"]],how="inner",validate="one_to_one")
        annual["rate"]=annual.events/annual.known
        assert len(annual)>0
        r[str(step)]=[len(annual)]+[float(100*np.sqrt(np.mean((annual[k]-annual.rate)**2))) for k in keys]
        annual.to_csv(root/f"annual{step}.csv")
    t[["STATION","slot","day","transfer_block","fog","physical","local_cnn","wide_cnn","local","wide"]].to_csv(root/"scores.csv.gz",index=False)
    print("RESULT",target,json.dumps(r,separators=(",",":"),allow_nan=False))
    (root/"metrics.json").write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main(*sys.argv[1:])
