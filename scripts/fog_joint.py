"""Joint event and off-date annual station loss."""
from scripts.fog_transfer import (nn,monotone_prior,PROXY,prior_margin,apply_cal,calibrator,
    make_pipeline,SimpleImputer,StandardScaler,FS,make_images,counts,overlap,Fusion)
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
from scripts.fog_transfer import wide_windows
from scripts.fog_smooth import weights,interval,counts




def fit(tr,ca,te,z,v,rates, fixed_prior):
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
    groups=tr.reset_index(drop=True).groupby("STATION").indices
    sites=sorted(set(groups)&set(rates.index))
    assert len(sites)>10 and not set(sites)&set(te.STATION)
    targets=torch.tensor(rates.loc[sites].to_numpy(),dtype=torch.float32)
    meta["annual_sites"]=len(sites)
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
            rng=np.random.default_rng(seed)
            for epoch in range(25):
                for ix in torch.randperm(len(tr)).split(256):
                    opt.zero_grad()
                    loss = nn.functional.binary_cross_entropy_with_logits(f(ix),y[ix])
                    # Two complete station series per update, equal site weight.
                    j=rng.choice(len(sites),2,replace=False)
                    rows=[groups[sites[i]] for i in j]
                    pred_site=f(torch.as_tensor(np.concatenate(rows))).sigmoid()
                    avg=torch.stack([s.mean() for s in pred_site.split([len(a) for a in rows])])
                    loss=loss+.25*nn.functional.binary_cross_entropy(avg.clamp(1e-7,1-1e-7),targets[j])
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
    return pred,meta

def compare(t):
    r={}
    y=t.fog.to_numpy(float)
    for key in ["physical","local_cnn","wide_cnn","local","wide","joint"]:
        p=t[key].to_numpy()
        site=(t[key]-t.fog).groupby(t.STATION).mean()
        r[key]=[float(roc_auc_score(y,p)),float(average_precision_score(y,p)),
                float(np.mean((y-p)**2)),float(100*np.sqrt(np.mean(site**2)))]
    for unit in ["transfer_block","day"]:
        b,u=pd.factorize(t[unit])
        assert b.min()>=0
        w=np.random.default_rng(583).multinomial(len(u),np.full(len(u),1/len(u)),size=2000)
        for ref in ["local","wide"]:
            diff=(t[ref]-t.fog)**2-(t.joint-t.fog)**2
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

    old=pd.read_csv("prior/scores.csv.gz",dtype={"STATION":str})
    old.slot=pd.to_datetime(old.slot,utc=True)
    old=old.set_index(["STATION","slot"]).loc[pd.MultiIndex.from_frame(t[["STATION","slot"]])]
    assert len(old)==len(t)
    np.testing.assert_array_equal(old.fog.to_numpy(),t.fog.to_numpy())
    for k in ["local","wide","physical","local_cnn","wide_cnn"]:t[k]=old[k].to_numpy()
    t["delta"]=(t.wide-t.fog)**2-(t.local-t.fog)**2
    def breakdown(g):
        return [len(g),int(g.fog.sum()),float(g.local.mean()),float(g.wide.mean()),float(g.delta.sum()/len(t))]
    for key,group in [("event",t.fog),("moist",t.surface_depression_K<2),("calm",t.wind10_ms<2),("cold",t.surface_t_K<273.15),("high",t.ELEVATION>=1000)]:
        r[key]={str(k):breakdown(g) for k,g in t.groupby(group)}
    sites=t.groupby("STATION").delta.sum().sort_values(ascending=False)
    r["top"]={k:breakdown(t[t.STATION==k])+t.loc[t.STATION==k,["surface_t_K","surface_depression_K","wind10_ms","ELEVATION"]].mean().tolist() for k in sites.index[:3]}
    r["drop3"]=float(t[~t.STATION.isin(sites.index[:3])].delta.mean())
    print("DIAG",json.dumps(r),flush=True)
    refs=pd.concat([pd.read_csv(f"annual/ref{i}.csv",dtype={"STATION":str}) for i in range(8)])
    sel=refs[(refs.regime==regime)&(refs.step==3)&refs.eligible.eq(True)&
             ((refs.source.eq("regional")&refs.STATION.isin(tr.STATION))|
              (refs.source.eq({"outside":"globaltrain","extra":"globaltest"}[target])&refs.STATION.isin(donor.STATION)))].set_index("STATION",verify_integrity=True)
    assert not set(sel.index)&set(t.STATION)
    pred,meta=fit(expanded,ca,t,z,v,sel.events/sel.known,fixed_prior=prior)
    np.testing.assert_allclose(t.physical,pred["physical"],atol=1e-7)
    t["joint"]=pred["stack_contact"]
    r["annual_sites"]=meta["annual_sites"]
    r.update(compare(t))
    for step in [3,1]:
        ref=refs[(refs.regime==regime)&(refs.step==step)&refs.eligible.eq(True)&
                 refs.source.eq({"extra":"globaltrain","outside":"globaltest"}[target])]
        keys=["physical","local","wide","joint"]
        annual=t.groupby("STATION")[keys].mean().join(ref.set_index("STATION")[["events","known"]],how="inner",validate="one_to_one")
        annual["rate"]=annual.events/annual.known
        assert len(annual)>0
        r[str(step)]=[len(annual)]+[float(100*np.sqrt(np.mean((annual[k]-annual.rate)**2))) for k in keys]
        if step==3:
            err=(annual.wide-annual.rate)**2
            top=err.idxmax()
            r["annual_peak"]=[top,float(err.max()/err.sum()),*annual.loc[top,["rate","local","wide","joint"]].tolist()]
            r["annual_without"]=[float(100*np.sqrt(np.mean((annual[k]-annual.rate).drop(top)**2))) for k in keys]
        annual.to_csv(root/f"annual{step}.csv")
    t[["STATION","slot","day","transfer_block","fog","physical","local_cnn","wide_cnn","local","wide","joint","surface_t_K","surface_depression_K","wind10_ms","ELEVATION"]].to_csv(root/"scores.csv.gz",index=False)
    print("RESULT",target,json.dumps(r,separators=(",",":"),allow_nan=False))
    (root/"metrics.json").write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main(*sys.argv[1:])
