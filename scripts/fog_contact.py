"""Paired conditional diagnostics on previously inspected fog panels."""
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
from scripts.fog_wind import assemble,wide_windows,make_images,ScaleNet,FS,calibrator,apply_cal,enough,counts

MET = ["surface_t_K","surface_depression_K","wind10_ms","solar_hour_sin",
       "solar_hour_cos","stability_proxy_K","era5_lowest_rh_water","era5_lowest_cloud_fraction"]
RH = "surface_rh_water"
KEY = ["STATION","slot"]


from scripts.physics_ml_residual import monotone_prior,prior_margin,PROXY
from scripts.fog_cnn import Fusion


def overlap(images,v):
    h = torch.tensor(v[:,1,:],dtype=torch.float32)
    c = torch.tensor(v[:,2,:],dtype=torch.float32)
    assert (h[:,:-1]>h[:,1:]).all() and c.min()>=-1e-5 and c.max()<=1.00001
    out = torch.empty_like(images)
    for i in range(0,len(v),128):
        k = slice(i,i+128)
        # Maximum cloud fraction weighted by distance from local surface +2m
        dist = (50*images[k].sinh()+2).unsqueeze(1)-h[k,:,None,None,None]
        out[k] = (dist.div_(100).square_().mul_(-.5).exp_()*c[k,:,None,None,None]).amax(1)
    ref = (c*torch.exp(-.5*((h-2)/100)**2)).amax(1)
    torch.testing.assert_close(out[:,:,16,16],ref[:,None].expand(-1,3),atol=.0001,rtol=.0001)
    return out


def fit(tr,ca,te,z,v):
    frames = pd.concat([tr,ca,te])
    prior = monotone_prior(tr[PROXY],tr.fog)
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
    cloud = overlap(images,v[frames.index])
    center = cloud[:,:,16:17,16:17].expand_as(cloud)
    for mode in ("weather","joint","center","contact","direct"):
        scores = []
        for seed in (17,39,71):
            torch.manual_seed(seed)
            net = Fusion(x.shape[1])
            net.land[0] = nn.Conv2d(6,4,5,stride=3)
            opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
            def f(ix):
                extra = (cloud[ix] if mode in ("contact","direct") else
                         center[ix] if mode=="center" else torch.zeros_like(images[ix]))
                on = mode!="weather"
                base = float(logit(tr.fog.mean())) if mode=="direct" else offset[ix]
                return base+net(x[ix],col[ix],torch.cat([images[ix],extra],1),on,on)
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
        print("fit",mode,cal.coef_,flush=True)
    return pred


def weights(d,key):
    idx = pd.factorize(d[key],sort=True)[0]
    n = idx.max()+1
    return idx,np.random.default_rng(243).multinomial(n,np.full(n,1/n),size=2000)


def interval(x):
    v = x[np.isfinite(x)]
    return [len(v),*np.quantile(v,[.025,.975]).tolist()] if len(v) else None


def evaluate(d):
    result = dict(**counts(d),metrics={},gains={})
    for key in ["weather","joint","center","contact","direct","physical","north"]:
        err = (d[key]-d.fog)**2
        site = (d[key]-d.fog).groupby(d.STATION).mean()
        result["metrics"][key] = dict(brier=float(err.mean()),rmse=float(np.sqrt((site**2).mean())),
             auc=float(roc_auc_score(d.fog,d[key])),ap=float(average_precision_score(d.fog,d[key])),
             pos=float(err[d.fog==1].mean()),neg=float(err[d.fog==0].mean()))
    for key in ["weather","joint","center","direct","physical","north"]:
        diff = ((d[key]-d.fog)**2-(d.contact-d.fog)**2).to_numpy()
        a = {"gain":float(diff.mean())}
        for k in ["transfer_block","day"]:
            ids,draws = weights(d,k)
            a[k] = interval((draws@np.bincount(ids,weights=diff))/(draws@np.bincount(ids)))
        result["gains"][key] = a
    return result


def main(regime):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path("results/contact")
    out.mkdir(exist_ok=True,parents=True)
    d,v,_ = assemble()
    z = wide_windows(d)
    p = d[d.dsm_ok & d.nominal_illumination.eq(regime)]
    src = p[p.panel=="source"]
    tr,ca = src[src.split=="train"],src[src.split=="cal"]
    te = p[p.panel!="source"].copy()
    assert enough(tr,30) and enough(ca,15)
    assert not set(te.STATION)&set(src.STATION) and not set(tr.day)&set(ca.day)
    prev = pd.read_csv("archive/joined.csv.gz",dtype={"STATION":str},float_precision="round_trip")
    prev.slot = pd.to_datetime(prev.slot,utc=True)
    prev = prev[prev.panel.str.startswith(regime+"/")]
    assert len(te)==len(prev)
    assert np.isfinite(p[MET+[RH]].to_numpy()).all()
    pred = fit(tr,ca,te,z,v)
    te = te.assign(**pred)
    t = te[KEY+["day","transfer_block","panel","ELEVATION","fog",RH]+list(pred)].merge(
        prev[KEY+["fog","tab","north","physics_calibrated",RH]],on=KEY,validate="one_to_one",suffixes=("","_old"))
    assert len(t)==len(te) and t.fog.eq(t.fog_old).all()
    np.testing.assert_allclose(t[RH],t[RH+"_old"])
    t.to_csv(out/"predictions.csv.gz",index=False)
    a = pd.read_csv(out/"predictions.csv.gz",dtype={"STATION":str},float_precision="round_trip")
    assert a.equals(a.drop_duplicates(KEY))
    for k in pred:
        assert a[k].between(0,1).all()
        np.testing.assert_array_equal(a[k],t[k])
    np.testing.assert_allclose(a.physical,a.physics_calibrated,atol=1e-6)
    results = {}
    for panel,q in a.groupby("panel"):
        for tag,g in [("all",q),("lt1500",q[q.ELEVATION<1500])]:
            results[panel+"/"+tag] = evaluate(g)
    (out/"report.json").write_text(json.dumps(results,allow_nan=False,indent=2))
    for k,r in results.items():
        print("CONTACT",k,json.dumps(r,allow_nan=False,separators=(",",":")))


if __name__=="__main__":
    main(sys.argv[1])
