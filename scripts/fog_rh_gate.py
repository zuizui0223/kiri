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


def fit(tr,ca,te,z):
    frames = pd.concat([tr,ca,te])
    met = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500)).fit(tr[MET],tr.fog)
    c = calibrator(met.decision_function(ca[MET]),ca.fog)
    pred = {"risk":apply_cal(c,met.decision_function(te[MET]))}
    features = list(dict.fromkeys(FS+[RH]))
    pp = make_pipeline(SimpleImputer(strategy="median",add_indicator=True,
                                    keep_empty_features=True),StandardScaler()).fit(tr[features])
    x = torch.tensor(pp.transform(frames[features]).clip(-8,8),dtype=torch.float32)
    y = torch.tensor(tr.fog.to_numpy(float),dtype=torch.float32)
    rh = torch.tensor((frames[RH].to_numpy()-.90)/.10,dtype=torch.float32)
    images = make_images(frames,z,"north")
    intercept = float(logit(tr.fog.mean()))
    curves = {}
    for mode in ("fixed","constant","adaptive"):
        scores,params = [],[]
        for seed in (17,39,71):
            torch.manual_seed(seed)
            net = ScaleNet(x.shape[1])
            coef = nn.Parameter(torch.zeros(2))
            opt = torch.optim.AdamW([*net.parameters(),coef],lr=.002,weight_decay=.01)
            def f(ix):
                g = 2*torch.sigmoid(coef[0]*(mode!="fixed")+coef[1]*rh[ix]*(mode=="adaptive"))
                embedding = net.land(images[ix])*g[:,None]
                return intercept+net.head(torch.cat([net.tab(x[ix]),embedding],1)).flatten()
            for epoch in range(25):
                for ix in torch.randperm(len(tr)).split(256):
                    opt.zero_grad()
                    loss = nn.functional.binary_cross_entropy_with_logits(f(ix),y[ix])
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                scores.append(torch.cat([f(ix) for ix in torch.arange(len(tr),len(x)).split(512)]).numpy())
                params.append(coef.tolist())
        mean = np.mean(scores,axis=0)
        cal = calibrator(mean[:len(ca)],ca.fog)
        pred[mode] = apply_cal(cal,mean[len(ca):]).astype(float)
        curves[mode] = params
        print("FITTED",mode,params,flush=True)
    return pred,curves


def weights(d,key):
    idx = pd.factorize(d[key],sort=True)[0]
    n = idx.max()+1
    return idx,np.random.default_rng(243).multinomial(n,np.full(n,1/n),size=2000)


def interval(x):
    v = x[np.isfinite(x)]
    return [len(v),*np.quantile(v,[.025,.975]).tolist()] if len(v) else None


def match(d,score,width):
    p = d[score].to_numpy()
    h = (d[RH]>=.9).to_numpy().astype(int)
    b = np.unique(np.floor(logit(p.clip(1e-8,1-1e-8))/width),return_inverse=True)[1].ravel()
    m = b.max()+1
    cell = b*2+h
    n = np.bincount(cell,minlength=2*m).reshape(m,2)
    mass = n.min(axis=1)
    if not mass.sum():
        return {"mass":0}
    w = mass[b]/n[b,h]
    gain = ((d.tab-d.fog)**2-(d.north-d.fog)**2).to_numpy()
    result = {"mass":int(mass.sum()),"supported":True}
    for flag,group in enumerate(["low","high"]):
        ix = (w>0)&(h==flag)
        sub = d.iloc[ix]
        avg = lambda x:float(np.average(x[ix],weights=w[ix]))
        result[group] = dict(**counts(sub),ess=float(w[ix].sum()**2/(w[ix]@w[ix])),
                             predicted=avg(p),observed=avg(d.fog.to_numpy()),gain=avg(gain))
        result["supported"] &= bool(enough(sub,30))
    result["delta"] = result["high"]["gain"]-result["low"]["gain"]
    for key in ("transfer_block","day"):
        idx,draws = weights(d,key)
        mat = np.zeros((draws.shape[1],2*m,2))
        np.add.at(mat,(idx,cell),np.column_stack([np.ones(len(d)),gain]))
        values = []
        for draw in np.array_split(draws,10):
            t = (draw@mat.reshape(len(mat),-1)).reshape(len(draw),m,2,2)
            count = t[:,:,:,0]
            means = t[:,:,:,1]/np.maximum(count,1)
            overlap = count.min(axis=2)
            with np.errstate(invalid="ignore"):
                values.extend(((means[:,:,1]-means[:,:,0])*overlap).sum(1)/overlap.sum(1))
        result[key] = interval(np.array(values))
    return result

def evaluate(d):
    result = dict(**counts(d),metrics={},gains={})
    for key in ["fixed","constant","adaptive","north","physics_calibrated","risk","tab"]:
        err = (d[key]-d.fog)**2
        site = (d[key]-d.fog).groupby(d.STATION).mean()
        result["metrics"][key] = dict(brier=float(err.mean()),rmse=float(np.sqrt((site**2).mean())),
             auc=float(roc_auc_score(d.fog,d[key])),ap=float(average_precision_score(d.fog,d[key])),
             pos=float(err[d.fog==1].mean()),neg=float(err[d.fog==0].mean()))
    for key in ["fixed","constant","physics_calibrated"]:
        diff = ((d[key]-d.fog)**2-(d.adaptive-d.fog)**2).to_numpy()
        a = {"gain":float(diff.mean())}
        for k in ["transfer_block","day"]:
            ids,draws = weights(d,k)
            a[k] = interval((draws@np.bincount(ids,weights=diff))/(draws@np.bincount(ids)))
        result["gains"][key] = a
    return result


def main(regime):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path("results/rh")
    out.mkdir(exist_ok=True,parents=True)
    d,_,_ = assemble()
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
    pred,curves = fit(tr,ca,te,z)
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
    results = dict(curves=curves,train=counts(tr),cal=counts(ca))
    for panel,q in a.groupby("panel"):
        for tag,g in [("all",q),("lt1500",q[q.ELEVATION<1500])]:
            r = dict(matches={},overall=evaluate(g),humid=evaluate(g[g[RH]>=.9]))
            for k,width in [("risk",.1),("risk",.05),("risk",.2),("tab",.1)]:
                r["matches"][k+str(width)] = match(g,k,width)
            results[panel+"/"+tag] = r
    (out/"report.json").write_text(json.dumps(results,allow_nan=False,indent=2))
    print("GATES",json.dumps(results,allow_nan=False,separators=(",",":")))


if __name__=="__main__":
    main(sys.argv[1])
