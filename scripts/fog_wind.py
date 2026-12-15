"""Kiri paired test of upwind alignment and terrain extent."""
import sys
from scripts.fog_cnn import assemble
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from scipy.special import logit
from scripts.physics_ml_residual import (load, combine, heldout, outside, prepare,
    supported, enough, counts, fit_all, predict_all, calibrator, apply_cal, FS)
from scripts.fog_mlp import neural
from sklearn.metrics import roc_auc_score, average_precision_score


def wide_windows(d):
    parts = [np.load(f"wide/wide{i}.npz") for i in range(4)]
    ids = pd.Index(np.concatenate([p["station"] for p in parts]))
    z = np.concatenate([p["values"] for p in parts])
    old = np.load("tensor/terrain.npz")
    order = ids.get_indexer(old["station"])
    if (order<0).any() or len(order)!=len(z):
        raise ValueError("wide keys")
    z = z[order]
    center = z[:,32:65,32:65]
    valid = np.isfinite(center)&np.isfinite(old["values"])
    np.testing.assert_allclose(center[valid],old["values"][valid],atol=.001)
    ok = (np.isfinite(z).mean(axis=(1,2))>=.95)&np.isfinite(z[:,48,48])
    ok &= np.isfinite(center).mean(axis=(1,2))>=.95
    d["dsm_ok"] &= ok[d.tid.to_numpy()]
    print("WIDE",len(z),np.isfinite(z).mean(),valid.sum(),ok.sum(),flush=True)
    return torch.from_numpy(np.nan_to_num(z-z[:,48:49,48:49]))


def grids(angle):
    # Output x right and y down. Clockwise rotation in the image plane.
    t = torch.linspace(-1,1,33)
    y,x = torch.meshgrid(t,t,indexing="ij")
    s,c = torch.sin(angle)[:,None,None],torch.cos(angle)[:,None,None]
    return torch.stack([c*x-s*y,s*x+c*y],dim=-1)


def angles(u,v):
    speed = np.hypot(u,v)
    if not np.isfinite(speed).all():
        raise ValueError("missing wind")
    return np.where(speed<.5,0.,np.arctan2(-u,-v)),speed>=.5


def check_geometry():
    a,_ = angles(np.array([0.,-1.,0.,1.,.1]),np.array([-1.,0.,1.,0.,.1]))
    g = grids(torch.tensor(a,dtype=torch.float32))
    np.testing.assert_allclose(g[:,0,16].numpy(),[[0,-1],[1,0],[0,1],[-1,0],[0,-1]],atol=1e-6)
    np.testing.assert_allclose(g[:,16,16].numpy(),0.,atol=1e-6)
    assert float(grids(torch.tensor([np.pi/4])).abs().max())*32<48


def make_images(frames,z,mode):
    a,active = angles(frames.u10.to_numpy(),frames.v10.to_numpy())
    if mode=="north":
        a[:] = 0
    elif mode=="shuffle":
        rng = np.random.default_rng(410)
        for ix in frames.groupby(["STATION","role"],sort=True).indices.values():
            ix = ix[active[ix]]
            a[ix] = rng.permutation(a[ix])
    print("ROTATION",mode,len(a),int(active.sum()),flush=True)
    ans = torch.empty(len(a),3,33,33)
    for j in range(0,len(a),256):
        sl = slice(j,j+256)
        g = grids(torch.tensor(a[sl],dtype=torch.float32))
        src = z[torch.tensor(frames.tid.to_numpy()[sl],dtype=torch.long),None]
        for k,radius in enumerate([4,16,32]):
            patch = nn.functional.grid_sample(src,g*(radius/48),mode="bilinear",align_corners=True)
            ans[sl,k] = torch.asinh(patch[:,0]/50)
    if not torch.isfinite(ans).all() or ans[:,:,16,16].abs().max()>.001:
        raise ValueError("rotated centers")
    return ans


class ScaleNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.tab = nn.Sequential(nn.Linear(n,32),nn.ReLU())
        self.land = nn.Sequential(nn.Conv2d(3,4,5,stride=3),nn.ReLU(),
            nn.Conv2d(4,3,3,stride=2),nn.ReLU(),nn.AvgPool2d(2),nn.Flatten())
        self.head = nn.Sequential(nn.Linear(44,16),nn.ReLU(),nn.Linear(16,1))

    def forward(self,x,z):
        land = self.land(z) if z is not None else x.new_zeros(len(x),12)
        return self.head(torch.cat([self.tab(x),land],1)).flatten()


def train(tr,ca,te,z):
    frames = pd.concat([tr.assign(role="train"),ca.assign(role="cal"),te.assign(role=te.panel)])
    transform = make_pipeline(SimpleImputer(strategy="median",add_indicator=True,
                                           keep_empty_features=True),StandardScaler())
    transform.fit(tr[FS])
    x = torch.tensor(transform.transform(frames[FS]).clip(-8,8),dtype=torch.float32)
    y = torch.tensor(tr.fog.to_numpy(float),dtype=torch.float32)
    intercept = float(logit(tr.fog.mean()))
    predictions = {}
    cases = [("north",["tab","n9","n33","n65","north"]),
             ("wind",["w9","w33","w65","wind"]),("shuffle",["shuffle"])]
    for mode,names in cases:
        images = make_images(frames,z,mode)
        for name in names:
            k = {"9":0,"33":1,"65":2}.get(name[1:])
            def f(ix):
                data = None if name=="tab" else images[ix]
                if k is not None:
                    data = data[:,k:k+1].expand(-1,3,-1,-1)
                return intercept+model(x[ix],data)
            logits = []
            for seed in (17,39,71):
                torch.manual_seed(seed)
                model = ScaleNet(x.shape[1])
                opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
                for epoch in range(25):
                    for ix in torch.randperm(len(tr)).split(256):
                        opt.zero_grad()
                        loss = nn.functional.binary_cross_entropy_with_logits(f(ix),y[ix])
                        loss.backward()
                        opt.step()
                with torch.no_grad():
                    logits.append(torch.cat([f(ix) for ix in torch.arange(len(tr),len(x)).split(512)]).numpy())
            mean = np.mean(logits,axis=0)
            cal = calibrator(mean[:len(ca)],ca.fog)
            predictions[name] = apply_cal(cal,mean[len(ca):])
            print("fit",name,cal.coef_.item(),flush=True)
    
        del images
    return predictions


def evaluate(d, label, models):
    if not len(d):
        return
    result = dict(group=label, **counts(d), supported=bool(enough(d, 30)), metrics={})
    for name in models:
        p = d[name]
        site = d.groupby("STATION")[[name, "fog"]].mean()
        monthly = d.groupby(["STATION", d.slot.dt.month.rename("month")])[[name, "fog"]].mean()
        result["metrics"][name] = dict(
            auc=float(roc_auc_score(d.fog, p)) if d.fog.nunique()==2 else None,
            ap=float(average_precision_score(d.fog, p)) if d.fog.sum() else None,
            brier=float(((p-d.fog)**2).mean()), bias=float((p-d.fog).mean()),
            site_rmse=float(np.sqrt(((site[name]-site.fog)**2).mean())),
            sampled_site_month_mae=float((monthly[name]-monthly.fog).abs().mean()))
    result["class_errors"] = {}
    for k in models:
        result["class_errors"][k] = [float(((d.loc[d.fog==y,k]-y)**2).sum()) for y in (0,1)]
        np.testing.assert_allclose(sum(result["class_errors"][k])/len(d),result["metrics"][k]["brier"])
    result["gain"] = {}
    for ref, candidate in [("north","wind"),("shuffle","wind"),("n33","north"),("w33","wind"),
                           ("n9","w9"),("n33","w33"),("n65","w65"),("tab","wind"),
                           ("physics_calibrated","wind"),("mlp","wind"),("n33","wind")]:
        gain = (d[ref]-d.fog)**2 - (d[candidate]-d.fog)**2
        tab = gain.groupby(d.transfer_block).agg(["sum","size"]).to_numpy()
        rng = np.random.default_rng(823)
        vals = np.vstack([tab[rng.integers(len(tab), size=(50,len(tab)))].sum(axis=1)
                          for _ in range(40)])
        ci = np.quantile(vals[:,0]/vals[:,1], [.025,.975]).tolist() if len(tab)>1 else None
        result["gain"][ref+"-"+candidate] = [float(gain.mean()), ci, len(tab)]
    print("WIND", json.dumps(result, allow_nan=False,separators=(",",":")), flush=True)
    return result



def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path("results/wind")
    out.mkdir(exist_ok=True,parents=True)
    d,v,patches = assemble()
    check_geometry()
    z = wide_windows(d)
    rows,results = [],[]
    for regime in [sys.argv[1]]:
        p = d[d.nominal_illumination.eq(regime)]
        for k,sub in p.groupby("panel"):
            print("COVER",regime,k,counts(sub),counts(sub[sub.dsm_ok]),flush=True)
        p = p[p.dsm_ok]
        source = p[p.panel.eq("source")]
        tr,ca = source[source.split.eq("train")],source[source.split.eq("cal")]
        te = p[~p.panel.eq("source")].copy()
        if set(te.STATION)&set(source.STATION) or set(tr.day)&set(ca.day):
            raise ValueError("leakage")
        print("FIT",regime,counts(tr),counts(ca),flush=True)
        if not enough(tr,30) or not enough(ca,15):
            raise ValueError("fit support")
        base = fit_all(tr,ca)
        pred = {"physics_calibrated":predict_all(base,te)["physics_calibrated"]}
        pred["mlp"] = neural(tr,ca,[te],base["prior"],False)[0]
        pred.update(train(tr,ca,te,z))
        # Use float64 throughout evaluation, including per-class sums and CSV replay.
        te = te.assign(**{k:np.asarray(vv,dtype=np.float64) for k,vv in pred.items()})
        for key,frame in te.groupby("panel"):
            if len(frame)<.8*len(d[d.panel.eq(key)&d.nominal_illumination.eq(regime)]) or not enough(frame,30):
                raise ValueError("test support")
            name = regime+"/"+key
            t = frame[["STATION","slot","day","fog","ELEVATION","transfer_block"]+list(pred)].assign(panel=name)
            rows.append(t)
            for group,sub in [("all",t),("ge500",t[t.ELEVATION>=500]),("ge1500",t[t.ELEVATION>=1500]),
                              ("lt1500",t[t.ELEVATION<1500]),("unseen",t[~t.transfer_block.isin(source.transfer_block)])]:
                if len(sub):
                    results.append(evaluate(sub,name+"/"+group,pred))
    pd.concat(rows).to_csv(out/"predictions.csv.gz",index=False)
    replay = pd.read_csv(out/"predictions.csv.gz", dtype={"STATION": str}, float_precision="round_trip")
    if replay.duplicated(["panel", "STATION", "slot"]).any():
        raise ValueError("duplicate predictions")
    for r in results:
        key, sub = r["group"].rsplit("/",1)
        t = replay[replay.panel==key]
        if sub.startswith("ge"):
            t = t[t.ELEVATION>=int(sub[2:])]
        if sub=="lt1500":
            t = t[t.ELEVATION<1500]
        if sub=="unseen":
            src = d[d.panel.eq("source")&d.dsm_ok&d.nominal_illumination.eq(key.split("/")[0])]
            t = t[~t.transfer_block.isin(src.transfer_block)]
        if counts(t) != {k:r[k] for k in counts(t)}:
            raise ValueError("replay support")
        for k, m in r["metrics"].items():
            if not t[k].between(0,1).all():
                raise ValueError("invalid probability")
            np.testing.assert_allclose(np.mean(np.square(t.fog-t[k])),m["brier"],atol=1e-12)
            if m["auc"] is not None:
                p = t.fog.eq(1)
                n = int(p.sum())
                auc = (t[k].rank()[p].sum()-n*(n+1)/2)/(n*(len(t)-n))
                np.testing.assert_allclose(auc, m["auc"], atol=1e-10)
    print("Verified serialized AUC, Brier, counts", len(results))
    (out/"metrics.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    run()
