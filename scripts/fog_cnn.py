"""Paired ablations of vertical and terrain information for station fog."""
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

def assemble():
    a,g,b,c = [load("data/"+p+"/surface_route_pairs.csv.gz",year) for p,year in
               zip(["regional","globaltrain","regionaltest","globaltest"],[2024,2024,2020,2023])]
    plan = json.loads(Path("data/plan/plan.json").read_text())
    forbidden = {str(x["id"]) for x in plan["sites"]}
    if plan["year"]!=2024 or not set(a.STATION)<=forbidden:
        raise ValueError("invalid station plan")
    a,_,combined,_ = combine(a,g[~g.STATION.isin(forbidden)].copy())
    ids = forbidden | set(combined.STATION)
    if set(b.STATION)&ids or not b.block.map(heldout).all():
        raise ValueError("regional leakage")
    c = c[outside(c)&~c.STATION.isin(ids)].copy()
    panels = []
    for name,d in [("source",a),("regional",b),("outside",c)]:
        q = supported(prepare(d)).assign(panel=name)
        if len(q)<.8*len(d):
            raise ValueError("insufficient panel")
        panels.append(q)
    d = pd.concat(panels,ignore_index=True)
    profiles = [np.load(f"tensor/profile{i}.npz") for i in range(8)]
    keys = pd.MultiIndex.from_arrays([np.concatenate([p[k] for p in profiles])
                                      for k in ("station","stamp")])
    idx = keys.get_indexer(pd.MultiIndex.from_arrays([d.STATION,d.slot.dt.strftime("%Y%m%d%H")]))
    if (idx<0).any() or len(set(idx))!=len(idx):
        raise ValueError("profile key mismatch")
    v = np.concatenate([p["values"] for p in profiles])[idx].astype(float)
    np.testing.assert_allclose(v[:,0,-1],d.era5_lowest_temperature_K,atol=.002)
    v[:,0,:] -= v[:,0,-1:].copy()
    if not np.isfinite(v).all() or v.shape!=(len(d),3,18):
        raise ValueError("invalid profile")
    data = np.load("tensor/terrain.npz")
    tid = pd.Index(data["station"]).get_indexer(d.STATION)
    if (tid<0).any():
        raise ValueError("terrain key mismatch")
    z = data["values"]
    ok = np.isfinite(z).mean(axis=(1,2))>=.95
    ok &= np.isfinite(z[:,16,16])
    d["dsm_ok"] = ok[tid]
    relief = np.arcsinh((z-z[:,16:17,16:17])/50)
    patches = torch.tensor(np.nan_to_num(relief)[:,None],dtype=torch.float32)
    d["tid"] = tid
    return d, v, patches

class Fusion(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.tab = nn.Sequential(nn.Linear(n,32),nn.ReLU())
        self.column = nn.Sequential(nn.Conv1d(3,6,3,padding=1),nn.ReLU(),
            nn.Conv1d(6,4,3,padding=1),nn.ReLU(),nn.AvgPool1d(6),nn.Flatten())
        self.land = nn.Sequential(nn.Conv2d(1,4,5,stride=3),nn.ReLU(),
            nn.Conv2d(4,3,3,stride=2),nn.ReLU(),nn.AvgPool2d(2),nn.Flatten())
        self.head = nn.Sequential(nn.Linear(56,16),nn.ReLU(),nn.Linear(16,1))

    def forward(self,x,v,z,vertical,terrain):
        blank = x.new_zeros(len(x),12)
        return self.head(torch.cat([self.tab(x),self.column(v) if vertical else blank,
                                    self.land(z) if terrain else blank],1)).flatten()

def train(tr,ca,te,v,patches):
    frames = pd.concat([tr,ca,te])
    transform = make_pipeline(SimpleImputer(strategy="median",add_indicator=True,
                                           keep_empty_features=True),StandardScaler())
    transform.fit(tr[FS])
    x = torch.tensor(transform.transform(frames[FS]).clip(-8,8),dtype=torch.float32)
    a = v[tr.index]
    col = (v[frames.index]-a.mean(axis=(0,2),keepdims=True))/a.std(axis=(0,2),keepdims=True).clip(1e-5)
    col = torch.tensor(col.clip(-8,8),dtype=torch.float32)
    tid = torch.tensor(frames.tid.to_numpy(),dtype=torch.long)
    y = torch.tensor(tr.fog.to_numpy(float),dtype=torch.float32)
    intercept = float(logit(tr.fog.mean()))
    predictions = {}
    for name,vert,land in [("tab",0,0),("vertical",1,0),("terrain",0,1),("joint",1,1)]:
        logits = []
        for seed in (17,39,71):
            torch.manual_seed(seed)
            model = Fusion(x.shape[1])
            opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
            def f(ix):
                return intercept+model(x[ix],col[ix],patches[tid[ix]],vert,land)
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
    for k in ("tab","joint","vertical","terrain","mlp","physics_calibrated"):
        result["class_errors"][k] = [float(((d.loc[d.fog==y,k]-y)**2).sum()) for y in (0,1)]
        np.testing.assert_allclose(sum(result["class_errors"][k])/len(d),result["metrics"][k]["brier"])
    result["gain"] = {}
    for ref, candidate in [("tab","joint"),("tab","vertical"),("tab","terrain"),
                           ("vertical","joint"),("terrain","joint"),("mlp","joint"),
                           ("physics_calibrated","joint"),("xgb","joint")]:
        gain = (d[ref]-d.fog)**2 - (d[candidate]-d.fog)**2
        tab = gain.groupby(d.transfer_block).agg(["sum","size"]).to_numpy()
        rng = np.random.default_rng(823)
        vals = np.vstack([tab[rng.integers(len(tab), size=(50,len(tab)))].sum(axis=1)
                          for _ in range(40)])
        ci = np.quantile(vals[:,0]/vals[:,1], [.025,.975]).tolist() if len(tab)>1 else None
        result["gain"][ref+"-"+candidate] = [float(gain.mean()), ci, len(tab)]
    print("CNN", json.dumps(result, allow_nan=False,separators=(",",":")), flush=True)
    return result



def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path("results/cnn")
    out.mkdir(exist_ok=True,parents=True)
    d,v,patches = assemble()
    rows,results = [],[]
    for regime in ("day","night"):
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
        pred = predict_all(base,te)
        pred["mlp"] = neural(tr,ca,[te],base["prior"],False)[0]
        pred.update(train(tr,ca,te,v,patches))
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
