"""Retrospective V0.48 station fog comparison. Run with python -m scripts.fog_mlp."""
import argparse
import json
import pathlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.special import logit
from scripts.physics_ml_residual import (
    load, combine, heldout, outside, prepare, supported, enough, counts,
    extra_support, fit_all, predict_all, prior_margin, calibrator, apply_cal, FS
)


def neural(tr, ca, tests, prior, offset):
    transform = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                            keep_empty_features=True), StandardScaler())
    transform.fit(tr[FS])
    frames = [tr, ca] + tests
    x = [torch.tensor(transform.transform(d[FS]).clip(-8, 8), dtype=torch.float32)
         for d in frames]
    y = torch.tensor(tr.fog.to_numpy(float), dtype=torch.float32)
    intercept = logit(float(tr.fog.mean()))
    margins = [torch.tensor(prior_margin(d, prior), dtype=torch.float32)
               if offset else torch.full((len(d),), float(intercept)) for d in frames]
    scores = []
    for seed in (17, 39, 71):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x[0].shape[1], 32), nn.ReLU(),
                            nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
        for epoch in range(25):
            for ix in torch.randperm(len(tr)).split(256):
                opt.zero_grad()
                z = margins[0][ix] + net(x[0][ix]).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(z, y[ix])
                loss.backward()
                opt.step()
        with torch.no_grad():
            scores.append(np.concatenate([(m + net(v).flatten()).numpy()
                                          for m, v in zip(margins[1:], x[1:])]))
    mean = np.mean(scores, axis=0)
    cal = calibrator(mean[:len(ca)], ca.fog)
    return np.split(apply_cal(cal, mean[len(ca):]), np.cumsum([len(t) for t in tests])[:-1])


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
    result["gain"] = {}
    for ref, candidate in [("xgb_offset", "mlp_offset"), ("xgb", "mlp"),
                           ("mlp", "mlp_offset"), ("hgb", "mlp_offset")]:
        gain = (d[ref]-d.fog)**2 - (d[candidate]-d.fog)**2
        tab = gain.groupby(d.transfer_block).agg(["sum","size"]).to_numpy()
        rng = np.random.default_rng(823)
        vals = np.vstack([tab[rng.integers(len(tab), size=(50,len(tab)))].sum(axis=1)
                          for _ in range(40)])
        ci = np.quantile(vals[:,0]/vals[:,1], [.025,.975]).tolist() if len(tab)>1 else None
        result["gain"][ref+"-"+candidate] = [float(gain.mean()), ci, len(tab)]
    print("PILOT", json.dumps(result, allow_nan=False), flush=True)
    return result


def run(regional,globaltrain,trainplan,regionaltest,globaltest,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a,g,b,c=[load(p,y) for p,y in [(regional,2024),(globaltrain,2024),(regionaltest,2020),(globaltest,2023)]]
    plan=json.loads(pathlib.Path(trainplan).read_text())
    if plan["year"]!=2024:raise ValueError("wrong training plan")
    forbidden={str(x["id"]) for x in plan["sites"]}
    if not set(a.STATION)<=forbidden:raise ValueError("regional training station outside plan")
    g=g[~g.STATION.isin(forbidden)].copy()
    a,g,combined,changed=combine(a,g)
    ids=forbidden|set(combined.STATION)
    if set(b.STATION)&ids or not b.block.map(heldout).all():raise ValueError("regional test leakage")
    c=c[outside(c)&~c.STATION.isin(ids)].copy()
    if set(c.STATION)&ids:raise ValueError("external test leakage")
    a,g,combined,b,c=[prepare(z) for z in (a,g,combined,b,c)]
    results, rows = [], []
    for regime in ("day", "night"):
        def subset(d):
            return supported(d[d.nominal_illumination.eq(regime)])
        aa, gg = subset(a), subset(g)
        tests = [subset(b), subset(c)]
        for scope, panel in [("regional", aa), ("augmented", subset(combined))]:
            tr, ca = panel[panel.split.eq("train")], panel[panel.split.eq("cal")]
            if not enough(tr,30) or not enough(ca,15):
                print("SKIP training", regime, scope, counts(tr), counts(ca))
                continue
            if scope=="augmented" and not all(extra_support(gg[gg.split.eq(k)]) for k in ("train","cal")):
                print("SKIP additional support", regime, [counts(gg[gg.split.eq(k)]) for k in ("train","cal")])
                continue
            print("TRAIN", regime, scope, counts(tr), counts(ca), flush=True)
            bundle = fit_all(tr,ca)
            plain = neural(tr,ca,tests,bundle["prior"],False)
            hybrid = neural(tr,ca,tests,bundle["prior"],True)
            for i, (parent, te) in enumerate(zip([b,c],tests)):
                if len(te)<.8*parent.nominal_illumination.eq(regime).sum() or not enough(te,30):
                    print("SKIP test", regime, scope, i, counts(te))
                    continue
                predictions = predict_all(bundle,te)
                predictions.update(mlp=plain[i], mlp_offset=hybrid[i])
                name = f"{regime}/{scope}/{[2020,2023][i]}"
                d = te[["STATION","slot","day","fog","ELEVATION","transfer_block"]].copy()
                d = d.assign(**predictions, panel=name)
                d["unseen_block"] = ~d.transfer_block.isin(panel.transfer_block)
                rows.append(d)
                fresh = d.unseen_block
                for group, frame in [("all",d),("ge500",d[d.ELEVATION>=500]),
                                     ("ge1500",d[d.ELEVATION>=1500]),("unseen_block",d[fresh])]:
                    if len(frame):
                        results.append(evaluate(frame, name+"/"+group, predictions))
    pd.concat(rows).to_csv(out/"predictions.csv.gz",index=False)
    replay = pd.read_csv(out/"predictions.csv.gz", dtype={"STATION": str}, float_precision="round_trip")
    if replay.duplicated(["panel", "STATION", "slot"]).any():
        raise ValueError("duplicate predictions")
    for r in results:
        key, sub = r["group"].rsplit("/",1)
        t = replay[replay.panel==key]
        if sub.startswith("ge"):
            t = t[t.ELEVATION>=int(sub[2:])]
        if sub=="unseen_block":
            t = t[t.unseen_block]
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
    parser = argparse.ArgumentParser()
    for key in ["regional","globaltrain","trainplan","regionaltest","globaltest","out"]:
        parser.add_argument("--"+key,required=True)
    run(**vars(parser.parse_args()))
