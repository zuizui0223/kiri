"""Conditional analysis of fixed Kiri wind predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

KEY = ["STATION","slot"]
MODELS = ["tab","north","wind","shuffle","physics_calibrated","align","gate"]
PAIRS = [('tab','north')]


def read(path):
    d = pd.read_csv(path,dtype={"STATION":str},float_precision="round_trip")
    d["slot"] = pd.to_datetime(d.slot,utc=True)
    if d.duplicated(KEY).any():
        raise ValueError("duplicate keys")
    return d


from scripts.fog_conditions import prepare

def bootstrap(d, masks, key):
    idx = pd.factorize(d[key],sort=True)[0]
    n = idx.max()+1
    if n<2:
        return None
    rng = np.random.default_rng(242)
    weights = rng.multinomial(n,np.full(n,1/n),size=2000)
    gain = np.column_stack([(d[x]-d.fog)**2-(d[y]-d.fog)**2 for x,y in PAIRS])
    sums = []
    for m in masks:
        mat = np.zeros((n,len(PAIRS)+1))
        np.add.at(mat,idx[m],np.column_stack([np.ones(m.sum()),gain[m]]))
        b = weights@mat
        with np.errstate(invalid="ignore",divide="ignore"):
            sums.append(b[:,1:]/b[:,:1])
    v = sums[0] if len(sums)==1 else sums[0]-sums[1]
    v = v[np.isfinite(v).all(axis=1)]
    return [len(v),np.quantile(v,[.025,.975],axis=0).T.tolist()] if len(v)>0 else None


def audit(d):
    p = d[d.fog==1]
    ans = dict(n=len(d),fog=len(p),sites=d.STATION.nunique(),pos_sites=p.STATION.nunique(),
               pos_days=p.day.nunique(),blocks=d.transfer_block.nunique(),
               supported=len(p)>=30 and len(d)-len(p)>=30 and p.STATION.nunique()>=5 and p.day.nunique()>=5)
    sq = d[MODELS].sub(d.fog,axis=0)**2
    ans["brier"] = sq.mean().tolist()
    ans["sse"] = [sq[d.fog==i].sum().tolist() for i in (0,1)]
    np.testing.assert_allclose(np.sum(ans["sse"],axis=0)/len(d),ans["brier"])
    ans["gain"] = [float((sq[x]-sq[y]).mean()) for x,y in PAIRS]
    for k in ("transfer_block","day"):
        ans[k] = bootstrap(d,[np.ones(len(d),bool)],k)
    return ans


def main():
    out = Path("audit")
    out.mkdir(exist_ok=True)
    a = prepare()
    result = {}
    for panel,q in a.groupby("panel"):
        if not panel.startswith("night"):
            continue
        for tag,d in [("all",q),("lt1500",q[q.ELEVATION<1500])]:
            for cut in [.85,.90,.95]:
                mask = (d.surface_rh_water>=cut).to_numpy()
                h = d[mask]
                l = d[~mask]
                u,r = audit(h),audit(l)
                diff = (h.tab-h.fog)**2-(h.north-h.fog)**2
                obj = dict(humid=u,dry=r,interaction=u["gain"][0]-r["gain"][0])
                for key in ("transfer_block","day","STATION"):
                    g = diff.groupby(h[key]).agg(["sum","size","mean"])
                    loo = (diff.sum()-g["sum"])/(len(h)-g["size"])
                    obj[key] = dict(contrast=bootstrap(d,[mask,~mask],key),
                                    equal=float(g["mean"].mean()),n=len(g),
                                    positive=int((g["mean"]>0).sum()),
                                    loo=[float(loo.min()),float(loo.max())])
                for i in [0,1]:
                    sub = h[h.fog==i]
                    gain = diff[sub.index]
                    g = gain.groupby(sub.STATION).mean()
                    obj[str(i)] = dict(n=len(g),mean=float(gain.mean()),site_mean=float(g.mean()),
                                       positive=int((g>0).sum()),ci=bootstrap(sub,[np.ones(len(sub),bool)],"transfer_block"))
                name = f"{panel}/{tag}/{cut}"
                result[name] = obj
                print("CHECK",name,json.dumps(obj,allow_nan=False,separators=(",",":")))
    (out/"humidity.json").write_text(json.dumps(result,allow_nan=False))

if __name__=="__main__":
    main()
