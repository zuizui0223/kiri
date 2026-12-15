"""Conditional analysis of fixed Kiri wind predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

KEY = ["STATION","slot"]
MODELS = ["tab","north","wind","shuffle","physics_calibrated","align","gate"]
PAIRS = [("north","wind"),("shuffle","wind"),("tab","north"),
         ("physics_calibrated","north"),("north","align"),("physics_calibrated","gate"),
         ("north","gate")]


def read(path):
    d = pd.read_csv(path,dtype={"STATION":str},float_precision="round_trip")
    d["slot"] = pd.to_datetime(d.slot,utc=True)
    if d.duplicated(KEY).any():
        raise ValueError("duplicate keys")
    return d


def gradient(z):
    axis = np.arange(-16,17)*90.
    x,y = np.meshgrid(axis,-axis)
    a = z[32:65,32:65]
    mask = np.isfinite(a)&(x*x+y*y<=1440**2)
    if mask.sum()<700:
        return np.nan,np.nan
    mat = np.column_stack([x[mask],y[mask],np.ones(mask.sum())])
    return np.linalg.lstsq(mat,a[mask],rcond=None)[0][:2]


def prepare():
    y,x = np.mgrid[48:-49:-1,-48:49]
    np.testing.assert_allclose(gradient(90*(.02*x-.03*y)),[.02,-.03],atol=1e-10)
    slopes = {}
    for i in range(4):
        with np.load(f"wide/wide{i}.npz") as t:
            for s,z in zip(t["station"],t["values"]):
                if s in slopes:
                    raise ValueError("duplicate terrain")
                slopes[s] = gradient(z)
    weather = pd.concat([read(f"data/{p}/surface_route_pairs.csv.gz") for p in ("regionaltest","globaltest")])
    cols = ["u10","v10","surface_rh_water","stability_proxy_K"]
    pred = pd.concat([read(f"predictions/fog-wind-{p}/predictions.csv.gz") for p in ("day","night")])
    a = pred.merge(weather[KEY+cols+["fog","ELEVATION"]],on=KEY,validate="one_to_one",suffixes=("","_ref"))
    assert len(a)==len(pred)==40239 and a.fog.eq(a.fog_ref).all()
    np.testing.assert_allclose(a.ELEVATION,a.ELEVATION_ref)
    a["gx"],a["gy"] = np.array([slopes[s] for s in a.STATION]).T
    assert np.isfinite(a[cols+["gx","gy"]]).all().all()
    a["speed"] = np.hypot(a.u10,a.v10)
    a["lift"] = a.u10*a.gx + a.v10*a.gy
    a["weak"] = a.speed<2
    a["stable"] = a.weak & (a.stability_proxy_K>0) & a.panel.str.startswith("night")
    a["humid"] = a.surface_rh_water>=.9
    a["up"] = a.humid & ~a.weak & (a.lift>=.01)
    a["ref"] = a.humid & ~a.weak & (a.lift<=0)
    a["align"] = np.where(a.up,a.wind,a.north)
    a["gate"] = np.where(a.up,a.wind,np.where(a.stable,a.north,a.physics_calibrated))
    assert a[MODELS].apply(lambda x:x.between(0,1)).all().all()
    return a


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
    a = prepare()
    out = Path("audit")
    out.mkdir(exist_ok=True)
    a.to_csv(out/"joined.csv.gz",index=False)
    prev = json.loads(Path("docs/evidence/fog_wind.json").read_text())
    results = {}
    for panel,q in a.groupby("panel"):
        original = next(x for x in prev if x["group"]==panel+"/all")
        for m in MODELS[:5]:
            np.testing.assert_allclose(((q[m]-q.fog)**2).mean(),original["metrics"][m]["brier"],atol=1e-13)
        for label,d in [("all",q),("lt1500",q[q.ELEVATION<1500])]:
            name = panel+"/"+label
            data = {}
            for k,t in [("total",d),("up",d[d.up]),("ref",d[d.ref]),("weak",d[d.weak]),
                        ("stable",d[d.stable]),("damp_stable",d[d.stable&d.humid]),
                        ("strong",d[d.speed>=5]),("humid",d[d.humid]),("other",d[~(d.stable|d.up)])]:
                if len(t):
                    data[k] = audit(t)
            if "up" in data and "ref" in data:
                u,r = data["up"],data["ref"]
                delta = dict(gain=(np.array(u["gain"])-r["gain"]).tolist(),
                             supported=u["supported"] and r["supported"])
                for key in ("transfer_block","day"):
                    delta[key] = bootstrap(d,[d.up.to_numpy(),d.ref.to_numpy()],key)
                diff = (d.north-d.fog)**2-(d.wind-d.fog)**2
                matched = (diff[d.up].groupby(d.STATION).mean()-diff[d.ref].groupby(d.STATION).mean()).dropna()
                delta["matched"] = [len(matched),float(matched.mean()) if len(matched) else None,int((matched>0).sum())]
                data["interaction"] = delta
            results[name] = data
            for k,row in data.items():
                print("DETAIL",name,k,json.dumps(row,allow_nan=False,separators=(",",":")))
    (out/"conditions.json").write_text(json.dumps(dict(models=MODELS,pairs=PAIRS,results=results),allow_nan=False))
    print("REPLAY",len(a),len(results))


if __name__=="__main__":
    main()
