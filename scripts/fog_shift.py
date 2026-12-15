"""Check transfer findings on original stack predictions and coarse water proximity."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from global_land_mask import globe


def counts(d):
    return {"n":len(d),"fog":int(d.fog.sum())}


def weights(d,key):
    idx = pd.factorize(d[key],sort=True)[0]
    n = idx.max()+1
    return idx,np.random.default_rng(243).multinomial(n,np.full(n,1/n),size=2000)


def interval(x):
    v = x[np.isfinite(x)]
    return [len(v),*np.quantile(v,[.025,.975]).tolist()] if len(v) else None


def evaluate(d,models):
    result = dict(**counts(d),metrics={},gains={})
    for key in models:
        err = (d[key]-d.fog)**2
        site = (d[key]-d.fog).groupby(d.STATION).mean()
        result["metrics"][key] = dict(brier=float(err.mean()),rmse=float(np.sqrt((site**2).mean())),
             auc=float(roc_auc_score(d.fog,d[key])),ap=float(average_precision_score(d.fog,d[key])),
             pos=float(err[d.fog==1].mean()),neg=float(err[d.fog==0].mean()))
    blocks,draw = weights(d,"transfer_block")
    days,dd = weights(d,"day")
    sites = d.groupby("STATION").transfer_block.nunique()
    assert sites.max()==1
    for base,key in [(b,k) for b in ["physical","stack_contact"] for k in
                     ["stack_contact","fallback"] if b!=k]:
        diff = ((d[base]-d.fog)**2-(d[key]-d.fog)**2).to_numpy()
        a = {"gain":float(diff.mean())}
        for k,ids,draws in [("block",blocks,draw),("day",days,dd)]:
            a[k] = interval((draws@np.bincount(ids,weights=diff))/(draws@np.bincount(ids)))
        site = d.assign(b=blocks).groupby("STATION")
        ix = site.b.first().to_numpy()
        def rmse(k):
            err = (site[k].mean()-site.fog.mean()).to_numpy()
            return np.sqrt((draw@np.bincount(ix,weights=err**2))/(draw@np.bincount(ix)))
        a["site_block"] = interval(rmse(base)-rmse(key))
        result["gains"][base+"-"+key] = a
    return result


def main():
    root=Path("audit")
    root.mkdir(exist_ok=True)
    d=pd.read_csv("input/predictions.csv.gz",dtype={"STATION":str},float_precision="round_trip")
    d["stack_contact"]=d.stack_contact_old
    d["fallback"]=np.where(d.remote,d.physical,d.stack_contact)
    d["loss"]=(d.stack_contact-d.fog)**2-(d.physical-d.fog)**2
    # Approximate water within 25 km on a 1 km tangent-plane grid, lakes included.
    y,x=np.mgrid[-25:26,-25:26]
    ok=x*x+y*y<=625
    near={}
    for r in d.drop_duplicates("STATION").itertuples():
        lat=np.clip(r.LATITUDE+y[ok]/111.2,-89.999,89.999)
        lon=(r.LONGITUDE+x[ok]/(111.2*np.cos(np.radians(r.LATITUDE)))+180)%360-180
        near[r.STATION]=bool(globe.is_ocean(lat,lon).any())
    d["water"]=d.STATION.map(near)
    for k,g in d.groupby("panel"):
        r=evaluate(g,["stack_contact","physical","fallback"])
        sites=g.groupby("STATION").agg(n=("fog","size"),fog=("fog","sum"),height=("ELEVATION","first"),
             lat=("LATITUDE","first"),lon=("LONGITUDE","first"),water=("water","first"),
             offset=("era5_lowest_height_offset_m","mean"),remote=("remote","mean"),
             stack=("stack_contact","mean"),physical=("physical","mean"),loss=("loss","sum")).sort_values("loss",ascending=False)
        sites.to_csv(root/(k+".csv"))
        r["leaders"]=sites.head(2).to_dict("index")
        r["share"]=float(sites.loss.head(2).sum()/sites.loss.sum())
        r["checks"]={}
        for key,q in [("water",g[g.water]),("inland",g[~g.water]),("other",g[~g.STATION.isin(sites.index[:2])]),
                      ("remote",g[g.remote]),("near",g[~g.remote]),("high",g[g.stack_contact>=.1])]:
            if len(q):
                r["checks"][key]=[len(q),q.STATION.nunique(),int(q.fog.sum()),float(q.stack_contact.mean()),
                    float(q.physical.mean()),float(q.loss.mean()),float(((q.fallback-q.fog)**2-(q.physical-q.fog)**2).mean())]
        print("RESULT",k,json.dumps(r,separators=(",",":"),allow_nan=False))
        (root/(k+".json")).write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
