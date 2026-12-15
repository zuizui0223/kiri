"""Check transfer findings on original stack predictions and vertical offsets."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score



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
                     ["stack_contact","fallback","below250","below500","below750"] if b!=k]:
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
    h = d.era5_lowest_height_offset_m
    for threshold in [250,500,750]:
        d["below"+str(threshold)] = np.where(h < -threshold,d.physical,d.stack_contact)
    for k,g in d.groupby("panel"):
        r=evaluate(g,["stack_contact","physical","fallback","below250","below500","below750"])
        r["switch"]={}
        z=g[~g.STATION.isin(["98328099999","96207099999"])]
        for m in ["fallback","below250","below500","below750"]:
            ix=(g.remote if m=="fallback" else g.era5_lowest_height_offset_m < -int(m[5:]))
            r["switch"][m]=[int(ix.sum()),g[ix].STATION.nunique(),int(g[ix].fog.sum()),
              float(((z[m]-z.fog)**2-(z.physical-z.fog)**2).mean())]
        print("RESULT",k,json.dumps(r,separators=(",",":"),allow_nan=False))
        (root/(k+".json")).write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
