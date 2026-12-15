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
    for base,key in [("physical","smooth100"),("stack_contact","smooth100"),("hard","smooth100")]:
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


from scipy.special import expit


def blend(d):
    h=d.era5_lowest_height_offset_m
    assert np.isfinite(h).all()
    d=d.copy()
    d["hard"]=np.where(h < -500,d.physical,d.stack_contact)
    for scale in [50,100,200]:
        w=expit((h+500)/scale)
        d["smooth"+str(scale)]=w*d.stack_contact+(1-w)*d.physical
    return d


def report(d,root,label):
    d=blend(d)
    for k,g in d.groupby("panel"):
        for tag,q in [("all",g),("without2",g[~g.STATION.isin(["98328099999","96207099999"])])]:
            if tag!="all" and k=="regional": continue
            r=evaluate(q,["physical","stack_contact","hard","smooth50","smooth100","smooth200"])
            r["sites"]=q.STATION.nunique()
            h=q.era5_lowest_height_offset_m
            r["transition_sites"]=q[h.between(-720,-280)].STATION.nunique()
            r["hard_sites"]=q[h < -500].STATION.nunique()
            name=label+"_"+k+"_"+tag
            print("RESULT",name,json.dumps(r,separators=(",",":"),allow_nan=False))
            (root/(name+".json")).write_text(json.dumps(r,indent=2,allow_nan=False))
    d.to_csv(root/(label+".csv.gz"),index=False)


def main():
    root=Path("audit")
    root.mkdir(exist_ok=True)
    d=pd.read_csv("input/predictions.csv.gz",dtype={"STATION":str},float_precision="round_trip")
    assert not d.duplicated(["STATION","slot"]).any()
    report(d.assign(stack_contact=d.stack_contact_old),root,"archive")
    report(d,root,"refit")


if __name__=="__main__":
    main()
