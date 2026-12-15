"""Independent score replay including the archived contact baseline."""
import sys,json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score


def counts(d):
    return dict(n=len(d),fog=int(d.fog.sum()),sites=d.STATION.nunique())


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
    for base,key in [("archived","contact"),("archived","stack_contact"),("physical","stack_contact"),("contact","stack_contact"),
                     ("physical","stack_frequency"),("grouped","frequency"),
                     ("stack_grouped","stack_frequency"),("contact","frequency"),
                     ("contact","w50"),("contact","w200"),("contact","w400")]:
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
    def read(folder):
        return pd.read_csv(folder+"/predictions.csv.gz",dtype={"STATION":str},float_precision="round_trip")
    x,y = read("current"),read("previous")
    keys=["STATION","slot","day","panel","transfer_block","fog"]
    d=x.merge(y[keys+["contact","physical"]],on=keys,validate="one_to_one",suffixes=("","_old"))
    assert len(d)==len(x)==len(y)
    np.testing.assert_allclose(d.physical,d.physical_old,atol=1e-6)
    d["archived"]=d.contact_old
    models=["physical","contact","stack_contact","grouped","stack_grouped","frequency","stack_frequency","w50","w200","w400","archived"]
    assert d[models].apply(lambda x:x.between(0,1).all()).all()
    results={}
    for panel,q in d.groupby("panel"):
        for tag,g in [("all",q),("lt1500",q[q.ELEVATION<1500])]:
            k=panel+"/"+tag
            r=evaluate(g,models)
            r["max_drift"]=float((g.contact-g.archived).abs().max())
            r["obs"]=float(g.fog.mean())
            r["means"]={m:float(g[m].mean()) for m in models}
            results[k]=r
            print("STACK",k,json.dumps(r,allow_nan=False,separators=(",",":")))
    Path("report.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
