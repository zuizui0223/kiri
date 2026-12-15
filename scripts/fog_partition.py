"""Exact squared-error partition and within-station discrimination."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def summary(g):
    ids,bins=pd.factorize(g.STATION)
    n=np.bincount(ids)
    y=g.fog.to_numpy(float)
    out={}
    for k in ["base","history","slope","both","rotated"]:
        p=g[k].to_numpy(float)
        e=p-y
        avg=np.bincount(ids,weights=e)/n
        bias=float(np.mean(avg[ids]**2))
        centered=float(np.mean((e-avg[ids])**2))
        np.testing.assert_allclose(bias+centered,np.mean(e**2),atol=1e-13)
        auc=[]
        for j in range(len(n)):
            a=y[ids==j]
            pos=int(a.sum())
            if 0<pos<len(a):
                ranks=rankdata(p[ids==j])
                auc.append(float((ranks[a==1].sum()-pos*(pos+1)/2)/(pos*(len(a)-pos))))
        out[k]=[bias,centered,float(np.mean(auc)) if auc else None]
    out.update(rows=len(y),stations=len(n),events=int(y.sum()),mixed=len(auc))
    return out


def run(regime):
    ids=["96207099999","60010099999","98328099999","57776099999"]
    t=pd.read_csv("input/predictions.csv.gz",dtype={"STATION":str})
    assert not t.duplicated(["STATION","slot"]).any()
    Path("out").mkdir(exist_ok=True)
    results={}
    for panel,g in t.groupby("panel"):
        s=g.groupby("STATION")
        rows=[]
        for sid,a in s:
            v=summary(a)
            rows.append(dict(station=sid,n=len(a),events=int(a.fog.sum()),**{
                k+"_"+m:x for k in ["base","history","slope","both","rotated"]
                for m,x in zip(["bias2","centered","auc"],v[k])}))
        df=pd.DataFrame(rows)
        df["gain"]=(df.base_bias2+df.base_centered-df.both_bias2-df.both_centered)*df.n/len(g)
        df.to_csv("out/stations_"+panel+".csv",index=False)
        r={"all":summary(g),"omit":summary(g[~g.STATION.isin(ids)])}
        r["diagnostic"]={sid:summary(a) for sid,a in s if sid in ids}
        r["contribution"]=df[df.station.isin(ids)].set_index("station").gain.to_dict()
        gain=r["all"]["base"][0]+r["all"]["base"][1]-sum(r["all"]["both"][:2])
        np.testing.assert_allclose(df.gain.sum(),gain,atol=1e-12)
        both=df.dropna(subset=["both_auc"])
        r["within_wins_ties_losses"]=[int((both.both_auc>both.base_auc).sum()),int((both.both_auc==both.base_auc).sum()),int((both.both_auc<both.base_auc).sum())]
        results[panel]=r
        print("RESULT",panel,json.dumps(r,separators=(",",":"),allow_nan=False))
    Path("out/summary.json").write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__=="__main__":
    run(sys.argv[1])
