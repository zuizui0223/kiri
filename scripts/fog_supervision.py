"""Matched sparse versus off-calendar training, same stations and inputs."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit,logit
from sklearn.preprocessing import StandardScaler


def fit(src,test):
    desc=pd.concat([src,test])
    n=len(src)
    X=StandardScaler().fit(src.iloc[:,:15]).transform(desc.iloc[:,:15]).clip(-3,3)
    offset=logit(desc.base.to_numpy().clip(1e-9,1-1e-9))
    for tag,y in [("short",src.fog.to_numpy()),("annual",src.rate.to_numpy())]:
        for name in ["intercept","linear","neural"]:
            shifts=[]
            for seed in ([17,39,71] if name=="neural" else [17]):
                torch.manual_seed(seed)
                x=torch.tensor(X,dtype=torch.float64)
                if name=="intercept":
                    x=x[:,:1]*0
                if name=="neural":
                    net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],12),torch.nn.Tanh(),
                                            torch.nn.Linear(12,6),torch.nn.Tanh(),torch.nn.Linear(6,1))
                else:
                    net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],1))
                net=net.double()
                torch.nn.init.zeros_(net[-1].weight)
                torch.nn.init.zeros_(net[-1].bias)
                opt=torch.optim.Adam(net.parameters(),lr=.01)
                for _ in range(180):
                    opt.zero_grad()
                    adj=net(x[:n]).ravel()
                    prob=torch.sigmoid(torch.as_tensor(offset[:n])+adj)
                    loss=((prob-torch.as_tensor(y))**2).mean()+.0002*adj.square().mean()
                    loss=loss+1e-6*sum(w.square().sum() for w in net.parameters())
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    shifts.append(net(x[n:]).ravel().numpy())
            shift=np.mean(shifts,axis=0).clip(-2,2)
            target=expit(offset[n:]+shift)
            test[tag+"_"+name]=target
    return test


def summarize(d):
    names=["fog","physical","base","short_intercept","annual_intercept","short_linear","annual_linear","short_neural","annual_neural"]
    r=dict(n=len(d),hours=int(d.known.sum()),positive=int((d.rate>0).sum()),
           missed=int(((d.fog==0)&(d.rate>0)).sum()),metrics={},gains={})
    b,u=pd.factorize(d.transfer_block)
    draws=np.random.default_rng(389).multinomial(len(u),np.ones(len(u))/len(u),size=2000)
    dist={}
    for k in names:
        err=(d[k]-d.rate).to_numpy()
        r["metrics"][k]=[float(np.sqrt(np.mean(err**2))),float(abs(err).mean()),float(err.mean())]
        dist[k]=np.sqrt((draws@np.bincount(b,weights=err**2))/(draws@np.bincount(b)))
    for k,h in [("short_neural","annual_neural"),("base","annual_neural"),("short_linear","annual_linear"),("base","annual_linear")]:
        r["gains"][k+"-"+h]=np.quantile(dist[k]-dist[h],[.025,.975]).tolist()
    return r


def main(regime):
    torch.set_num_threads(1)
    root=Path("report")
    root.mkdir(exist_ok=True)
    f=pd.read_csv("input/frozen.csv",dtype={"STATION":str})
    assert f.columns[1]=="ELEVATION" and f.columns[15]=="rough45"
    cols=list(f.columns[1:16])
    f=f[cols+[c for c in f if c not in cols]]
    f["source"]=f.panel.map(dict(source="regional",regional="regionaltest",outside="globaltest",extra="globaltrain"))
    refs=pd.concat([pd.read_csv(f"annual/ref{i}.csv",dtype={"STATION":str}) for i in range(8)],ignore_index=True)
    refs.to_csv(root/"ledger.csv",index=False)
    for step in [3,1]:
        ref=refs[(refs.regime==regime)&(refs.step==step)].copy()
        d=f.merge(ref,on=["source","STATION"],how="left",validate="one_to_one")
        d["rate"]=d.events/d.known
        stats={}
        for key,g in d.groupby("panel"):
            stats[key]=[len(g),int(g.status.eq("ok").sum()),int(g.mismatch.gt(0).sum()),int(g.eligible.eq(True).sum())]
        print("COVER",step,json.dumps(stats),flush=True)
        d=d[d.eligible.eq(True)].copy()
        src=d[d.role=="source"]
        test=d[d.role=="test"].copy()
        if len(src)<10 or not len(test):continue
        assert not set(src.STATION)&set(test.STATION)
        r=dict(coverage=stats,source=dict(n=len(src),known=int(src.known.sum()),sparse=int(src.sparse_n.sum()),
             positive=int((src.rate>0).sum()),short_positive=int((src.fog>0).sum()),
             missed=int(((src.fog==0)&(src.rate>0)).sum()),sparse_rmse=float(np.sqrt(((src.rate-src.fog)**2).mean()))))
        test=fit(src,test)
        test.to_csv(root/f"sites{step}.csv",index=False)
        for key,g in test.groupby("panel"):
            r[key]=summarize(g)
            ids=["98328099999","96207099999","57776099999"]
            cases=g[g.STATION.isin(ids)]
            if len(cases):
                r[key]["cases"]=cases.set_index("STATION")[["known","events","rate","fog","base","short_neural","annual_neural"]].to_dict("index")
                if len(g)>len(cases):r[key+"_omit"]=summarize(g[~g.STATION.isin(ids)])
        print("RESULT",step,json.dumps(r,separators=(",",":"),allow_nan=False))
        (root/f"result{step}.json").write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
