"""Cross-panel calibration expansion on frozen predictions."""
from scripts.fog_betabin import fit
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.special import logit,expit
from scipy.spatial import cKDTree
from scipy.stats import betabinom
from sklearn.preprocessing import StandardScaler


def experiment(src,donor,t,cols):
    t=t.copy()
    def clean(x):
        return x[~x.STATION.isin(t.STATION)&~x.transfer_block.isin(t.transfer_block)]
    s,a=clean(src),clean(donor)
    full=pd.concat([s,a],ignore_index=True)
    assert full.STATION.is_unique and len(a)>0 and len(a)<len(s)
    assert not set(full.transfer_block)&set(t.transfer_block)
    assert not set(full.STATION)&set(t.STATION)
    assert full.transfer_block.notna().all() and t.transfer_block.notna().all()
    z=StandardScaler().fit(s[cols])
    def Z(d):return z.transform(d[cols])
    threshold=np.quantile(cKDTree(Z(s)).query(Z(s),k=6)[0][:,-1],.95)
    def distance(d,x):
        return cKDTree(Z(d)).query(Z(x),k=5)[0][:,-1]/threshold
    def predict(d):
        scale=StandardScaler().fit(d[cols])
        def X(x):return np.column_stack([np.ones(len(x)),scale.transform(x[cols]).clip(-3,3)*.2])
        b,phi=fit(X(d),logit(d.base.to_numpy()),d.events.to_numpy(),d.known.to_numpy())
        return expit(logit(t.base.to_numpy())+(X(t)@b).clip(-2,2)),phi
    def rmse(x):return float(np.sqrt(np.mean((100*(x-t.rate))**2)))
    r=dict(source=len(s),added=len(a),removed=[len(src)-len(s),len(donor)-len(a)],n=len(t))
    n=t.known.to_numpy().astype(int)
    for name,d in [('local',s),('expanded',full)]:
        m,phi=predict(d)
        t[name]=m
        dist=distance(d,t)
        t[name+'_distance']=dist
        r[name]=dict(far=int((dist>1).sum()),phi=phi)
        for label,q in [('fixed',phi),('adaptive',phi/np.maximum(1,dist)**2)]:
            lo,hi=betabinom.interval(.95,n,q*m,q*(1-m))
            t[name+label+'_lo']=lo/n
            t[name+label+'_hi']=hi/n
            miss=np.maximum(0,np.maximum(lo-t.events,t.events-hi))/n
            r[name][label]=[int((miss==0).sum()),float(np.mean(100*(hi-lo)/n)),float(np.mean(100*((hi-lo)/n+40*miss)))]
    rng=np.random.default_rng(193)
    subs=[]
    for i in range(30):
        keep=s.iloc[rng.choice(len(s),len(s)-len(a),replace=False)]
        pred,_=predict(pd.concat([keep,a],ignore_index=True))
        t['swap'+str(i)]=pred
        subs.append(rmse(pred))
    r['swap']=[*np.quantile(subs,[.1,.5,.9]).tolist(),int(np.sum(np.array(subs)<rmse(t.local)))]
    order=np.argsort(distance(s,a))
    h=len(a)//2
    r['half']=[rmse(predict(pd.concat([s,a.iloc[idx]],ignore_index=True))[0]) for idx in (order[:h],order[-h:])]
    b,u=pd.factorize(t.transfer_block)
    r['blocks']=len(u)
    draws=np.random.default_rng(389).multinomial(len(u),np.full(len(u),1/len(u)),size=2000)
    reduced=t[~t.STATION.isin(['98433099999','60010099999','24959099999','89056099999'])]
    r['reduced']=len(reduced)
    boot={}
    for k in ['base','local','expanded']:
        e=(100*(t[k]-t.rate)).to_numpy()
        boot[k]=np.sqrt((draws@np.bincount(b,weights=e**2))/(draws@np.bincount(b)))
        r[k+'_error']=[rmse(t[k]),float(abs(e).mean()),float(np.sqrt(np.mean((100*(reduced[k]-reduced.rate))**2)))]
    for k in ['base','local']:
        r[k+'_gain_ci']=np.quantile(boot[k]-boot['expanded'],[.025,.975]).tolist()
    return r,t


def main(regime):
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
        prior=pd.read_csv(f"prior/sites{step}.csv",dtype={"STATION":str})
        test=test.merge(prior[["STATION","base","rate","annual_neural"]],on="STATION",validate="one_to_one",suffixes=("","_old"))
        assert len(test)==len(prior)
        for k in ["base","rate"]:np.testing.assert_allclose(test[k],test[k+"_old"])
        test["coverage"]=test.known/test.total
        r={}
        for key,other in [('outside','extra'),('extra','outside')]:
            r[key],out=experiment(src,test[test.panel==other],test[test.panel==key],cols)
            out.to_csv(root/f"{key}{step}.csv",index=False)
        print("RESULT",step,json.dumps(r,allow_nan=False,separators=(",",":")))
        (root/f"result{step}.json").write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
