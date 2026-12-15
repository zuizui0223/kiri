"""External-panel gate and station profile diagnostics."""
import sys,io,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scripts import global_visibility as gv

ids=["96207099999","60010099999","98328099999"]
root=Path("audit")
root.mkdir(exist_ok=True)
features=["ELEVATION","lowest","surface_depression_K","wind10_ms","surface_t_K","contact"]
models=["physical","local","equal","constant","gate","guard","wide","wide_guard"]


def read(panel):
    d=pd.read_csv(panel+"/scores.csv.gz",dtype={"STATION":str})
    d.slot=pd.to_datetime(d.slot,utc=True)
    folder="tensor" if panel=="outside" else "extra"
    parts=[np.load(f"{folder}/profile{i}.npz") for i in range(8)]
    keys=pd.MultiIndex.from_arrays([np.concatenate([p[k] for p in parts]) for k in ("station","stamp")])
    idx=keys.get_indexer(pd.MultiIndex.from_arrays([d.STATION,d.slot.dt.strftime("%Y%m%d%H")]))
    assert (idx>=0).all() and len(set(idx))==len(d)
    v=np.concatenate([p["values"] for p in parts])[idx].astype(float)
    h,c=v[:,1,:],v[:,2,:]
    assert np.isfinite(v).all() and (np.diff(h,axis=1)<0).all()
    d["lowest"]=h[:,-1]
    d["contact"]=(c*np.exp(-.5*((h-2)/100)**2)).max(axis=1)
    d["below"]=np.where(h<0,c,0).max(axis=1)
    d["near"]=np.where(abs(h)<=100,c,0).max(axis=1)
    d["base_proxy"]=np.where((h>=0)&(c>=.1),h,np.inf).min(axis=1)
    d["trigger"]=(d.below>=.1)&(d.near<.1)
    for src,out in [("local","guard"),("wide","wide_guard")]:
        d[out]=np.where(d.trigger,d.physical,d[src])
    d["equal"]=(d.local+d.physical)/2
    if panel=="outside":
        m=d.STATION.isin(ids)
        np.savez_compressed(root/"profiles.npz",height=h[m],cloud=c[m],row=d.index[m].to_numpy())
    return d


def audit(d,s):
    a=d[d.STATION==s].copy()
    raw=gv.get(gv.session(),gv.BASE+"/2023/"+s+".csv").content
    z=pd.read_csv(io.BytesIO(raw),dtype=str,low_memory=False)
    z=z[z.REPORT_TYPE.isin(gv.ROUTINE)].copy()
    z["time"]=pd.to_datetime(z.DATE,utc=True,errors="coerce")
    z["slot"]=z.time.dt.round("h")
    z["dist"]=(z.time-z.slot).abs().dt.total_seconds()
    z=z[z.dist<=1200].sort_values(["dist","time","REPORT_TYPE"]).drop_duplicates("slot").set_index("slot")
    q=z.loc[a.slot]
    a["vis"]=q.VIS.map(gv.visibility).to_numpy()
    assert a.vis.notna().all() and ((a.vis<1000)==a.fog.eq(1)).all()
    assert (pd.to_numeric(q.ELEVATION).to_numpy()-a.ELEVATION).abs().max()<=10
    def ceiling(v):
        x=str(v).split(",")
        return int(x[0]) if len(x)>1 and x[1] in gv.QC and x[0].isdigit() and int(x[0])<22000 else np.nan
    a["ceiling"]=q.CIG.map(ceiling).to_numpy() if "CIG" in q else np.nan
    a.to_csv(root/(s+".csv"),index=True)
    def stats(g):
        return [len(g),int(g.fog.sum()),float(g.vis.median()),int((g.vis>=10000).sum()),
                int((g.near>=.1).sum()),int((g.below>=.1).sum()),int((g.base_proxy<=100).sum()),
                int(g.ceiling.notna().sum()),int((g.ceiling<=100).sum()),
                *[float(g[k].mean()) for k in ["physical","local","wide"]]]
    high=a[a.wide>=.2]
    return dict(name=str(q.NAME.iloc[0]),elevation=float(a.ELEVATION.mean()),lowest=float(a.lowest.median()),
                all=stats(a),high=stats(high) if len(high) else None)


def evaluate(t,d,panel):
    d=d[~d.STATION.isin(t.STATION)&~d.transfer_block.isin(t.transfer_block)].copy()
    assert not set(d.transfer_block)&set(t.transfer_block) and len(d)>0
    r={"train":[len(d),int(d.fog.sum())]}
    for name,cols in [("constant",[]),("gate",features)]:
        mu=d[cols].mean()
        sd=d[cols].std().clip(lower=1e-6)
        def design(x):
            return np.column_stack([np.ones(len(x)),((x[cols]-mu)/sd).clip(-3,3)])
        X=design(d)
        def loss(b):
            w=expit(X@b)
            err=d.physical.to_numpy()+w*(d.local-d.physical).to_numpy()-d.fog.to_numpy()
            return (err**2).sum()+.05*b@b
        opt=minimize(loss,np.zeros(X.shape[1]),method="L-BFGS-B")
        assert opt.success,opt.message
        w=expit(design(t)@opt.x)
        t[name]=t.physical+w*(t.local-t.physical)
        t[name+"_weight"]=w
        r[name+"_beta"]=opt.x.tolist()
    b,u=pd.factorize(t.transfer_block)
    W=np.random.default_rng(583).multinomial(len(u),np.full(len(u),1/len(u)),size=2000)
    other=t[~t.STATION.isin(ids)]
    for k in models:
        diff=(t[k]-t.fog)**2-(t.gate-t.fog)**2
        ci=np.quantile(W@np.bincount(b,weights=diff)/(W@np.bincount(b)),[.025,.975])
        r[k]=[float(((t[k]-t.fog)**2).mean()),float(((other[k]-other.fog)**2).mean()),*ci.tolist()]
    for base,key in [("local","guard"),("wide","wide_guard")]:
        out=[]
        for g in [t,other]:
            delta=(g[base]-g.fog)**2-(g[key]-g.fog)**2
            ix,groups=pd.factorize(g.transfer_block)
            draws=np.random.default_rng(86).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
            ci=np.quantile(draws@np.bincount(ix,weights=delta)/(draws@np.bincount(ix)),[.025,.975])
            out.append([int(g.trigger.sum()),int(g.loc[g.trigger,"fog"].sum()),float(delta.mean()),*ci.tolist()])
        r[key+"_change"]=out
    for step in [3,1]:
        a=pd.read_csv(f"{panel}/annual{step}.csv",dtype={"STATION":str}).set_index("STATION")
        g=t.groupby("STATION")[models].mean().loc[a.index]
        np.testing.assert_allclose(g.local,a.local)
        r[str(step)]=[float(100*np.sqrt(((g[k]-a.rate)**2).mean())) for k in models]
    for sid in ids:
        h=t[t.STATION==sid]
        if len(h):r["switch"+sid]=[int(h.trigger.sum()),float(h.guard.mean()),float(h.wide_guard.mean())]
    t.to_csv(root/(panel+".csv.gz"),index=False)
    return r


if __name__=="__main__":
    a,b=read("outside"),read("extra")
    report={}
    for k,x,y in [("outside",a,b),("extra",b,a)]:
        r=evaluate(x.copy(),y,k)
        if k=="outside" and sys.argv[1]=="night":
            for s in ids:r[s]=audit(a,s)
        print("RESULT",k,json.dumps(r,separators=(",",":"),allow_nan=False))
        report[k]=r
    (root/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
