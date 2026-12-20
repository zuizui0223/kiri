import pandas as pd,numpy as np
from pathlib import Path
out=Path("out")
z=pd.read_csv(out/"heldout.csv.gz",parse_dates=["utc"])
rows=[]
for reg,g in [("all",z),*z.groupby("region")]:
    rng=np.random.default_rng(431)
    ix=np.unique(g.utc.astype(str).str[:7],return_inverse=True)[1]
    w=np.column_stack([rng.multinomial(12,np.ones(12)/12,1000) for _ in range(2)])
    f=g.groupby("station")[["fog","new","mechanisms","recal"]].mean()
    ids=rng.integers(0,len(f),(1000,len(f)))
    def metrics(k):
        positive=np.unique(g.loc[g.fog.eq(1),k])
        bins=np.searchsorted(positive,g[k],side='right')
        def mass(y):
            m=np.bincount(24*bins+ix,weights=y,minlength=(len(positive)+1)*24).reshape(-1,24)
            return np.cumsum(m[:0:-1],axis=0)[::-1]@w.T
        tp=mass(g.fog)
        predicted=mass(np.ones(len(g)))
        ap=(np.maximum(0,tp-np.vstack([tp[1:],np.zeros(len(w))]))*tp/np.maximum(1,predicted)).sum(0)/np.where(tp[0]>0,tp[0],np.nan)
        y=pd.DataFrame(f.fog.values[ids]);v=pd.DataFrame(f[k].values[ids])
        return ap,v.rank(axis=1).corrwith(y.rank(axis=1),axis=1)
    main=metrics("new")
    for ref in ["mechanisms","recal"]:
        for metric,a,b in zip(["AP","rho"],main,metrics(ref)):
            delta=a-b
            rows.append([reg,ref,metric,np.isfinite(delta).sum(),*np.nanquantile(delta,[.025,.975])])
pd.DataFrame(rows,columns="region ref metric valid low high".split()).to_csv(out/"intervals.csv",index=False)
