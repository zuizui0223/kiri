"""Same-row, paired within-station AUC contrast; no independent-hour assumption."""
import numpy as np
from sklearn.metrics import roc_auc_score

def paired_site_auc(d,a,b,draws=1000):
    if not d.fog.isin([0,1]).all() or d.STATION.isna().any() or not d[a].between(0,1).all() or not d[b].between(0,1).all():
        raise ValueError("invalid matched scores")
    pairs=[];gains=[]
    for _,q in d.groupby("STATION"):
        p=int(q.fog.sum());n=len(q)-p
        if not p or not n:continue
        pairs.append(p*n);gains.append(float(roc_auc_score(q.fog,q[b])-roc_auc_score(q.fog,q[a])))
    w=np.asarray(pairs,float);g=np.asarray(gains,float)
    if not len(g):return dict(mixed_sites=0,pairs=0,pair_weighted_gain=None,equal_site_gain=None,site_bootstrap95=None)
    r=dict(mixed_sites=len(g),pairs=int(w.sum()),pair_weighted_gain=float(np.average(g,weights=w)),equal_site_gain=float(g.mean()),site_bootstrap95=None)
    if len(g)>=5:
        rng=np.random.default_rng(16061);ix=rng.integers(0,len(g),size=(draws,len(g)))
        v=(w[ix]*g[ix]).sum(axis=1)/w[ix].sum(axis=1)
        r["site_bootstrap95"]=np.quantile(v,[.025,.975]).tolist()
    return r
