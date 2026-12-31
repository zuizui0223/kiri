"""RF38P diagnostic on already retrieved RF35 ERA5 point sequences.
No rain or leaf wetness, no observed fog timestamps, no product modification.
RF35's period-specific predicted probability is ranked within month-hour bins;
exact derived fog event counts fixed under permutations.
"""
import sys
import numpy as np,pandas as pd
from pathlib import Path
F=sys.argv[1] if len(sys.argv)>1 else "rf35-real/point_timeseries.csv.gz"
OUT=Path("rf38-pilot");OUT.mkdir(exist_ok=True)
d=pd.read_csv(F);d["t"]=pd.to_datetime(d.t)
d=d[d.month.between(5,10)].sort_values(["site","t"])
def metrics(z,seg):
    # 3-hour sample runs, not actual uninterrupted hours.
    dry=np.zeros(len(z),int);run=np.zeros(len(z),int)
    a=b=0;last=-1
    for i,f in enumerate(z):
        if seg[i]!=last:a=b=0;last=seg[i]
        a=0 if f else a+3;b=b+3 if f else 0
        dry[i]=a;run[i]=b
    keep=np.ones(len(z),bool)
    for s in np.unique(seg):keep[np.flatnonzero(seg==s)[:16]]=False
    return np.array([z.mean(),np.mean(dry[keep]>=24),np.mean(dry[keep]>=48),np.mean(dry[keep]>=72),np.mean(run[keep]>=9),dry[keep].mean()])
rows=[]
for site,q in d.groupby("site"):
    q=q.reset_index(drop=True);seg=(q.t.diff()!=pd.Timedelta(hours=3)).cumsum().to_numpy()
    pred=q.period_coarse.to_numpy()
    # Use probability order, with integer count matched in site/year/month/JST-hour.
    groups=list(q.groupby(["year","month","hour"]).indices.values())
    fog=np.zeros(len(q),bool)
    for ids in groups:
        n=int(np.rint(pred[ids].sum()))
        if n:fog[ids[np.argsort(pred[ids],kind="stable")[-n:]]]=True
        assert abs(fog[ids].sum()-pred[ids].sum())<=.5+1e-8
    rng=np.random.default_rng(3801)
    s=[]
    for k in range(256):
        z=fog.copy()
        for ids in groups:z[ids]=rng.permutation(fog[ids])
        assert z.sum()==fog.sum()
        s.append(metrics(z,seg))
    s=np.array(s);a=metrics(fog,seg)
    for i,n in enumerate(["frequency","fogfree24_fraction","fogfree48_fraction","fogfree72_fraction","fogrun9_fraction","fogfree_elapsed_mean_h"]):
        rows.append(dict(site=site,slots=len(q),segments=len(set(seg)),metric=n,physical=a[i],shuffled=s[:,i].mean(),shuffle_lo=np.quantile(s[:,i],.025),shuffle_hi=np.quantile(s[:,i],.975)))
R=pd.DataFrame(rows);R.to_csv(OUT/"rf35_point_chronology_diagnostic.csv",index=False);print(R.round(4).to_string(index=False))
