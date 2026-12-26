from itertools import combinations
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import haversine_distances
out=Path("out")
s=pd.read_csv(out/"stations.csv")
rows=[]
for (panel,year),h in s.groupby(["panel","year"]):
    loc=pd.read_csv(out/(panel+"_groups.csv"))
    h=h.merge(loc.loc[loc.relief10>=300,["station","LATITUDE","LONGITUDE","NAME"]],validate="1:1")
    D=haversine_distances(np.radians(h[["LATITUDE","LONGITUDE"]]))*6371
    for n in [2,3]:
        for ix in combinations(range(len(h)),n):
            km=D[np.ix_(ix,ix)].max()
            if km>125:continue
            t=h.iloc[list(ix)]
            if t.fog.nunique()==1:continue
            for k in ["network","wind","inversion","cloud","joint"]:
                value=spearmanr(t.fog,t[k]).statistic if n==3 else float(np.diff(t.fog)[0]*np.diff(t[k])[0]>0)
                rows.append([panel,year,n,km,"|".join(t.station),"|".join(t.NAME),k,value])
z=pd.DataFrame(rows,columns="panel year size distance_km stations names model value".split())
z.to_csv(out/"neighbors.csv",index=False)
summary=z.groupby(["panel","year","size","model"]).value.agg(["count","mean"]).reset_index()
summary.to_csv(out/"neighbor_summary.csv",index=False)
print(summary.to_string(index=False))

from sklearn.metrics import average_precision_score as ap
d=pd.read_csv(out/"pred.csv.gz")
rng=np.random.default_rng(20261226)
B=2000
results=[]
for (panel,yr),t in d.groupby(["panel","year"]):
        models=["network","joint","horizontal"]
        st=t.groupby("station")[["fog"]+models].mean().reset_index()
        loc=pd.read_csv(out/(panel+"_groups.csv")).set_index("station")
        st["region"]=st.station.map(loc["125"]).fillna(-1)
        ix=st.set_index("station").index.get_indexer(t.station)
        draws=[]
        for reg,h in st.groupby("region"):
            u=h.index.to_numpy()
            draws.append(np.vstack([u,rng.choice(u,(B,len(u)))]))
        ids=np.hstack(draws)
        weights=np.array([np.bincount(row,minlength=len(st)) for row in ids])
        vals={}
        for k in models:
            obs=st.fog.to_numpy(); pred=st[k].to_numpy()
            mae=100*np.abs(pred-obs)[ids].mean(1)

            # Compress tied scores and count all preceding observations at event thresholds.
            prob=t[k].to_numpy(); event=t.fog.to_numpy()==1
            thresholds=-np.unique(-prob[event])
            bins=np.searchsorted(-thresholds,-prob,side="left")
            def counts(mask):
                mat=np.zeros((len(st),len(thresholds)+1))
                np.add.at(mat,(ix[mask],bins[mask]),1)
                return weights@mat[:,:-1]
            hit=counts(event);tot=counts(np.ones(len(t),bool)).cumsum(1)
            precision=hit.cumsum(1)/np.maximum(tot,1)
            AP=(hit*precision).sum(1)/hit.sum(1)
            assert np.isclose(AP[0],ap(event,prob))
            vals[k]=np.column_stack([AP,mae])
        for base in ["network","horizontal"]:
            for key,x in zip(["AP","MAE_pp"],(vals["joint"]-vals[base]).T):
                results.append([panel,yr,base,key,x[0],*np.quantile(x[1:],[.025,.975])])
a=pd.DataFrame(results,columns="panel year baseline metric difference lower upper".split())
print(a)
a.to_csv(out/"uncertainty.csv",index=False)
