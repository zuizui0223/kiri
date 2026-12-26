from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics.pairwise import haversine_distances
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from scipy.special import expit,logit
from scipy.optimize import brentq
out=Path("out");out.mkdir(exist_ok=True)
panels=["china","mekong"]
features={"wind":["rise","barrier"],"inversion":["inv"],"cloud":["contact"]}
features["joint"]=sum(features.values(),[])+["below_inv"]
models=["horizontal","network",*features]
def clusters(loc,km):
    x=loc[loc.relief10>=300].sort_values("station").copy()
    D=haversine_distances(np.radians(x[["LATITUDE","LONGITUDE"]]))*6371
    x["cluster"]=fcluster(linkage(squareform(D,checks=False),method="complete"),km,criterion="distance")
    return x.groupby("cluster").filter(lambda h:len(h)>=3).set_index("station").cluster
data={};groups={};samples=[];stations=[];params=[];scores=[];details=[];intervals=[]
for panel in panels:
    loc=pd.read_csv(panel+"/locations.csv")
    for km in [100,125,150]:
        groups[panel,km]=clusters(loc,km)
        loc[str(km)]=loc.station.map(groups[panel,km])
    loc.assign(panel=panel).to_csv(out/(panel+"_groups.csv"),index=False)
    p=pd.read_csv(panel+"/predictions.csv.gz",parse_dates=["utc"])
    f=pd.read_csv(panel+"/features.csv.gz",parse_dates=["utc"])
    q=p.merge(f,on=["station","utc"],validate="1:1")
    assert len(q)==len(p) and len(q)==(63739 if panel=="china" else 93806)
    assert np.isfinite(q[features["joint"]]).all().all()
    for yr,t in q.groupby("year"):
        t=t.copy().reset_index(drop=True)
        st=t.groupby("station")[["horizontal","contrast","fog"]+features["joint"]].mean()
        st["n"]=t.groupby("station").size()
        st["network"]=st.horizontal*st.contrast.mean()/st.horizontal.mean()
        t["network"]=t.horizontal*(st.contrast.mean()/st.horizontal.mean())
        data[panel,yr]=(t,st)
def rho(a,b):
    return spearmanr(a,b).statistic if len(a)>=3 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan
def meanrank(s,k,ids):
    v=[rho(h.fog,h[k]) for _,h in s.groupby(ids)]
    return np.nanmean(v) if np.isfinite(v).any() else np.nan
for (panel,yr),(t,s) in data.items():
    # Train only on the other network and opposite year, no target fog used.
    tr=data[panels[1-panels.index(panel)],4045-yr][1]
    y=np.log((tr.fog*tr.n+.5)/(tr.n+1))-np.log(tr.network)
    for k,cols in features.items():
        sd=tr[cols].std().clip(lower=1e-8)
        X=((tr[cols]-tr[cols].mean())/sd).to_numpy()
        beta=np.linalg.solve(X.T@X+len(X)*np.eye(len(cols)),X.T@(y-y.mean()))
        for name,b in zip(cols,beta):params.append([panel,yr,k,name,b])
        score=((s[cols]-s[cols].mean())/sd).to_numpy()@beta
        # Bound unnormalised odds multipliers to 0.5 ... 2.
        u=logit(t.network.to_numpy())+t.station.map(pd.Series(np.clip(score,-np.log(2),np.log(2)),index=s.index)).to_numpy()
        weights=1/t.station.map(s.n).to_numpy()/len(s)
        shift=brentq(lambda b:weights@expit(u+b)-s.network.mean(),-30,30,xtol=1e-13)
        t[k]=expit(u+shift)
        s[k]=t.groupby("station")[k].mean()
        assert abs(s[k].mean()-s.contrast.mean())<1e-11
        for _,h in t.groupby("station"):
            assert h[k].to_numpy()[np.argsort(h.horizontal.to_numpy())].tolist()==sorted(h[k].tolist())
    stations.append(s.reset_index().assign(panel=panel,year=yr))
    samples.append(t[["station","utc","fog",*models]].assign(panel=panel,year=yr))
    for km in [100,125,150]:
        ids=groups[panel,km]
        for key,h in s.groupby(ids):
            for k in models:details.append([panel,yr,km,key,len(h),k,rho(h.fog,h[k])])
        for subset,a in [("all",t),("mountain",t[t.station.isin(ids.index)])]:
            if not len(a):continue
            h=s.loc[s.index.isin(a.station)]
            for k in models:
                scores.append([panel,yr,km,subset,k,len(h),len(a),a.fog.sum(),ap(a.fog,a[k]),meanrank(s,k,ids),100*(h.fog-h[k]).abs().mean(),100*h[k].mean()])
    ids=groups[panel,125]
    for site in ids.index:
        h=s.drop(site)
        for k in ["network","joint"]:
            intervals.append([panel,yr,site,k,meanrank(h,k,ids)])
for file,rows,cols in [
 ("scores",scores,"panel year km subset model stations reports events AP mountain_rho MAE_pp mean_pct"),
 ("ranks",details,"panel year km cluster stations model rho"),
 ("coefficients",params,"target year model variable beta"),
 ("drop_one",intervals,"panel year excluded model rho")]:
    table=pd.DataFrame(rows,columns=cols.split())
    table.to_csv(out/(file+".csv"),index=False)
    if file=="scores":print(table.query("km==125 and model in ['network','joint']").to_string(index=False))
pd.concat(stations).to_csv(out/"stations.csv",index=False)
pd.concat(samples).to_csv(out/"pred.csv.gz",index=False)
