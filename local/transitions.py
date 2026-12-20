"""One-hour onset and continuation model. Never condition a test prediction on a station report."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score,roc_auc_score
out=Path("out")
out.mkdir(exist_ok=True)
x=pd.read_csv("out/predictors.csv",parse_dates=["utc"])
x["year"]=x.utc.dt.year
core=["raw","adaptive","morning"]
groups=dict(water=["logq","logq0"],loss=["logeps","dryLoss"],radiation=["LW","SW"],wind=["speed","advect","logupwind"])
prior=["lagRH","logq0","morning"]
full=core+sum(groups.values(),[])
def estimate(train,cols,y="fog"):
    tr=train.dropna(subset=[y])
    assert tr[y].nunique()==2,(tr[y].sum(),cols)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,tol=1e-8))
    model.fit(tr[cols],tr[y])
    return pd.Series(model.predict_proba(x[cols])[:,1],index=x.index)
def stage(tr,cols,lag="prior"):
    prev=estimate(tr,prior,lag)
    onset=estimate(tr[tr[lag]==0],cols)
    stay=estimate(tr[tr[lag]==1],cols)
    return (1-prev)*onset+prev*stay,onset,stay,prev
def fit(split):
    result=x.copy()
    groupsplit=["year","station"] if split=="spaceyear" else ["year"]
    for _,test in x.groupby(groupsplit):
        train=x[x.year!=test.year.iloc[0]]
        if split=="spaceyear":train=train[train.station!=test.station.iloc[0]]
        s,on,st,pr=stage(train,full)
        preds=dict(rh=estimate(train,["raw"]),cal=estimate(train,["adaptive"]),
          single=estimate(train,full),matched=estimate(train.dropna(subset=["prior"]),full),
          two=s,vis=stage(train,full,"prior_vis")[0])
        for name,drop in groups.items():
            lagcols=prior if name!="water" else ["lagRH","morning"]
            cols=[k for k in full if k not in drop]
            p=estimate(train,lagcols,"prior")
            preds["no_"+name]=(1-p)*estimate(train[train.prior==0],cols)+p*estimate(train[train.prior==1],cols)
        for key,val in dict(onset=on,stay=st,prev=pr).items():
            result.loc[test.index,key]=val[test.index]
        for key,val in preds.items():
            neg=val.loc[train.index[train.fog.eq(0)]]
            cut=neg.nlargest(int(len(neg)*.01)+1).iloc[-1]
            result.loc[test.index,key]=val[test.index]
            result.loc[test.index,key+"_hit"]=(val[test.index]>cut).astype(float)
    for key in ["adaptive","raw"]:
        result[key+"_hit"]=result[key].ge(95).astype(float)
    keys=["adaptive","raw"]+list(preds)
    assert result[keys].notna().all().all()
    return result.dropna(subset=["fog"]),keys

def rho(m):
    return m.iloc[:,0].rank().corr(m.iloc[:,1].rank()) if m.nunique().min()>1 else np.nan
rows=[];sites=[];events=[]
for split in ["spaceyear","year"]:
    prediction,keys=fit(split)
    prediction.to_csv(out/f"{split}.csv",index=False)
    for panel,stations in [("peaks",["Aso","Unzen"]),("five",x.station.unique())]:
        d=prediction[prediction.station.isin(stations)]
        d=d[d.groupby("utc").station.transform("size")==len(stations)]
        assert len(d)==(2484 if panel=="peaks" else 6080)
        for state,k in [(0,"onset"),(1,"stay"),(None,"unknown")]:
            g=d[d.prior.eq(state)] if state is not None else d[d.prior.isna()]
            for key in ["adaptive","single","two"]+([k] if state is not None else []):
                events.append([split,panel,k,key,len(g),int(g.fog.sum()),average_precision_score(g.fog,g[key]),roc_auc_score(g.fog,g[key])])
        for yr,g in [("all",d),*d.groupby("year")]:
            y=g.fog.eq(1)
            for k in keys:
                v=g[k]
                flag=g[k+"_hit"].eq(1)
                # Old indices use frequency above 95. Calibrated models use mean probability.
                rate=v if k not in ("adaptive","raw") else flag.astype(float)
                h=g.assign(rate=rate).groupby("station")[["fog","rate"]].mean()
                for station,r in h.iterrows():sites.append([split,panel,yr,k,station,100*r.fog,100*r.rate])
                cut=v[~y].nlargest(int((g.raw.ge(95)&~y).sum())+1).iloc[-1]
                rows.append(dict(split=split,panel=panel,year=yr,model=k,n=len(g),p=y.sum(),
                     tp=(y&flag).sum(),fp=(~y&flag).sum(),AP=average_precision_score(y,v),
                     AUC=roc_auc_score(y,v),rho=rho(h),mae=100*(h.rate-h.fog).abs().mean(),
                     aso=100*h.rate.Aso,unzen=100*h.rate.Unzen,matchedTP=(y&(v>cut)).sum(),matchedFP=(~y&(v>cut)).sum()))
r=pd.DataFrame(rows)
print(r[(r.year=="all")&(r.split=="spaceyear")].to_string(index=False))
r.to_csv(out/"scores.csv",index=False)
pd.DataFrame(events,columns="split panel state model n positive AP AUC".split()).to_csv(out/"events.csv",index=False)
pd.DataFrame(sites,columns="split panel year model station observed predicted".split()).to_csv(out/"sites.csv",index=False)
