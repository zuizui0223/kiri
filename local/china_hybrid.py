from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
out=Path("out");out.mkdir(exist_ok=True)
from scipy.stats import rankdata
from scipy.optimize import brentq
sites=pd.read_csv("prior/sites.csv")[["station","region","ELEVATION"]].drop_duplicates()
d=pd.read_csv("prior/matched.csv.gz").query("support=='observed'").reset_index(drop=True)
assert len(d)==63739 and d.fog.sum()==1010 and not d.duplicated(["station","utc"]).any()
assert len(sites)==46 and d.station.nunique()==46
models=["horizontal","contrast","hybrid","half"]
for (yr,site),t in d.groupby(["year","station"]):
    p=t.horizontal.to_numpy()
    assert np.all((p>0)&(p<1))
    z=logit(p)
    for k,w in [("hybrid",1.),("half",.5)]:
        target=(1-w)*p.mean()+w*t.contrast.mean()
        shift=brentq(lambda a: expit(z+a).mean()-target,-100,100,xtol=1e-13)
        q=expit(z+shift)
        assert abs(q.mean()-target)<1e-12
        assert np.array_equal(rankdata(q),rankdata(p))
        if t.fog.sum():assert abs(ap(t.fog,q)-ap(t.fog,p))<1e-12
        d.loc[t.index,k]=q
d.to_csv(out/"predictions.csv.gz",index=False)
rng=np.random.default_rng(20261224)
scores=[];intervals=[];B=2000
regions=[]
def rank_corr(a,b):
    x=rankdata(a,axis=1); y=rankdata(b,axis=1)
    x-=x.mean(1,keepdims=True); y-=y.mean(1,keepdims=True)
    with np.errstate(invalid="ignore"):
        return (x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
for yr in [2021,2024]:
    primary=d[(d.year==yr)&(d.support=="observed")]
    low=sites.loc[sites.ELEVATION<1000,"station"]
    for group,t in [("observed",primary),("below1000_posthoc",primary[primary.station.isin(low)])]:
        st=t.groupby(["region","station"])[["fog"]+models].mean().reset_index()
        for region,h in t.groupby("region"):
            ss=st[st.region==region]
            for k in models:
                regions.append([yr,group,region,len(ss),len(h),h.fog.sum(),k,ap(h.fog,h[k]),ss.fog.corr(ss[k],method="spearman")])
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
            rho=np.nanmean([rank_corr(obs[z],pred[z]) for z in draws if z.shape[1]>=3],axis=0)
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
            vals[k]=np.column_stack([AP,rho,mae])
            scores.append([yr,group,k,len(st),event.sum(),*vals[k][0]])
        assert np.allclose(vals["hybrid"][:,1:],vals["contrast"][:,1:],atol=1e-10,equal_nan=True)
        for k,base in [("hybrid","horizontal"),("hybrid","contrast"),("half","horizontal")]:
            for metric,v in zip(["AP","macro_rho","mae_pp"],(vals[k]-vals[base]).T):
                intervals.append([yr,group,k,base,metric,v[0],*np.nanquantile(v[1:],[.025,.975]),np.isfinite(v[1:]).sum()])
            v=vals[k][:,0]/vals[base][:,0]
            intervals.append([yr,group,k,base,"AP_ratio",v[0],*np.nanquantile(v[1:],[.025,.975]),np.isfinite(v[1:]).sum()])
for name,data,cols in [("scores",scores,"year group model stations events AP macro_rho mae_pp"),("intervals",intervals,"year group model reference metric delta lo hi valid")]:
    df=pd.DataFrame(data,columns=cols.split())
    df.to_csv(out/(name+".csv"),index=False)
    print(df[df.group=="observed"].to_string(index=False))
pd.DataFrame(regions,columns="year support region sites reports events model AP rho".split()).to_csv(out/"regions.csv",index=False)

loo=[]
for yr,t in d[d.support=="observed"].groupby("year"):
    for site in sorted(t.station.unique()):
        h=t[t.station!=site]
        ss=h.groupby(["station","region"])[["fog"]+models].mean().reset_index()
        for m in models:
            rho=np.nanmean([s.fog.corr(s[m],method="spearman") for _,s in ss.groupby("region")])
            loo.append([yr,site,m,ap(h.fog,h[m]),rho])
pd.DataFrame(loo,columns="year excluded model AP rho".split()).to_csv(out/"loo.csv",index=False)

within=[]
for (year,station),h in d[d.support=="observed"].groupby(["year","station"]):
    row=dict(year=year,station=station,region=h.region.iloc[0],n=len(h),events=h.fog.sum(),obs=h.fog.mean(),eligible=h.eligible.iloc[0])
    for m in models:
        row[m]=h[m].mean()
        row[m+"_AP"]=ap(h.fog,h[m]) if h.fog.sum()>0 else np.nan
    within.append(row)
pd.DataFrame(within).merge(sites,on=["station","region"]).to_csv(out/"sites.csv",index=False)

old=pd.read_csv("prior/scores.csv")
new=pd.read_csv(out/"scores.csv")
for r in new[new.model.isin(["horizontal","contrast"])].itertuples():
    o=old[(old.year==r.year)&(old.group==r.group)&(old.model==r.model)].iloc[0]
    assert np.allclose([r.AP,r.macro_rho,r.mae_pp],[o.AP,o.macro_rho,o.mae_pp],atol=1e-9)
l=pd.read_csv(out/"loo.csv")
for yr,h in l.groupby("year"):
    for key in ["AP","rho"]:
        z=h.pivot(index="excluded",columns="model",values=key)
        diff=z.hybrid-z.horizontal
        print(yr,key,"LOO",diff.min(),diff.max(),(diff>0).sum())
print(pd.read_csv(out/"sites.csv").groupby("year")[["horizontal_AP","hybrid_AP"]].mean())
print(new[new.group!="observed"].to_string(index=False))
