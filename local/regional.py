from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as ap
out=Path('out');out.mkdir(exist_ok=True)
rng=np.random.default_rng(20261226)
B=2000
scores=[];intervals=[];regions=[];loo=[];stations=[]
models=["horizontal","half","regional","network"]
def adjust(t):
    z=t.copy()
    means=z.groupby(["region","station"])[["horizontal","contrast"]].mean()
    by=means.groupby(level=0).mean()
    z["regional"]=z.horizontal*z.region.map(by.contrast/by.horizontal)
    z["network"]=z.horizontal*(means.contrast.mean()/means.horizontal.mean())
    assert z[models].ge(0).all().all() and z[models].le(1).all().all()
    return z
def rank_corr(a,b):
    x=rankdata(a,axis=1); y=rankdata(b,axis=1)
    x-=x.mean(1,keepdims=True); y-=y.mean(1,keepdims=True)
    with np.errstate(invalid="ignore"):
        return (x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
for group,n in [("china",63739),("mekong",93806)]:
    d=pd.read_csv(group+"/predictions.csv.gz")
    assert len(d)==n and d.support.eq("observed").all() and not d.duplicated(["station","utc"]).any()
    for yr,g in d.groupby("year"):
        t=adjust(g)
        assert np.array_equal(rankdata(t.network),rankdata(t.horizontal))
        st=t.groupby(["region","station"])[["fog"]+models].mean().reset_index()
        st["contrast"]=t.groupby(["region","station"]).contrast.mean().values
        stations.append(st.assign(panel=group,year=yr))
        for region,h in t.groupby("region"):
            ss=st[st.region==region]
            assert abs(ss.regional.mean()-ss.contrast.mean())<1e-12
            assert np.array_equal(rankdata(h.horizontal),rankdata(h.regional))
            assert np.array_equal(rankdata(ss.horizontal),rankdata(ss.regional))
            for k in models:
                regions.append([yr,group,region,len(ss),len(h),h.fog.sum(),k,ap(h.fog,h[k]),ss.fog.corr(ss[k],method="spearman")])
        ix=st.set_index("station").index.get_indexer(t.station)
        draws=[]
        for reg,h in st.groupby("region"):
            u=h.index.to_numpy()
            draws.append(np.vstack([u,rng.choice(u,(B,len(u)))]))
        ids=np.hstack(draws)
        weights=np.array([np.bincount(row,minlength=len(st)) for row in ids])
        obs_draw=st.fog.to_numpy()[ids]
        a=st.horizontal.to_numpy()[ids]
        b=st.contrast.to_numpy()[ids]
        net=a*b.mean(1,keepdims=True)/a.mean(1,keepdims=True)
        reg=np.hstack([st.horizontal.to_numpy()[z]*st.contrast.to_numpy()[z].mean(1,keepdims=True)/st.horizontal.to_numpy()[z].mean(1,keepdims=True) for z in draws])
        for k,corrected in [("regional",reg),("network",net)]:
            delta=100*(np.abs(corrected-obs_draw)-np.abs(a-obs_draw)).mean(1)
            intervals.append([yr,group,k,"horizontal","refit_mae_pp",delta[0],*np.quantile(delta[1:],[.025,.975]),B])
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
        for k in ["regional","network"]:
            assert np.allclose(vals[k][:,1],vals["horizontal"][:,1],equal_nan=True)
        for k,base in [("regional","horizontal"),("network","horizontal"),("regional","half")]:
            for metric,v in zip(["AP","macro_rho","mae_pp"],(vals[k]-vals[base]).T):
                intervals.append([yr,group,k,base,metric,v[0],*np.nanquantile(v[1:],[.025,.975]),np.isfinite(v[1:]).sum()])
            v=vals[k][:,0]/vals[base][:,0]
            intervals.append([yr,group,k,base,"AP_ratio",v[0],*np.nanquantile(v[1:],[.025,.975]),np.isfinite(v[1:]).sum()])
        for site in st.station:
            h=adjust(g[g.station!=site])
            m=h.groupby("station")[["fog"]+models].mean()
            for k in ["horizontal","regional","network"]:
                loo.append([yr,group,site,k,ap(h.fog,h[k]),100*(m.fog-m[k]).abs().mean()])
pd.concat(stations).to_csv(out/"stations.csv",index=False)
pd.DataFrame(loo,columns="year panel excluded model AP mae_pp".split()).to_csv(out/"loo.csv",index=False)
for name,data,cols in [("scores",scores,"year group model stations events AP macro_rho mae_pp"),("intervals",intervals,"year group model reference metric delta lo hi valid")]:
    df=pd.DataFrame(data,columns=cols.split())
    df.to_csv(out/(name+".csv"),index=False)
    print(df.to_string(index=False))
pd.DataFrame(regions,columns="year panel region sites reports events model AP rho".split()).to_csv(out/"regions.csv",index=False)

