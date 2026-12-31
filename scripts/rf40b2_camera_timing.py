"""RF40B: actual camera-date temporal validation, no change to RealFog v1.2.
Photo seen is per-band fractional slope obscuration, not point visibility.
Fixed released group mean, label-free normalization over the photographed timestamps.
"""
from pathlib import Path
import sys,glob,json
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.stats import rankdata
from scipy.optimize import minimize
O=Path("rf40b2");O.mkdir(exist_ok=True)
def prep():
    F=pd.read_csv("rf28/frames.csv");G=pd.read_csv("rf33/reference.csv").query("kind=='camera'").copy()
    F=F[F.year<=2025].copy() # complete historical ERA5, no 2026 extrapolation
    K=["cam","h","hr"]
    assert not G.duplicated(K).any()
    assert F.seen.between(0,1).all()
    F=F.merge(G[K+["region","site","lat","lon","z_native","baseline"]],on=K,validate="m:1")
    assert len(F)==71030
    Z=G[["cam","h","lat","lon","z_native"]].drop_duplicates().rename(columns={"z_native":"z"}).sort_values(["cam","h"]).reset_index(drop=True)
    assert not Z.duplicated(["cam","h"]).any() and len(Z)==154
    Z["site_idx"]=np.arange(len(Z));F=F.merge(Z[["cam","h","site_idx"]],on=["cam","h"],validate="m:1")
    S=pd.DataFrame({"t0":sorted(F.t0.unique())});assert len(S)==1867
    S["t"]=(pd.to_datetime(S.t0)-pd.Timedelta(hours=9)).map(lambda t:t.isoformat())
    S["hour"]=pd.to_datetime(S.t0).dt.hour;S["time_idx"]=np.arange(len(S))
    F=F.merge(S[["t0","time_idx"]],on="t0",validate="m:1")
    F.to_csv(O/"frames.csv",index=False);Z.to_csv(O/"sites.csv",index=False);S.to_csv(O/"schedule.csv",index=False)
    print("RF40B photo rows",len(F),"sites",len(Z),"unique times",len(S),"mountain regions",F.region.nunique(),flush=True)
def balance(X,b,gi,counts):
    """Solve group intercepts exactly (no outcome). X is 1D logit shift."""
    low=np.full(len(b),-40.);high=np.full(len(b),40.)
    for _ in range(48):
        mid=(low+high)/2
        m=np.bincount(gi,weights=expit(X+mid[gi]),minlength=len(b))/counts
        low=np.where(m<b,mid,low);high=np.where(m>=b,mid,high)
    q=expit(X+((low+high)/2)[gi])
    assert np.max(abs(np.bincount(gi,weights=q,minlength=len(b))/counts-b))<1e-7
    return q
def selftest():
    X=np.array([0.,1.,3.,-2.,2.,3.]);gi=np.array([0,0,0,1,1,1]);b=np.array([.2,.4])
    q=balance(X,b,gi,np.array([3,3]));assert np.all(np.diff(q[:3])>0) and np.allclose([q[:3].mean(),q[3:].mean()],b,atol=1e-7)
def group_design(f):
    g=f.groupby(["cam","h","hr"],sort=True).ngroup().to_numpy()
    groups=f.groupby(["cam","h","hr"],sort=True);b=groups.baseline.first().to_numpy()
    assert np.all(groups.baseline.nunique()==1) and (b>0).all() and (b<1).all()
    n=np.bincount(g)
    X=np.zeros((len(f),3))
    # Within band/hour percentile ranks preserve climatological frequency and
    # focus on which sampled dates are foggy, including randomization of ties
    # via their average rank (no use of observed labels).
    for i,idx in groups.indices.items():
        a=np.asarray(idx)
        for j,col in enumerate(["cloud_score","negative_vpd","sample_rain"]):
            X[a,j]=(rankdata(f[col].to_numpy()[a],method="average")-.5)/len(a)*2-1
    return X,b,g,n
def score():
    F=pd.read_csv("prep/frames.csv");P=pd.read_csv("prep/sites.csv");S=pd.read_csv("prep/schedule.csv")
    A=np.full((len(S),len(P),6),np.nan,np.float32);seen=np.zeros(len(S),bool)
    for path in sorted(glob.glob("allwx/**/wx-*.npz",recursive=True)):
        q=np.load(path);i=q["idx"];assert not seen[i].any();seen[i]=True;A[i]=q["X"]
    assert seen.all() and np.isfinite(A).all()
    F[["cloud_score","contact","vpd","temp","sample_rain","sw"]]=A[F.time_idx,F.site_idx]
    F["negative_vpd"]=-F.vpd
    F=F.sort_values(["region","cam","h","hr","t0"]).reset_index(drop=True)
    X,b,g,n=group_design(F);Y=F.seen.to_numpy();region=F.region.to_numpy()
    # Equal total weight per region, equal camera/altitude/hour groups within region, then time.
    groupcount=F[["region","cam","h","hr"]].drop_duplicates().groupby("region").size()
    w=1/n[g]/F.region.map(groupcount).to_numpy()
    pred={"v12":F.baseline.to_numpy().copy(),"cloud_fixed":balance(2*X[:,0],b,g,n)}
    arms={"cloud":[0],"humidity":[1],"cloud_humidity":[0,1],"cloud_humidity_rain":[0,1,2]}
    for name in arms:pred[name]=np.full(len(F),np.nan)
    coef=[]
    for held in sorted(set(region)):
        te=region==held;tr=~te
        # group membership cannot cross regional split; fixed group mean of v1.2.
        assert not set(g[tr])&set(g[te])
        ids,gg=np.unique(g[tr],return_inverse=True);bb=b[ids];nn=np.bincount(gg)
        wi=w[tr];wi/=wi.sum();yy=Y[tr]
        for name,ii in arms.items():
            xx=X[tr][:,ii]
            def objective(v):
                z=balance(xx@v,bb,gg,nn)
                p=np.clip(z,1e-14,1-1e-14)
                loss=-(yy*np.log(p)+(1-yy)*np.log1p(-p))
                # Implicit derivative of per-group balancing intercept:
                # d lambda / d beta = - sum(p(1-p)*x) / sum(p(1-p)).
                d=z*(1-z);den=np.bincount(gg,weights=d,minlength=len(bb))
                sx=np.column_stack([np.bincount(gg,weights=d*xx[:,j],minlength=len(bb))/den for j in range(xx.shape[1])])
                grad=(wi*(z-yy))@(xx-sx[gg])+.01*v
                return wi@loss+.005*np.sum(v*v),grad
            opt=minimize(objective,np.ones(len(ii)),jac=True,method="L-BFGS-B",bounds=[(0,6)]*len(ii),options={"maxiter":200,"ftol":1e-9,"gtol":1e-6})
            assert opt.success,(held,name,opt.message,opt.x)
            q=balance(X[:,ii]@opt.x,b,g,n);pred[name][te]=q[te]
            for j,v in zip(ii,opt.x):coef.append(dict(held=held,arm=name,feature=["cloud","humidity","rain"][j],coef=v))
        print("RF40B2 holdout",held,int(te.sum()),flush=True)
    for name,q in pred.items():
        assert np.isfinite(q).all() and np.max(abs(np.bincount(g,weights=q,minlength=len(b))/n-b))<1e-6
        F[name]=q
    F.to_csv(O/"predictions.csv.gz",index=False,compression="gzip")
    pd.DataFrame(coef).to_csv(O/"coefficients.csv",index=False)
    rows=[]
    for reg,d in F.groupby("region"):
        ww=w[d.index];ww/=ww.sum();yy=d.seen.to_numpy()
        for name in pred:
            q=d[name].to_numpy();ce=-(yy*np.log(np.clip(q,1e-10,1))+(1-yy)*np.log(np.clip(1-q,1e-10,1)))
            rows.append(dict(region=reg,arm=name,rows=len(d),cameras=d.cam.nunique(),mse=ww@((q-yy)**2),mae=ww@abs(q-yy),crossentropy=ww@ce,
                             observed_mean=ww@yy,predicted_mean=ww@q))
    R=pd.DataFrame(rows);R.to_csv(O/"region_scores.csv",index=False)
    agg=R.groupby("arm")[["mse","mae","crossentropy"]].mean().reset_index()
    base=R[R.arm=="v12"].set_index("region");rng=np.random.default_rng(40)
    for name in pred:
        d=R[R.arm==name].set_index("region").mse-base.mse
        bootstrap=d.to_numpy()[rng.integers(0,len(d),(2000,len(d)))].mean(1)
        agg.loc[agg.arm==name,["delta_mse","lo","hi","regions_improved"]]=[d.mean(),*np.quantile(bootstrap,[.025,.975]),(d<0).sum()]
    agg.to_csv(O/"aggregate.csv",index=False);print(agg.round(6).to_string(index=False))
    # Adjacent photographed times in same altitude band; no continuity implied
    # between snapshots or on days without images. Compare slopes of change.
    f=F.sort_values(["cam","h","t0"]).copy();f["time"]=pd.to_datetime(f.t0)
    keys=["cam","h"];dt=f.groupby(keys).time.diff();f=f.assign(dy=f.groupby(keys).seen.diff())
    for name in pred:f["diff_"+name]=f.groupby(keys)[name].diff()
    D=f[dt==pd.Timedelta(hours=3)].copy();out=[]
    for reg,d in D.groupby("region"):
        for name in pred:
            a=d["diff_"+name].to_numpy();yy=d.dy.to_numpy();out.append(dict(region=reg,arm=name,pairs=len(d),change_mae=np.mean(abs(a-yy)),change_mse=np.mean((a-yy)**2),direction_agree=np.mean(np.sign(a[abs(yy)>=.1])==np.sign(yy[abs(yy)>=.1])) if (abs(yy)>=.1).any() else np.nan))
    pd.DataFrame(out).to_csv(O/"transition_scores.csv",index=False)
    (O/"decision.json").write_text(json.dumps(dict(rows=len(F),regions=F.region.nunique(),sites=F.site.nunique(),time_slots=len(S),adjacent_pairs=len(D),release_modified=False,primary="leave-one-mountain-region-out; fractional slope obscuration; exact per-camera/altitude/hour mean fixed to archived v1.2 rate",limitation="Camera records previously used in frequency research, distinct dated prediction outcome; not fully untouched sites; proxy fractional slope obscuration, not measured visibility at a point. Dates through 2025. Fixed-group mean computed over sampled times, not independent climatological mean. No real-world contiguous fog duration or nighttime test."),indent=2))
if __name__=="__main__":{"prep":prep,"score":score,"selftest":selftest}[sys.argv[1]]()

