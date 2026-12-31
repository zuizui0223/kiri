"""RF39B two complete May-Oct seasons; exact timestamp reuse of RF38.
Recover sequences at 3h resolution, not hourly rain integrals.
"""
import sys,glob,json
from pathlib import Path
import numpy as np,pandas as pd
from rf38_temporal_fern import state,MET
from rf38c_temporal_robustness import allocate
O=Path("rf39b");O.mkdir(exist_ok=True)
N=32
def schedules():
    rows=[]
    for year in [2018,2019]:
        t=pd.date_range(f"{year}-05-01",f"{year}-11-01",freq="3h",inclusive="left")
        for a in t:rows.append(dict(window=year-2018,year=year,month=a.month,hour=a.hour,t=(a-pd.Timedelta(hours=9)).isoformat()))
    return pd.DataFrame(rows)
def prep():
    p=pd.read_csv("prep/sites.csv");s=pd.read_csv("prep/schedule.csv");full=schedules()
    assert len(full)==2944 and full.t.is_unique and s.t.is_unique
    ix=full.reset_index().set_index("t").loc[s.t,"index"].to_numpy()
    seen=np.zeros(len(s),bool);X=np.full((len(s),len(p),6),np.nan,np.float32)
    for f in glob.glob("allwx/**/wx-*.npz",recursive=True):
        q=np.load(f);a=q["idx"];assert not seen[a].any();seen[a]=True;X[a]=q["X"]
    assert seen.all() and np.isfinite(X).all() and len(ix)==448
    np.savez_compressed("prep/reuse.npz",idx=ix,X=X)
    full.to_csv("prep/schedule_full.csv",index=False)
    missing=np.flatnonzero(~full.index.isin(ix));assert len(missing)==2496
    full.iloc[missing].to_csv("prep/schedule.csv",index=False)
    np.save("prep/missing_index.npy",missing)
    print("reused",len(ix),"missing",len(missing),flush=True)
def simulate(F,R,V,S,keep):
    # Array F=(time,replicate,site), last replicate rain-only.
    # Independently compare scalar RF38 implementation on selftest.
    f=F.shape[1:];w=np.zeros(f);g=np.zeros(f);a=np.zeros((6,*f))
    for i in range(len(F)):
        w=np.where(F[i]|R[i],1,w*np.exp(-3*(.05+.2*V[i]+.3*S[i]/1000)))
        g=np.where(w<.25,g+3,0)
        if keep[i]:
            a[0]+=w;a[1]+=w*S[i];a[2]+=g>=24;a[3]+=g>=48;a[4]+=g;a[5]+=F[i]&~R[i]
    a[[0,2,3,4,5]]/=keep.sum()
    a[1]/=np.maximum(S[keep].sum(0),1)
    return a
def selftest():
    rng=np.random.default_rng(39);f=rng.random((96,3,4))<.3;r=rng.random((96,4))<.1;v=rng.random((96,4));s=rng.random((96,4))*300
    q=np.arange(96)>=16;a=simulate(f,r,v,s,q)
    for i in range(3):
        for j in range(4):assert np.allclose(a[:,i,j],state(f[:,i,j],r[:,j],v[:,j],s[:,j],np.zeros(96)),rtol=1e-10)
    assert len(schedules())==2944
    print("RF39 vectorized state matches RF38 scalar exact",flush=True)
def metrics(p,s,X):
    n=len(p);h=s.hour.to_numpy();m=s.month.to_numpy()
    sc,ct,v,t,r,sw=X.transpose(2,0,1);r=r>=.1;keep=np.arange(len(s))>=16
    F=np.zeros((len(s),N+2,n),bool)
    freq=p[[f"f{k}" for k in range(8)]].to_numpy()
    rng=np.random.default_rng(3900+int(s.year.iloc[0]))
    for j in range(n):
        a=allocate(sc[:,j],h,freq[j]);F[:,0,j]=a
        for mm in np.unique(m):
            for hh in range(0,24,3):
                for rr in [False,True]:
                    for k in [False,True]:
                        ix=np.flatnonzero((m==mm)&(h==hh)&(r[:,j]==rr)&(keep==k))
                        if not len(ix):continue
                        z=a[ix][np.argsort(rng.random((N,len(ix))),axis=1)]
                        assert np.all(z.sum(axis=1)==a[ix].sum())
                        F[ix,1:N+1,j]=z.T
    z=simulate(F,r,v,sw,keep)
    out=p[["site","k","weight"]].copy()
    out["year"]=s.year.iloc[0]
    for name,a in [("rain_frac",r),("vpd_mean",v),("sw_mean",sw),("temp_mean",t),("cloud_contact",ct),("reconstructed_fog",F[:,0]),("zero_score_fog",F[:,0]&(sc==0))]:out[name]=a.mean(0)
    out["target_fog"]=freq.mean(1);out["fog_contact"]=(F[:,0]*ct).sum(0)/np.maximum(F[:,0].sum(0),1)
    assert np.max(abs(out.target_fog-out.reconstructed_fog))<=.5/(len(s)/8)+1e-6
    for i,name in enumerate(MET):
        out["actual_"+name]=z[i,0];out["shuffle_"+name]=z[i,1:N+1].mean(0);out["rain_"+name]=z[i,-1]
        out["delta_"+name]=out["actual_"+name]-out["shuffle_"+name]
    return out
def collect():
    p=pd.read_csv("prep/sites.csv");s=pd.read_csv("prep/schedule_full.csv");g=pd.read_csv("prep/grids.csv")
    missing=np.load("prep/missing_index.npy");a=np.load("prep/reuse.npz")
    seen=np.zeros(len(s),bool);X=np.full((len(s),len(p),6),np.nan,np.float32)
    seen[a["idx"]]=True;X[a["idx"]]=a["X"]
    for f in glob.glob("newwx/**/wx-*.npz",recursive=True):
        q=np.load(f);i=missing[q["idx"]];assert not seen[i].any();seen[i]=True;X[i]=q["X"]
    assert seen.all() and np.isfinite(X).all()
    D=[]
    for y in [2018,2019]:
        q=s.year==y;d=metrics(p,s[q].reset_index(drop=True),X[q]);D.append(d)
        print("season",y,len(d),flush=True)
    D=pd.concat(D,ignore_index=True);D.to_csv(O/"stratum_metrics.csv",index=False)
    cols=D.columns.difference(["site","k","weight","year"])
    for y in [2018,2019,"combined"]:
        d=D if y=="combined" else D[D.year==y]
        if y=="combined":d=d.groupby(["site","k","weight"],as_index=False)[list(cols)].mean()
        a=d[cols].multiply(d.weight,axis=0).assign(k=d.k).groupby("k").sum()
        z=g.merge(a,on="k",sort=False,validate="1:1");assert np.array_equal(z.k,g.k) and z[cols].notna().all().all()
        z.to_csv(O/f"region_{y}.csv",index=False)
    (O/"coverage.json").write_text(json.dumps(dict(years=[2018,2019],months="May-October",steps=len(s),reused=448,new=len(missing),sites=len(p),grids=len(g),shuffle_reps=N,product_modified=False,limitations="3h snapshots; previous-hour rain and SW, not 3h totals; fixed v1.2 warm-hour frequency each year; shuffle preserves each month, hour, rain and warm-up stratum; first 48h/year excluded from state metrics. No observed fog or measured leaf wetness."),indent=2))
if __name__=="__main__": {"prep":prep,"collect":collect,"selftest":selftest}[sys.argv[1]]()
