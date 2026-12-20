"""Hourly anchored HMM and soft-target weather transfer. No test reports in predictions."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
out=Path("out")
out.mkdir(exist_ok=True)
sites={47818:('Unzen',32.737,130.262),47821:('Aso',32.880,131.073),47814:('Hita',33.32167,130.92833),47824:('Hitoyoshi',32.21667,130.755),47829:('Miyakonojo',31.73,131.08167)}
frames=[]
for year in [2008,2013]:
 for station,(name,lat,lon) in sites.items():
  a=pd.read_csv(f'obs/{station}-{year}.csv',low_memory=False)
  a=a[(a.REPORT_TYPE=='FM-12')].copy()
  vis=a.VIS.str.split(',')
  aw=a.AW1.str.split(',')
  metres=pd.to_numeric(vis.str[0],errors='coerce')
  valid=metres.lt(999999)&~vis.str[1].isin(['2','3','6','7'])
  ww=pd.to_numeric(aw.str[0],errors='coerce')
  fog=ww.between(30,35)&~aw.str[1].isin(['2','3','6','7'])
  b=pd.DataFrame(dict(station=name,utc=pd.to_datetime(a.DATE),lat=lat,lon=lon,
        fog=np.where(valid&(metres<1000)&fog,1.,np.where(valid&(metres>=1000)&~fog,0.,np.nan)),
        low=np.where(valid,(metres<1000).astype(float),np.nan),ww=ww.where(~aw.str[1].isin(['2','3','6','7'])),metres=metres))
  assert not b.utc.duplicated().any()
  frames.append(b)

obs=pd.concat(frames,ignore_index=True)

# Symbols 0 normal visibility, 1 precipitation, 2 fog, 3 unspecified low, 4 missing.
obs['symbol']=np.select([obs.fog.eq(0),obs.low.eq(1)&obs.ww.between(50,89),
                        obs.fog.eq(1),obs.low.eq(1)],[0,1,2,3],default=4)
obs["year"]=obs.utc.dt.year
obs['day']=(obs.utc+pd.Timedelta(hours=6)).dt.date
obs['slot']=(obs.utc.dt.hour+6)%24
assert obs.utc.dt.minute.eq(0).all()
blocks=obs.pivot(index=["station","year","day"],columns="slot",values="symbol").reindex(columns=range(24)).fillna(4)
keys=["station","utc"]
x=pd.read_csv("base/predictors.csv",parse_dates=["utc"]).merge(obs[keys+["day","slot","symbol","year"]],on=keys,validate="1:1")
assert len(x)==7286 and set(x.slot)=={6,12}
for year,path in [(2008,"obs"),(2013,"repeat")]:
 for i in range(8):
    with np.load(f"{path}/profile{i}.npz") as h,np.load(f"{path}/surface{i}.npz") as s:
        assert s["fields"][6]=="total_precipitation"
        assert np.array_equal(h["t"],s["t"])
        g=x[x.utc.isin(pd.DatetimeIndex(s["t"]))]
        t=s["t"].searchsorted(g.utc.to_numpy("datetime64[h]"))
        y=(g.lat.values-h["lat"][0])*4
        z=(g.lon.values-h["lon"][0])*4
        iy,iz=y.astype(int),z.astype(int)
        rain=s["v6"]
        value=sum((1-abs(y-iy-a))*(1-abs(z-iz-b))*rain[t,iy+a,iz+b] for a in [0,1] for b in [0,1])
        x.loc[g.index,"rain"]=np.log1p(1000*np.maximum(0,value))
assert x.rain.notna().all()
print("symbols",x.symbol.value_counts(),x.rain.describe())
def norm(q):
    return q/q.sum(-1,keepdims=True)
def infer(B,error):
    # Emission columns are normal, wet low visibility, fog, unresolved low visibility.
    # Last column 1 marginalizes missing hours.
    emission=np.array([[1,0,0,0,1],[0,.90-error,error,.10,1],[0,error,.90-error,.10,1]])
    L=emission.T[B.to_numpy(dtype=int)]
    A=np.array([[.97,.02,.01],[.32,.64,.04],[.32,.04,.64]])
    pi=np.array([.96,.02,.02])
    for step in range(50):
        F=np.empty_like(L);R=np.ones_like(L)
        F[:,0]=norm(pi*L[:,0])
        for j in range(1,24): F[:,j]=norm((F[:,j-1]@A)*L[:,j])
        for j in range(22,-1,-1):R[:,j]=norm((L[:,j+1]*R[:,j+1])@A.T)
        J=F[:,:-1,:,None]*A*(L[:,1:]*R[:,1:])[:,:,None,:]
        J/=J.sum((2,3),keepdims=True)
        new=norm(J.sum((0,1))+.5)
        if np.max(abs(new-A))<1e-7:break
        A=new
        pi=norm(J[:,0].sum((0,2))+.5)
    assert np.max(abs(new-A))<1e-6 and np.allclose(J.sum((2,3)),1)
    return J,A,step
def soft(X,weights):
    # Fractional replication for multinomial regression, L2 fixed.
    n=len(weights)
    scaler=StandardScaler().fit(X[:n])
    v=scaler.transform(X)
    w=weights.ravel()
    keep=w>0
    m=LogisticRegression(C=.1,max_iter=500,tol=1e-7)
    m.fit(np.repeat(v[:n],3,axis=0)[keep],np.tile(np.arange(3),n)[keep],sample_weight=w[keep])
    assert len(m.classes_)==3
    return m.predict_proba(v)

cols="raw adaptive morning logq logq0 logeps dryLoss LW SW speed advect logupwind".split()
prev="lagRH logq0 morning".split()
trans=[]
def fit(g,test,split,err=0.01):
    idx=blocks.index
    B=blocks[(idx.get_level_values("year")==g.year.iloc[0]) & idx.get_level_values("station").isin(g.station.unique())]
    assert not set(B.index.get_level_values("year"))&set(test.year)
    if split=="spaceyear":assert not set(B.index.get_level_values("station"))&set(test.station)
    J,A,step=infer(B,err)
    bi=B.index.get_indexer(pd.MultiIndex.from_frame(g[["station","year","day"]]))
    assert min(bi)>=0
    W=J[bi,g.slot.values-1]
    for i,row in enumerate(A):trans.append([split,test.year.iloc[0],test.station.iloc[0] if split=="spaceyear" else "all",err,step,i,*row])
    D=pd.concat([g,test])
    previous=soft(D[prev],W.sum(2))
    ans={}
    for name,features in [("hmm",cols+["rain"]),("noRain",cols)]:
        if err!=.01 and name!="hmm":continue
        P=np.stack([soft(D[features],W[:,k]) for k in range(3)],axis=1)
        pred=np.einsum("ni,nij->nj",previous,P)
        assert np.allclose(pred.sum(axis=1),1)
        ans[name]=pred[:,2]
        if name=="hmm":
            ans["wet"]=pred[:,1]
            ans["onset"]=P[:,0,2]
            ans["stay"]=P[:,2,2]
            ans["fromWet"]=P[:,1,2]
            ans["direct"]=soft(D[features],W.sum(1))[:,2]
    good=g.fog.notna()
    scale=StandardScaler().fit(g.loc[good,cols+["rain"]])
    ans["binaryRain"]=LogisticRegression(C=.1,max_iter=500).fit(scale.transform(g.loc[good,cols+["rain"]]),g.loc[good,"fog"]).predict_proba(scale.transform(D[cols+["rain"]]))[:,1]
    return ans

rows=[];sites=[];states=[]
for split in ["spaceyear","year"]:
    pred=x[["station","utc","year","symbol","fog","prior","rain"]].copy()
    for _,test in x.groupby(["year","station"] if split=="spaceyear" else ["year"]):
        g=x[x.year.ne(test.year.iloc[0])]
        if split=="spaceyear":g=g[g.station.ne(test.station.iloc[0])]
        a=fit(g,test,split)
        a["sens"]=fit(g,test,split,.05)["hmm"]
        for k,val in a.items():
            pred.loc[test.index,k]=val[len(g):]
            neg=val[:len(g)][g.fog.eq(0).values]
            cut=np.sort(neg)[-1-int(.01*len(neg))]
            pred.loc[test.index,k+"_hit"]=(val[len(g):]>cut).astype(int)
    assert pred.hmm.notna().all()
    pred.to_csv(out/f"{split}_all.csv",index=False)
    refs=pd.read_csv(f"base/{split}.csv",parse_dates=["utc"])
    keys=["raw","adaptive","two","single","vis","binaryRain","direct","noRain","hmm","sens"]
    base=["raw","adaptive","two","single","vis"]
    z=pred.merge(refs[["station","utc",*base,*[k+"_hit" for k in base]]],on=["station","utc"],validate="1:1")
    assert len(z)==pred.fog.notna().sum()
    z.to_csv(out/f"{split}.csv",index=False)
    for panel,stations in [("peaks",["Aso","Unzen"]),("five",x.station.unique())]:
        d=z[z.station.isin(stations)]
        d=d[d.groupby("utc").station.transform("size")==len(stations)]
        assert len(d)==(2484 if panel=="peaks" else 6080)
        for state,sub in [("prior_clear",d[d.prior.eq(0)]),("prior_fog",d[d.prior.eq(1)]),("uncertain",d[d.prior.isna()]),("complete",d[d.prior.notna()]),("wet_control",pred[pred.station.isin(stations)&pred.symbol.isin([1,2])])]:
            truth=sub.symbol.eq(2)
            for k in (["hmm","noRain","direct","binaryRain"] if state=="wet_control" else ["two","hmm","direct","binaryRain"]):
                states.append([split,panel,state,k,len(sub),truth.sum(),average_precision_score(truth,sub[k]),roc_auc_score(truth,sub[k])])
        for yr,g in [("all",d),*d.groupby("year")]:
            y=g.fog.eq(1)
            for k in keys:
                v=g[k]
                flag=g[k+"_hit"].eq(1)
                rate=v if k not in ("adaptive","raw") else flag.astype(float)
                h=g.assign(rate=rate).groupby("station")[["fog","rate"]].mean()
                for st,r in h.iterrows():
                    sel=g.station.eq(st)
                    sites.append([split,panel,yr,k,st,100*r.fog,100*r.rate,int((flag&sel).sum()),int((flag&sel&y).sum())])
                cut=v[~y].nlargest(int((g.raw.ge(95)&~y).sum())+1).iloc[-1]
                rows.append(dict(split=split,panel=panel,year=yr,model=k,n=len(g),p=y.sum(),
                     tp=(y&flag).sum(),fp=(~y&flag).sum(),AP=average_precision_score(y,v),
                     AUC=roc_auc_score(y,v),rho=h.fog.rank().corr(h.rate.rank()),mae=100*(h.rate-h.fog).abs().mean(),
                     aso=100*h.rate.Aso,unzen=100*h.rate.Unzen,matchedTP=(y&(v>cut)).sum(),matchedFP=(~y&(v>cut)).sum()))
r=pd.DataFrame(rows)
print(r[(r.year=="all")&(r.split=="spaceyear")].to_string(index=False))
r.to_csv(out/"scores.csv",index=False)
pd.DataFrame(states,columns="split panel state model n fog AP AUC".split()).to_csv(out/"events.csv",index=False)
pd.DataFrame(sites,columns="split panel year model station observed predicted flags hits".split()).to_csv(out/"sites.csv",index=False)
pd.DataFrame(trans,columns="split year heldout error iterations state to_normal to_wet to_fog".split()).to_csv(out/"transitions.csv",index=False)
