"""Out-of-region test of fixed Kyushu lee model with saturation-only frequency."""
import numpy as np,pandas as pd
from scipy.special import logit,expit,softmax
from scipy.optimize import brentq
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
from pathlib import Path
from functools import lru_cache
out=Path("out");out.mkdir(exist_ok=True)
loc=pd.read_csv("frozen/sites.csv")
w=pd.read_csv("frozen/weights.csv")
missing=set()
@lru_cache(None)
def tile(i,j):
    file=Path(f"frozen/tile{i}_{j}.npz")
    if not file.exists():
        missing.add((i,j))
        return np.zeros((1,1)),None
    with np.load(file) as s:return s["data"],s["inv"]
def relief(X,Y,U,V):
    # Actual distance bounded by 1 h travel.
    D=np.minimum(10000,np.hypot(U,V)*3600)
    dx=-U/np.maximum(.001,np.hypot(U,V))*D/(111320*np.cos(np.radians(Y)))
    dy=-V/np.maximum(.001,np.hypot(U,V))*D/111320
    frac=np.linspace(0,1,115)
    x=X[:,None]+dx[:,None]*frac
    y=Y[:,None]+dy[:,None]*frac
    a=np.zeros_like(x)
    for key in np.unique(y.astype(int)*1000+x.astype(int)):
        i,j=divmod(int(key),1000)
        sel=(y.astype(int)==i)&(x.astype(int)==j)
        arr,inv=tile(i,j)
        if inv is None:continue
        col=inv[0]*x[sel]+inv[1]*y[sel]+inv[2]
        row=inv[3]*x[sel]+inv[4]*y[sel]+inv[5]
        a[sel]=arr[np.clip(row.astype(int),0,arr.shape[0]-1),np.clip(col.astype(int),0,arr.shape[1]-1)]
    assert np.isfinite(a).all() and a.min()>-500
    return X+dx,Y+dy,D,a
def interp(rows,z):
    return np.array([[np.interp(h,r[0],v) for v in r] for r,h in zip(rows,z)]).T
def theta(t,z):
    return t*(1e5/pressure(z))**.286
def pressure(z):
    return 101325*np.exp(-z/8430)

K=-np.log(.05)
def pressure(z):
    return 101325*np.exp(-z/8430)
def sat(t,z):
    e=611.2*np.exp(17.67*(t-273.15)/(t-29.65))
    return 622*e/(pressure(z)-.378*e)

def es(t):return 611.2*np.exp(17.67*(t-273.15)/(t-29.65))
def distribution(key,src,shift,width):
    z,f,l,t,v=[d[c+src].to_numpy()[:,None] for c in "zcltv"]
    f=f.clip(0,1)
    l=l.clip(0)*1000
    v=v.clip(0)*1000
    u=(np.arange(32)+.5)/32
    # Colder cloudy fraction, with symmetric within-component temperature variation.
    a=t-width*(1-f)+width*(u-.5)
    b=t+width*f+width*(u-.5)
    va=sat(a,z)
    cap=sat(b,z)
    target=v-f*va.mean(1,keepdims=True)
    r=(target/np.maximum((1-f)*cap.mean(1,keepdims=True),1e-10)).clip(0,1)
    # Water variation correlated with temperature, preserving weighted humidity.
    offset=(.5-u)*1.6
    offset=offset-(offset*cap).sum(1,keepdims=True)/cap.sum(1,keepdims=True)
    vb=cap*(r+np.minimum(r,1-r)*offset/np.maximum(1,abs(offset).max(1,keepdims=True)))
    la=np.divide(l,f,out=np.zeros_like(l),where=f>0)*(2*u)
    avg=lambda x,y:f*x.mean(1,keepdims=True)+(1-f)*y.mean(1,keepdims=True)
    assert np.allclose(avg(a,b),t) and np.all(vb<=cap+1e-7) and np.all(vb>=-1e-7)
    rain=d.br.to_numpy()[:,None]
    H=d.dem.to_numpy()[:,None]+2
    peak=d.crest.to_numpy()[:,None]
    def equilibrate(total,dry,height):
        lo=np.zeros_like(total)
        hi=total
        for i in range(25):
            mid=(lo+hi)/2
            wet=total-mid>sat(dry+2.49*mid,height)
            lo=np.where(wet,mid,lo)
            hi=np.where(wet,hi,mid)
        return lo
    def evolve(T,V,L):
        total=V+L
        # Liquid-water temperature changes only with height and irreversible fallout.
        base=T-2.49*L
        crestL=equilibrate(total,base-.0098*(peak-z),peak)
        sink=crestL*(1-np.exp(-(peak-z).clip(0)/500))
        results={}
        for k,evap,fall in [("replay",0,0),("lee",0,1)]:
            removed=np.minimum(crestL,sink*fall)
            dry=base-.0098*(H-z)+2.49*removed
            # Effective deficit of mixed-in air at constant liquid-water temperature.
            water=(total-removed-evap*d.dryBudget.to_numpy()[:,None]).clip(0)
            q=equilibrate(water,dry,H)
            rho=pressure(H)/(287.05*(dry+2.49*q))
            beta=150*rho*q
            km=K/(K/50+rain+beta)
            results[k]=[np.log1p(beta),km,((km<1)&(beta>rain)).astype(float)]
        return results
    cloud=evolve(a,va,la)
    clear=evolve(b,vb,0)
    for k,basekey,connected in [("horizontal","replay",False),("lee","lee",False)]:
        keep=d.continuity.to_numpy()[:,None] if connected else 1.
        for n,x,y in zip(["opt","km","p"],cloud[basekey],clear[basekey]):
            outside=d.rain_km.to_numpy()[:,None] if n=="km" else 0.
            d[n+"_"+k]=avg(keep*x+(1-keep)*outside,y).ravel()

frames=[]
for part in range(20):
    with np.load(f"met/met{part}.npz") as m:
        times=pd.DatetimeIndex(m["times"])
        air,surf=m["air"],m["surface"]
        points={tuple(p):i for i,p in enumerate(m["pts"])}
    d=loc.merge(pd.DataFrame(dict(utc=times)),how="cross")
    t=times.get_indexer(d.utc)
    def at(X,Y,arr):
        i,j=(4*Y).astype(int),(4*X).astype(int)
        r=0.
        for di in [0,1]:
            for dj in [0,1]:
                pos=np.array([points[p] for p in zip(i+di,j+dj)])
                wt=(1-abs(4*Y-i-di))*(1-abs(4*X-j-dj))
                vals=arr[t,:,pos]
                r=r+wt.reshape((-1,)+(1,)*(vals.ndim-1))*vals
        return r
    X,Y=d.LONGITUDE.values,d.LATITUDE.values
    T,D,R=at(X,Y,surf).T
    d["raw"]=np.minimum(100,100*es(D)/es(T))
    R=np.maximum(0,R*1000)
    d["rain_opt"]=np.log1p(1.1*(R/18)**.75)
    d["br"]=np.expm1(d.rain_opt)
    d["rain_km"]=K/(K/50+d.br)
    vals=at(X,Y,air)[:,:,::-1]
    dem=relief(X,Y,np.zeros_like(X),np.zeros_like(Y))[3][:,0]
    d["dem"]=dem
    H=dem+2
    u,v=interp(vals,H)[5:7]
    xx,yy,dist,ridge=relief(X,Y,u,v)
    up=at(xx,yy,air)[:,:,::-1]
    high=interp(up,np.maximum.reduce([H,ridge[:,-1]+2,up[:,0,0]]))
    d[["zA","cA","lA","tA","vA"]]=high[:5].T
    d["crest"]=np.maximum(high[0],ridge.max(axis=1)+2)
    d["dryBudget"]=0.
    distribution("path","A",1,1)
    frames.append(d[["station","region","utc","dem","raw","rain_opt","opt_horizontal","opt_lee"]])
    print("processed",part,len(d),flush=True)
print("missing ocean tiles",missing)
a=pd.concat(frames,ignore_index=True).sort_values(["station","utc"]).reset_index(drop=True)
assert a.groupby("station").size().eq(1462).all() and not a.duplicated(["station","utc"]).any()
assert np.isfinite(a[["raw","rain_opt","opt_horizontal","opt_lee"]]).all().all()
for (yr,k),weights in w.groupby(["year","model"]):
    ix=a.utc.dt.year.eq(yr)
    X=np.column_stack([np.ones(ix.sum()),a.loc[ix,["raw","opt_"+k,"rain_opt"]]])
    probs=[]
    for _,coef in weights.groupby("left"):
        beta=coef.sort_values("state")[["intercept","raw","opt","rain"]].values
        probs.append(softmax(X@beta.T,axis=1)[:,2])
    assert len(probs)==5
    a.loc[ix,k]=np.mean(probs,axis=0)
for st,g in a.groupby("station"):
    target=(g.raw.ge(95).sum()+.5)/(len(g)+1)
    v=logit(g.lee.to_numpy().clip(1e-12,1-1e-12))
    p=expit(v+brentq(lambda b:expit(v+b).mean()-target,-50,50))
    assert np.allclose(p.mean(),target) and np.array_equal(np.argsort(p),np.argsort(v))
    a.loc[g.index,"direct"]=p
    a.loc[g.index,"target"]=target
a.to_csv(out/"predictions.csv.gz",index=False)

# Reference labels are read only after prediction is complete.
obs=pd.read_csv("obs/obs.csv",parse_dates=["DATE"]).rename(columns={"DATE":"utc"})
b=a.merge(obs.drop(columns="region"),on=["station","utc"],validate="1:1")
bad=["2","3","6","7"]
def qc(key):
    v=b[key].astype(str).str.split(",")
    return pd.to_numeric(v.str[0],errors="coerce").where(~v.str[1].isin(bad))
vis=qc("VIS")
aw,mw=qc("AW1"),qc("MW1")
isfog=aw.between(30,35)|mw.between(41,49)
b["fog"]=np.where(vis.lt(1000)&isfog,1.,np.where(vis.between(1000,999998)&~isfog,0.,np.nan))
b["year"]=b.utc.dt.year
b["auto"]=aw.notna()
b["manual"]=mw.notna()
support=b.groupby(["station","year"]).agg(n=("fog","count"),positive=("fog","sum"),automatic=("auto","sum"),manual=("manual","sum")).reset_index()
support.to_csv(out/"coverage.csv",index=False)
good=support.groupby("station").n.min().ge(450)
auto=support.groupby("station").automatic.min().gt(0)&support.groupby("station").manual.max().eq(0)
b=b[b.station.isin(good[good].index)&b.fog.notna()].copy()
b.to_csv(out/"scored.csv.gz",index=False)
scores=[];sites=[];intervals=[]
models=["raw","horizontal","lee","direct"]
def summarize(g,panel,region,yr):
    y=g.fog
    f=g.groupby("station").agg(obs=("fog","mean"),n=("fog","size"),pos=("fog","sum"),name=("NAME","first"),alt=("ELEVATION","median"),target=("target","first"))
    for k in models:
        f[k]=g.assign(prob=g.raw.ge(95).astype(float) if k=="raw" else g[k]).groupby("station").prob.mean()
        r=f.obs.rank().corr(f[k].rank()) if len(f)>1 and f.obs.nunique()>1 and f[k].nunique()>1 else np.nan
        scores.append([panel,region,yr,k,len(f),len(g),int(y.sum()),ap(y,g[k]) if y.sum() else np.nan,auc(y,g[k]) if y.nunique()>1 else np.nan,r,100*(f[k]-f.obs).abs().mean(),100*f.obs.mean(),100*f[k].mean()])
    if yr=="all" and panel=="primary" and region!="all":
        for station,h in g.groupby("station"):
            u,v=[ap(h.fog,h[k]) if h.fog.sum() else np.nan for k in ["lee","direct"]]
            assert np.isclose(u,v,equal_nan=True)
            f.loc[station,"timing_AP"]=u
        sites.append(f.reset_index().assign(region=region))
    if yr=="all" and panel=="primary":
        # Paired month resampling for pooled detection, station resampling for geography.
        rng=np.random.default_rng(183)
        ix=np.unique(g.utc.dt.strftime("%Y-%m"),return_inverse=True)[1]
        assert ix.max()==23
        w=np.column_stack([rng.multinomial(12,np.ones(12)/12,2000) for _ in range(2)])
        def boot_ap(k):
            positives=np.unique(g.loc[g.fog.eq(1),k])
            if not len(positives):return np.full(len(w),np.nan)
            def masses(values):
                bins=np.searchsorted(positives,g[k],side="right")
                tab=np.bincount(bins*24+ix,weights=values,minlength=(len(positives)+1)*24).reshape(-1,24)
                return np.cumsum(tab[:0:-1],axis=0)[::-1]@w.T
            tp=masses(y)
            pred=masses(np.ones(len(y)))
            delta=tp-np.vstack([tp[1:],np.zeros(len(w))])
            return (delta*tp/np.maximum(1,pred)).sum(axis=0)/np.where(tp[0]>0,tp[0],np.nan)
        ids=rng.integers(0,len(f),(2000,len(f)))
        def res(k):return pd.DataFrame(f[k].values[ids])
        obs=res("obs")
        def metrics(k):
            q=res(k)
            return dict(AP=boot_ap(k),rho=q.rank(axis=1).corrwith(obs.rank(axis=1),axis=1),mae=100*(q-obs).abs().mean(axis=1))
        full=metrics("direct")
        for ref in ["lee","raw","horizontal"]:
            for key,val in metrics(ref).items():
                diff=np.asarray(full[key]-val)
                num=np.isfinite(diff).sum()
                intervals.append([region,ref,key,num,*(np.nanquantile(diff,[.025,.975]) if num else [np.nan,np.nan])])
earlier=set([47520,47570,47574,47575,47576,47582,47584,47585,47587,47588,47590,47592,47595,47597,47598,47600,47602,47604,47605,47606,47607,47610,47612,47615,47616,47617,47618,47620,47622,47624,47626,47629,47631,47636,47637,47638,47640,47646,47648,47649,47651,47653,47656,47684,47690])
for panel,frame in [("primary",b),("autoOnly",b[b.station.isin(auto[auto].index)]),("noKushiro",b[b.station!=47418]),("unseenCandidates",b[~b.station.isin(earlier)]),("elev100",b[b.ELEVATION>=100])]:
    for region,g in [("all",frame),*frame.groupby("region")]:
        if len(g):
            summarize(g,panel,region,"all")
            if panel=="primary":
                for yr,h in g.groupby("year"):summarize(h,panel,region,yr)
for region,g in b.groupby("region"):
    common=g[g.groupby("utc").station.transform("size")==g.station.nunique()]
    if len(common):summarize(common,"common",region,"all")
pd.concat(sites).to_csv(out/"sites.csv",index=False)
tab=pd.DataFrame(scores,columns="panel region year model stations n positive AP AUC rho mae observed predicted".split())
tab.to_csv(out/"scores.csv",index=False)
pd.DataFrame(intervals,columns="region ref metric valid low high".split()).to_csv(out/"intervals.csv",index=False)
print(tab[(tab.panel=="primary")&(tab.year=="all")].to_string(index=False))
