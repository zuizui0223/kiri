"""Frozen Kyushu horizontal/lee probabilities for the independent Mekong panel."""
import numpy as np,pandas as pd
from scipy.special import logit,expit,softmax
from scipy.optimize import brentq
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
from pathlib import Path
from functools import lru_cache
out=Path("out");out.mkdir(exist_ok=True)
loc=pd.read_csv("stations/new_sites.csv")
w=pd.read_csv("local/china_weights.csv")
missing=set()
@lru_cache(None)
def tile(i,j):
    file=Path(f"frozen/tile{i}_{j}.npz")
    if not file.exists():
        tiles=pd.read_csv("terrain/tiles.csv")
        assert len(tiles[(tiles.lat==i)&(tiles.lon==j)&(~tiles.present)])==1,(i,j)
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
print("No-land tiles",missing)
a=pd.concat(frames,ignore_index=True).sort_values(["station","utc"]).reset_index(drop=True)
assert a.groupby("station").size().eq(1462).all() and not a.duplicated(["station","utc"]).any()
assert np.isfinite(a[["raw","rain_opt","opt_horizontal","opt_lee"]]).all().all()

for k,weights in w.groupby("model"):
    X=np.column_stack([np.ones(len(a)),a[["raw","opt_"+k,"rain_opt"]]])
    probs=[]
    for _,coef in weights.groupby(["year","left"]):
        beta=coef.sort_values("state")[["intercept","raw","opt","rain"]].values
        probs.append(softmax(X@beta.T,axis=1)[:,2])
    assert len(probs)==10
    a[k]=np.mean(probs,axis=0)
a.to_csv(out/"transport.csv.gz",index=False)
