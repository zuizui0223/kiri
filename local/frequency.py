"""Separate within-station fog timing from external spatial calibration."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logit,expit
from scipy.optimize import brentq,minimize
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
out=Path("out");out.mkdir(exist_ok=True)
src=Path("cal")
import rasterio,subprocess
from functools import lru_cache
@lru_cache(10)
def tile(i,j):
    name=f"Copernicus_DSM_COG_30_N{i:02d}_00_E{j:03d}_00_DEM"
    path=name+".tif"
    if not Path(path).exists():
        subprocess.run(["curl","-fsSL","--retry","4",f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{path}","-o",path],check=True)
    with rasterio.open(path) as src:
        return src.read(1),~src.transform

def terrain(x,y):
    # Central cell relative to concentric sampled disks, 100 m spacing.
    i,j=np.mgrid[-50:51,-50:51]
    r=np.hypot(i,j)*100
    X=x+j*100/(111320*np.cos(np.radians(y)))
    Y=y+i*100/111320
    a=np.zeros_like(X)
    ids=Y.astype(int)*1000+X.astype(int)
    for key in np.unique(ids):
        ii,jj=divmod(int(key),1000)
        arr,inv=tile(ii,jj)
        m=ids==key
        col,row=inv*(X[m],Y[m])
        a[m]=arr[np.clip(row.astype(int),0,arr.shape[0]-1),np.clip(col.astype(int),0,arr.shape[1]-1)]
    assert a.min()>-500
    h=a[50,50]
    return h,h-a[r<=1000].mean(),h-a[r<=5000].mean(),a[r<=5000].std()
def es(t):return 611.2*np.exp(17.67*(t-273.15)/(t-29.65))
def humidity(x,y):
    series=[]
    for times,arr in fields:
        i,j=(y-31)*4,(x-129)*4
        u,v=int(i),int(j)
        T,D=sum((1-abs(i-u-a))*(1-abs(j-v-b))*arr[:,:,u+a,v+b] for a in [0,1] for b in [0,1]).T
        series.append(pd.Series(np.minimum(100,100*es(D)/es(T)),index=times))
    ans=pd.concat(series).sort_index()
    assert len(ans)==1462 and ans.index.is_unique
    return ans
fields=[]
for path in sorted(src.glob("rh*.npz")):
    with np.load(path) as z:fields.append((pd.to_datetime(z["t"]),z["arr"].astype(float)))
assert len(fields)==16
cal=[]
for first in sorted(src.glob("2008_*.csv")):
    second=src/first.name.replace("2008","2013")
    if not second.exists():continue
    a=pd.concat([pd.read_csv(f) for f in [first,second]],ignore_index=True)
    x,y,alt=a[["LONGITUDE","LATITUDE","ELEVATION"]].median()
    if not (135<x<142.9 and 34<y<41.6 and 50<=alt<=2500):continue
    if a.LATITUDE.max()-a.LATITUDE.min()>.03 or a.LONGITUDE.max()-a.LONGITUDE.min()>.03:continue
    vis=a.VIS.astype(str).str.split(",")
    aw=a.AW1.astype(str).str.split(",")
    metres=pd.to_numeric(vis.str[0],errors="coerce")
    valid=metres.lt(999999)&~vis.str[1].isin(["2","3","6","7"])
    fog=pd.to_numeric(aw.str[0],errors="coerce").between(30,35)&~aw.str[1].isin(["2","3","6","7"])
    pos=valid&(metres<1000)&fog
    ok=pos|(valid&(metres>=1000)&~fog)
    if a.DATE.duplicated().any() or ok.groupby(a.DATE.str[:4]).sum().min()<450:continue
    cal.append([first.stem.split("_")[1],a.NAME.iloc[0],x,y,alt,int(ok.sum()),int(pos.sum())])
external=pd.DataFrame(cal,columns="station name lon lat alt n fog".split())
print(external.to_string(index=False))
assert len(external)>=5 and external.fog.sum()>0
d=pd.read_csv("prior/all.csv",parse_dates=["utc"])
test=d.groupby("station")[["lon","lat"]].first().reset_index()
assert test.lon.max()<132 and len(test)==5 and len(d)==7286
s=pd.concat([external,test],ignore_index=True)
for i,row in s.iterrows():
    x,y=row.lon,row.lat
    rh=humidity(x,y)
    s.loc[i,["dem","tpi1","tpi5","rough"]]=terrain(x,y)
    s.loc[i,"sat"]=(rh.ge(95).sum()+.5)/(len(rh)+1)
    if row.station in test.station.values:
        sub=d[d.station==row.station]
        s.loc[i,"rh_mae"]=np.abs(rh.reindex(sub.utc).values-sub.raw.values).mean()
s.to_csv(out/"stations.csv",index=False)
train=s.n.notna()
def fit(features,mask=train,penalty=10.):
    n=s.n[mask].to_numpy()
    y=s.fog[mask].to_numpy()
    X=s[features].to_numpy()
    X=((X-X[mask].mean(axis=0))/np.maximum(X[mask].std(axis=0),1)).clip(-3,3)
    X=np.column_stack([np.ones(len(s)),X])
    offset=logit(s.sat.values)
    def fun(b):
        v=(offset+X@b)[mask]
        return (n*np.logaddexp(0,v)-y*v).sum()+penalty/2*(b[1:]**2).sum(),X[mask].T@(n*expit(v)-y)+penalty*np.r_[0,b[1:]]
    ans=minimize(fun,np.zeros(X.shape[1]),jac=True,method="BFGS")
    assert np.linalg.norm(ans.jac)<.001
    print(features,penalty,ans.x)
    return expit(offset+X@ans.x)
features=["tpi1","tpi5","rough"]
s["satCal"]=fit([])
s["spatial"]=fit(features)
s["strong"]=fit(features,penalty=40)
s["weak"]=fit(features,penalty=2.5)
s["constant"]=s.fog.sum()/s.n.sum()
s["direct"]=s.sat
for reg,mask in [("north",train&(s.lat>=37)),("central",train&(s.lat<37))]:
    if mask.sum()>=3 and s.fog[mask].sum()>0:s[reg]=fit(features,mask)
s.to_csv(out/"calibration.csv",index=False)
print(s.tail().to_string(index=False))
models=[k for k in ["constant","direct","satCal","spatial","weak","strong","north","central"] if k in s]
for st,g in d.groupby("station"):
    v=logit(g.lee.to_numpy().clip(1e-12,1-1e-12))
    for k in models:
        target=s.loc[s.station.eq(st),k].item()
        shift=brentq(lambda b:expit(v+b).mean()-target,-50,50)
        p=expit(v+shift)
        assert abs(p.mean()-target)<1e-9 and np.array_equal(np.argsort(p),np.argsort(v))
        d.loc[g.index,k]=p
d[["station","utc","lee",*models]].to_csv(out/"predictions.csv",index=False)
z=pd.read_csv("prior/spaceyear.csv",parse_dates=["utc"])
z=z[["station","utc","fog","raw","horizontal","lee","inflow"]].merge(d[["station","utc",*models]],on=["station","utc"],validate="1:1")
scores=[];sites=[];intervals=[]
def compare(g,panel):
    rng=np.random.default_rng(89)
    _,ix=np.unique(g.utc.dt.strftime("%Y-%m"),return_inverse=True)
    assert len(np.unique(ix))==24
    w=np.column_stack([rng.multinomial(12,np.ones(12)/12,3000) for i in range(2)])
    def total(a):return w@np.bincount(ix,weights=a,minlength=24)
    y=g.fog
    def bap(v):
        res=0.
        for k in np.unique(v[y==1]):
            res+=total(y*(v==k))*total(y*(v>=k))/np.maximum(1,total(v>=k))
        return res/total(y)
    def ratio(a):
        return pd.DataFrame({st:total(a*(g.station==st))/total(g.station==st) for st in g.station.unique()})
    obs=ratio(y)
    def calc(k):
        p=ratio(g[k])
        return dict(AP=bap(g[k]),UnzenAbs=100*(p.Unzen-obs.Unzen).abs(),MAE=100*(p-obs).abs().mean(axis=1),rho=p.rank(axis=1).corrwith(obs.rank(axis=1),axis=1))
    m=calc("spatial")
    for ref in ["lee","horizontal","satCal","constant"]:
        for k,a in calc(ref).items():
            q=m[k]-a
            intervals.append([panel,ref,k,np.isfinite(q).sum(),*np.nanquantile(q,[.025,.975])])
for panel,st in [("mountains",["Aso","Unzen"]),("five",test.station.tolist())]:
    e=z[z.station.isin(st)]
    e=e[e.groupby("utc").station.transform("size")==len(st)]
    assert len(e)==(2484 if panel=="mountains" else 6080)
    compare(e,panel)
    for year,g in [("all",e),*e.groupby(e.utc.dt.year)]:
        y=g.fog.eq(1)
        budget=int((~y&g.raw.ge(95)).sum())
        for k in ["raw","horizontal","lee","inflow",*models]:
            h=g[k]>g.loc[~y,k].nlargest(budget+1).min()
            p=g.raw.ge(95).astype(float) if k=="raw" else g[k]
            f=g.assign(p=p).groupby("station")[["fog","p"]].mean()*100
            for station,r in f.iterrows():
                a=g.station.eq(station)
                sites.append([panel,year,k,station,r.fog,r.p,(h&a&y).sum(),(h&a&~y).sum(),ap(y[a],g.loc[a,k]) if y[a].any() else np.nan])
            scores.append([panel,year,k,len(g),y.sum(),ap(y,g[k]),auc(y,g[k]),f.fog.rank().corr(f.p.rank()),(f.p-f.fog).abs().mean(),f.p.Unzen,(h&y).sum(),(h&~y).sum(),((p-y.astype(float))**2).mean()])
for f,x,cols in [("sites",sites,"panel year model station observed predicted matchedTP matchedFP AP"),("scores",scores,"panel year model n fog AP AUC rho mae unzen matchedTP matchedFP brier"),("intervals",intervals,"panel ref metric valid low high")]:
    tab=pd.DataFrame(x,columns=cols.split())
    tab.to_csv(out/(f+".csv"),index=False)
    if f=="scores":print(tab[tab.year=="all"].to_string(index=False))
