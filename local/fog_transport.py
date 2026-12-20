"""Kyushu optical range and fog attribution. No observed visibility at inference."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
out=Path("out")
out.mkdir(exist_ok=True)
keys=["station","utc"]
d=pd.read_csv("prior/all.csv",parse_dates=["utc"])
assert len(d)==7286
import rasterio,subprocess
from functools import lru_cache
@lru_cache(None)
def tile(i,j):
    name=f"Copernicus_DSM_COG_30_N{i:02d}_00_E{j:03d}_00_DEM"
    path=name+".tif"
    if not Path(path).exists():
        subprocess.run(["curl","-fsSL","--retry","4",f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{path}","-o",path],check=True)
    with rasterio.open(path) as src:
        return src.read(1),~src.transform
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
        col,row=inv*(x[sel],y[sel])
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
cols="seconds crest descent clearance fractionMin liquidPath deficit dryBudget".split()
for year,path in [(2008,"prof"),(2013,"repeat")]:
 for part in range(8):
    with np.load(f"{path}/profile{part}.npz") as m,np.load(f"water/water{year}_{part}.npz") as b,np.load(f"air/air{year}_{part}.npz") as a,np.load(f"wind/wind{year}_{part}.npz") as wfile:
        for k in ["t","levels","lat","lon"]:
            assert np.array_equal(m[k],wfile[k]) and np.array_equal(m[k],a[k]) and np.array_equal(m[k],b[k])
        g=d[d.utc.isin(pd.DatetimeIndex(m["t"]))]
        t=m["t"].searchsorted(g.utc.to_numpy("datetime64[h]"))
        def at(lon,lat,arr):
            y=(lat-m["lat"][0])*4
            x0=(lon-m["lon"][0])*4
            i,j=y.astype(int),x0.astype(int)
            assert min(y.min(),x0.min())>=0 and i.max()+1<len(m["lat"]) and j.max()+1<len(m["lon"])
            r=0.
            for di in (0,1):
                for dj in (0,1):
                    w=(1-abs(y-i-di))*(1-abs(x0-j-dj))
                    r=r+w.reshape((-1,)+(1,)*(arr.ndim-3))*arr[t,:,i+di,j+dj]
            return r
        X,Y=g.lon.values,g.lat.values

        data=np.concatenate([m["data"],b["cloud"][:,:1],a["air"],wfile["wind"]],axis=1)
        vals=at(X,Y,data)[:,:,::-1]
        H=g.dem.values+2
        local=interp(vals,H)
        u,v=local[5:7]
        speed=np.hypot(u,v)
        xx,yy,D,ridge=relief(X,Y,u,v)
        assert np.allclose(ridge[:,0],g.dem,atol=.1)
        up=at(xx,yy,data)[:,:,::-1]
        # Source candidates: lowest available air above upwind terrain and summit-level air.
        low=interp(up,np.maximum(ridge[:,-1]+2,up[:,0,0]))
        high=interp(up,np.maximum(H,low[0]))
        assert np.allclose(high[:5].T,g[["zA","cA","lA","tA","vA"]],atol=1e-6)
        seconds=D/np.maximum(.01,speed)
        line=np.linspace(H,high[0],115).T
        over=(ridge+2-line).clip(0)
        crest=np.maximum(high[0],ridge.max(axis=1)+2)
        # 19 bins of 6 terrain steps. Sample atmospheric properties at midpoints.
        cf=[]; liquid=[]; deficits=[]
        for j in range(19):
            k=6*j+3
            r=k/114
            prof=at(X+r*(xx-X),Y+r*(yy-Y),data)[:,:,::-1]
            h=np.maximum(line[:,k],ridge[:,k-3:k+4].max(axis=1)+2)
            Z,C,L,T,V=interp(prof,h)[:5]
            cf.append(C.clip(0,1))
            liquid.append((C>=.01)&(L>=1e-7))
            deficits.append((sat(T,Z)-1000*V).clip(0)*(1-C.clip(0,1)))
        deficit=np.mean(deficits,axis=0)
        dry=deficit*(1-np.exp(-seconds/7200))
        d.loc[g.index,cols]=np.column_stack([seconds,crest,crest-H,over.max(axis=1),np.min(cf,axis=0),np.mean(liquid,axis=0),deficit,dry])
assert np.isfinite(d[cols]).all().all()
assert (d.descent>=-1e-5).all()
d["continuity"]=np.minimum(1,d.fractionMin/d.cA.clip(lower=.01))*d.liquidPath
d[keys+cols+["dem","continuity","cA","zA","dist","speed"]].to_csv(out/"paths.csv",index=False)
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
        for k,evap,fall in [("replay",0,0),("loss",1,0),("lee",0,1),("both",1,1),("mild",.5,.5),("hard",2,1.5)]:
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
    for k,basekey,connected in [("replay","replay",False),("link","replay",True),("evap","loss",False),("lee","lee",False),("linkEvap","loss",True),("noLink","both",False),("noEvap","lee",True),("transport","both",True),("mild","mild",True),("hard","hard",True)]:
        keep=d.continuity.to_numpy()[:,None] if connected else 1.
        for n,x,y in zip(["opt","km","p"],cloud[basekey],clear[basekey]):
            outside=d.rain_km.to_numpy()[:,None] if n=="km" else 0.
            d[n+"_"+k]=avg(keep*x+(1-keep)*outside,y).ravel()
distribution("path","A",1,1)
assert np.allclose(d.opt_replay,d.opt_horizontal,atol=1e-5)
assert (d.opt_transport<=d.opt_horizontal+1e-5).all()
models={k:["raw","opt_"+k,"rain_opt"] for k in ["link","evap","lee","linkEvap","noLink","noEvap","transport","mild","hard"]}
d["physicalPath"]=d.p_transport
d["physicalPath_hit"]=d.p_transport.ge(.5).astype(int)
for (_,year),t in d.groupby(["station","year"]):
    g=d[(d.year!=year)&(d.station!=t.station.iloc[0])&d.symbol.isin([0,1,2])]
    for name,cols in models.items():
        scale=StandardScaler().fit(g[cols])
        X=scale.transform(g[cols])
        m=LogisticRegression(C=.1,max_iter=500).fit(X,g.symbol)
        assert list(m.classes_)==[0,1,2]
        neg=np.sort(m.predict_proba(X[g.symbol.eq(0)])[:,2])
        p=m.predict_proba(scale.transform(t[cols]))[:,2]
        d.loc[t.index,name]=p
        d.loc[t.index,name+"_hit"]=(p>neg[-1-int(.01*len(neg))]).astype(int)
assert d[list(models)].notna().all().all()
d.to_csv(out/"all.csv",index=False)
ref=pd.read_csv("prior/spaceyear.csv",parse_dates=["utc"])
refs=["two","adaptive","raw"]
z=d.merge(ref[keys+refs+[k+"_hit" for k in refs]],on=keys,validate="1:1",suffixes=("_rh",""))
assert len(z)==d.fog.notna().sum() and np.allclose(z.raw_rh,z.raw)
z.to_csv(out/"spaceyear.csv",index=False)
rows=[];sites=[];ranges=[];wet=[]
for panel,stations in [("mountains",["Aso","Unzen"]),("five",d.station.unique()),("Unzen",["Unzen"]),("Aso",["Aso"])]:
    a=d[d.station.isin(stations)&d.low.notna()&d.metres.lt(999999)]
    for k in ["km10","km_horizontal","km_inflow","km_link","km_linkEvap","km_transport"]:
        for label,s in [("all",a),("fog",a[a.symbol==2]),("precip",a[a.symbol==1]),("warm",a[a["2m_temperature"]>=275.15])]:
            y=s.metres/1000
            ranges.append([panel,label,k,len(y),y.mean(),s[k].mean(),(s[k]-y).abs().mean(),(s[k]-y).abs().median(),(s[k]<1).sum(),ap(y<1,-s[k]) if (y<1).nunique()>1 else np.nan])
    w=a[a.symbol.isin([1,2])]
    for k in ["split10","terrain","slope","horizontal","equal","inflow"]:
        wet.append([panel,k,(w.symbol==2).sum(),(w.symbol==1).sum(),w.loc[w.symbol==2,k+"_hit"].sum(),w.loc[w.symbol==1,k+"_hit"].sum(),auc(w.symbol==2,w[k])])
    if panel in ("Unzen","Aso"):continue
    e=z[z.station.isin(stations)]
    e=e[e.groupby("utc").station.transform("size")==len(stations)]
    assert len(e)==(2484 if panel=="mountains" else 6080)
    for year,g in [("all",e),*e.groupby("year")]:
        for k in refs+["split10","terrain","horizontal","inflow",*models,"physicalPath"]:
            y=g.fog.eq(1)
            flag=g[k+"_hit"].eq(1)
            p=flag.astype(float) if k in ["adaptive","raw"] or k.startswith("physical") else g[k]
            if k=="physicalPath":p=g[k]
            f=g.assign(p=p).groupby("station")[["fog","p"]].mean()*100
            for st,v in f.iterrows():
                mask=g.station.eq(st)
                sites.append([panel,year,k,st,v.fog,v.p,(mask&flag).sum(),(mask&flag&y).sum()])
            rows.append([panel,year,k,len(g),y.sum(),ap(y,g[k]),auc(y,g[k]),f.fog.rank().corr(f.p.rank()),(f.p-f.fog).abs().mean(),f.p.Unzen,(flag&y).sum(),(flag&~y).sum()])
for file,data,header in [
    ("scores",rows,"panel year model n fog AP AUC rho mae unzen tp fp"),
    ("sites",sites,"panel year model station observed predicted flags hits"),
    ("visibility",ranges,"panel subset model n observed_km predicted_km mae_km medae_km below1 lowAP"),
    ("attribution",wet,"panel model fog precip fog_hits precip_false AUC")]:
    tab=pd.DataFrame(data,columns=header.split())
    tab.to_csv(out/(file+".csv"),index=False)
    if file=="scores":print(tab[tab.year=="all"].to_string(index=False))



d.groupby(["station","symbol"]).agg(n=("utc","size"),seconds=("seconds","mean"),path=("liquidPath","mean"),continuity=("continuity","mean"),deficit=("dryBudget","mean"),drop=("descent","mean"),before=("p_horizontal","mean"),after=("p_transport","mean"),old=("horizontal_hit","sum"),hits=("transport_hit","sum")).to_csv(out/"losses.csv")
