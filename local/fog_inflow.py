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

cols="zL cL lL tL vL zA cA lA tA vA dist speed wms N2 shield align weight noShield noStable noOmega zsource".split()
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
        ref=interp(up,np.maximum(low[0]+150,high[0]))
        def vel(p):
            return -p[7]*287.05*p[3]/(9.80665*pressure(p[0]))
        wms=.5*(vel(local)+vel(high))
        travel=D/np.maximum(speed,.01)
        th=theta(local[3],local[0])
        th0=theta(low[3],low[0])
        N2=9.80665/th0*(theta(ref[3],ref[0])-th0)/np.maximum(ref[0]-low[0],1)
        rise=np.maximum(H-low[0],0)
        along=(u*low[5]+v*low[6])/np.maximum(speed,.01)
        align=np.clip(along/np.maximum(np.hypot(low[5],low[6]),.1),0,1)
        # Ridge protrusion above the straight path, excluding the two endpoints.
        line=H[:,None]+(low[0]-H)[:,None]*np.linspace(0,1,ridge.shape[1])
        shield=np.maximum(0,(ridge-line)[:,1:-1].max(axis=1))
        def weight(stable=True,block=True,vertical=True):
            energy=np.maximum(N2,0)*(rise/np.maximum(along,1))**2 if stable else 0
            obstacle=shield/150 if block else 0
            target=H-(wms*travel if vertical else 0)
            def cost(p):
                return .5*((theta(p[3],p[0])-th)/3)**2+.5*((p[0]-target)/400)**2
            odds=align*np.minimum(1,speed/2)*np.exp(np.clip(cost(high)-cost(low)-.5*energy-obstacle,-40,20))
            return np.where(rise>0,odds/(1+odds),0)
        f=weight()
        d.loc[g.index,cols]=np.column_stack([low[:5].T,high[:5].T,D,speed,wms,N2,shield,align,f,weight(block=False),weight(stable=False),weight(vertical=False),low[0]*f+high[0]*(1-f)])
assert np.isfinite(d[cols]).all().all()
assert d.weight.between(0,1).all() and d.zsource.between(d.zL-1e-6,d.zA+1e-6).all()
d[keys+cols+["dem","raw","br","rain_opt","symbol","year"]].to_csv(out/"inputs.csv",index=False)
K=-np.log(.05)
def pressure(z):
    return 101325*np.exp(-z/8430)
def sat(t,z):
    e=611.2*np.exp(17.67*(t-273.15)/(t-29.65))
    return 622*e/(pressure(z)-.378*e)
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
    d["errV_"+key]=(avg(va,vb)-v).ravel()
    d["errL_"+key]=(avg(la,np.zeros_like(la))-l).ravel()
    d["errF_"+key]=(avg(la>0,np.zeros_like(la))-f).ravel()
    dz=shift*((d.dem.to_numpy()[:,None]+2)-z)
    rain=d.br.to_numpy()[:,None]
    def adjust(T,V,L):
        dry=T-.0098*dz
        total=V+L
        # Liquid interval from complete evaporation to complete condensation.
        lo=np.zeros_like(total)
        hi=total
        for i in range(25):
            mid=(lo+hi)/2
            wet=total-mid>sat(dry+2.49*(mid-L),z+dz)
            lo=np.where(wet,mid,lo)
            hi=np.where(wet,hi,mid)
        rho=pressure(z+dz)/(287.05*(dry+2.49*(lo-L)))
        beta=150*rho*lo
        km=K/(K/50+rain+beta)
        return (lo>1e-5,(km<1)&(beta>rain),np.log1p(beta),km)
    for name,x,y in zip(["sat","p","opt","km"],adjust(a,va,la),adjust(b,vb,0)):
        d[name+"_"+key]=avg(x,y).ravel()
distribution("slope","L",1,1)
distribution("horizontal","A",1,1)
for k,w in dict(inflow=d.weight,equal=.5,openRidge=d.noShield,neutral=d.noStable,zeroW=d.noOmega).items():
    for n in ["opt","km","sat","p"]:
        d[n+"_"+k]=w*d[n+"_slope"]+(1-w)*d[n+"_horizontal"]
models={k:["raw","opt_"+k,"rain_opt"] for k in ["slope","horizontal","equal","inflow","openRidge","neutral","zeroW"]}
models["augmented"]=["raw","fog_opt10","rain_opt","opt_inflow"]
d["physicalMix"]=d.p_inflow
d["physicalMix_hit"]=d.p_inflow.ge(.5).astype(int)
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
    for k in ["km10","km_terrain","km_slope","km_horizontal","km_equal","km_inflow"]:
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
        for k in refs+["ground","split10","terrain","aloft",*models,"physicalMix"]:
            y=g.fog.eq(1)
            flag=g[k+"_hit"].eq(1)
            p=flag.astype(float) if k in ["adaptive","raw"] or k.startswith("physical") else g[k]
            if k=="physicalMix":p=g[k]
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


d.groupby(["station","symbol"]).agg(n=("utc","size"),speed=("speed","mean"),dist=("dist","mean"),vertical=("wms","mean"),stability=("N2","mean"),shield=("shield","mean"),weight=("weight","mean"),open_weight=("noShield","mean"),neutral_weight=("noStable","mean"),zero_weight=("noOmega","mean"),low=("zL","mean"),high=("zA","mean"),source=("zsource","mean"),physical=("p_inflow","mean")).to_csv(out/"sources.csv")
