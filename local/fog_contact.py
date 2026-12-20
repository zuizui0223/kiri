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
import rasterio, subprocess
d=pd.read_csv("prior/all.csv",parse_dates=["utc"]).merge(pd.read_csv("base/predictors.csv",parse_dates=["utc"])[keys+["lat","lon"]],on=keys,validate="1:1")
assert len(d)==7286
for st,g in d.groupby("station"):
    x,y=g.lon.iloc[0],g.lat.iloc[0]
    name=f"Copernicus_DSM_COG_30_N{int(y):02d}_00_E{int(x):03d}_00_DEM"
    path=name+".tif"
    if not Path(path).exists():
        subprocess.run(["curl","-fsSL","--retry","4",f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{path}","-o",path],check=True)
    with rasterio.open(path) as src:
        h=float(next(src.sample([(x,y)]))[0])
        assert 0<h<2000
        d.loc[g.index,"dem"]=h
print(d.groupby("station")[["dem","height"]].first())
K=-np.log(.05)
bg=K/50
def profile(z,c,q,T,v,H,rh):
    assert np.all(np.diff(z)>0)
    c=c.clip(0,1)
    q=q.clip(0)*1000
    active=(c>=.01)&(q>=.0001)
    edges=np.r_[z[0]-(z[1]-z[0])/2,(z[1:]+z[:-1])/2,z[-1]+(z[-1]-z[-2])/2]
    start=np.flatnonzero(active&~np.r_[False,active[:-1]])
    stop=np.flatnonzero(active&~np.r_[active[1:],False])+1
    below=H<edges[0]
    # Continue only the lowest cloudy cell into unresolved terrain.
    found=[(i,j) for i,j in zip(start,stop) if (i==0 or edges[i]<=H) and H<edges[j]]
    at2=np.interp(H,z,q)*101325*np.exp(-H/8430)/(287.05*np.interp(H,z,T))
    if not found:return [at2,below,0,np.nan,np.nan,0,0,0,0,0,0,0]
    i,j=found[0]
    interp=lambda ar:np.interp(H,z,ar)
    f=max(interp(c),.005)
    L=interp(q)
    rho=101325*np.exp(-H/8430)/(287.05*interp(T))
    # Mix through up to 50 m, integrating saturation deficit over depth.
    depth=min(50.,edges[j]-H)
    h=H+depth*np.linspace(0.05,.95,10)
    temp=np.interp(h,z,T)
    def sat(t):
        e=611.2*np.exp(17.67*(t-273.15)/(t-29.65))
        return 622*e/(101325*np.exp(-h/8430)-.378*e)
    qs=sat(temp)
    deficit=np.maximum(0,qs-1000*np.interp(h,z,v))
    # Blend grid profile to 2 m RH and account for cooling by evaporation.
    w=np.clip(1-(h-H)/max(20.,z[0]-H),0,1)
    need=((1-w)*deficit+w*qs*max(0,1-rh/100))/(1+2.49*(sat(temp+.05)-sat(temp-.05))/.1)
    loss=need.mean()*depth/50
    inside=L/f
    return [at2,below,1,edges[i],edges[j],f,rho*L,rho*inside,rho*loss,*[rho*max(0,inside-s*loss) for s in (.5,1,2)]]
cols="at2 below_cell contact base_m top_m fraction grid inside demand weakL groundL strongL".split()
for year,path in [(2008,"prof"),(2013,"repeat")]:
 for part in range(8):
    with np.load(f"{path}/profile{part}.npz") as m,np.load(f"water/water{year}_{part}.npz") as b,np.load(f"air/air{year}_{part}.npz") as a:
        for k in ["t","levels","lat","lon"]:
            assert np.array_equal(m[k],a[k]) and np.array_equal(m[k],b[k])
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

        data=np.concatenate([m["data"],b["cloud"][:,:1],a["air"]],axis=1)
        vals=at(X,Y,data)[:,:,::-1]
        res=[]
        for (z,c,q,T,v),H,rh,old,priorq in zip(vals,g.dem+2,g.raw,g.height,g.q):
            assert np.isclose(np.interp(old+20,z,q)*1000,priorq,atol=1e-6)
            res.append(profile(z,c,q,T,v,H,rh))
        d.loc[g.index,cols]=np.asarray(res,float)
assert d.contact.notna().all() and (d.groundL<=d.inside).all()
assert np.allclose(d.fraction*d.inside,d.grid)
models={}
for k,L in dict(level=d.at2,gate=d.grid,cover=d.inside,ground=d.groundL,weak=d.weakL,strong=d.strongL,strict=d.groundL*(1-d.below_cell)).items():
    f=1 if k in ("level","gate") else d.fraction
    b=150*L
    d["km_"+k]=f*K/(bg+b+d.br)+(1-f)*d.rain_km
    d["opt_"+k]=f*np.log1p(b)
    d["p_"+k]=f*((bg+b+d.br>K)&(b>d.br))
    models[k]=["raw","opt_"+k,"rain_opt"]
d["physicalGround"]=d.p_ground
d["physicalGround_hit"]=(d.p_ground>=.5).astype(int)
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
    for k in ["km10","km_level","km_gate","km_cover","km_ground","km_weak","km_strong","km_strict"]:
        for label,s in [("all",a),("fog",a[a.symbol==2]),("precip",a[a.symbol==1]),("warm",a[a["2m_temperature"]>=275.15])]:
            y=s.metres/1000
            ranges.append([panel,label,k,len(y),y.mean(),s[k].mean(),(s[k]-y).abs().mean(),(s[k]-y).abs().median(),(s[k]<1).sum(),ap(y<1,-s[k]) if (y<1).nunique()>1 else np.nan])
    w=a[a.symbol.isin([1,2])]
    for k in ["split10","gate","cover","ground","strict"]:
        wet.append([panel,k,(w.symbol==2).sum(),(w.symbol==1).sum(),w.loc[w.symbol==2,k+"_hit"].sum(),w.loc[w.symbol==1,k+"_hit"].sum(),auc(w.symbol==2,w[k])])
    if panel in ("Unzen","Aso"):continue
    e=z[z.station.isin(stations)]
    e=e[e.groupby("utc").station.transform("size")==len(stations)]
    assert len(e)==(2484 if panel=="mountains" else 6080)
    for year,g in [("all",e),*e.groupby("year")]:
        for k in refs+["hmm","split10",*models,"physical10","physicalGround"]:
            y=g.fog.eq(1)
            flag=g[k+"_hit"].eq(1)
            p=flag.astype(float) if k in ["adaptive","raw"] or k.startswith("physical") else g[k]
            if k=="physicalGround":p=g[k]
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

flow=[]
for (station,symbol),g in d.groupby(["station","symbol"]):
    flow.append([station,symbol,len(g),g.dem.iloc[0],g.height.iloc[0],g.below_cell.sum(),g.contact.sum(),(g.groundL>0).sum(),g.fraction.mean(),g.p_ground.mean(),g.split10_hit.sum(),g.ground_hit.sum()])
pd.DataFrame(flow,columns="station symbol n dem prior_height below contact retained fraction physical previous_flags flags".split()).to_csv(out/"flow.csv",index=False)
