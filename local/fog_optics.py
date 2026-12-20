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
h=pd.read_csv("real/out/spaceyear_all.csv")
d=h.merge(pd.read_csv("base/predictors.csv")[keys+["height","q","raw","metres","2m_temperature","low"]],on=keys,validate="1:1")
assert len(d)==7286 and d.q.ge(0).all()
K=-np.log(.05)
d["R"]=np.expm1(d.rain)
d["lwc"]=d.q*101325*np.exp(-(d.height+20)/8430)/(287.05*d["2m_temperature"])
d["br"]=1.1*(d.R/18)**.75
d["rain_opt"]=np.log1p(d.br)
bg=K/50
d["rain_km"]=K/(bg+d.br)
models={"humidity":["raw"],"total":["raw","combined10"]}
for r in [5,10,15]:
    b=1500*d.lwc/r
    d[f"bf{r}"]=b
    d[f"fog_opt{r}"]=np.log1p(b)
    d[f"combined{r}"]=np.log1p(b+d.br)
    d[f"km{r}"]=K/(bg+b+d.br)
    models[f"split{r}"]=["raw",f"fog_opt{r}","rain_opt"]
    # Exact 1-km and fog-dominance gates at score > 0.
    d[f"physical{r}"]=np.minimum(b+d.br+bg-K,b-d.br)
    d[f"physical{r}_hit"]=d[f"physical{r}"].gt(0).astype(int)
assert (d.km5<=d.km10).all() and (d.km10<=d.km15).all()
assert np.allclose(d.physical10_hit,((d.km10<1)&(d.bf10>d.br)).astype(int))
models["cloud"]=["raw","fog_opt10"]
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
ref=pd.read_csv("real/out/spaceyear.csv")
refs=["two","adaptive","raw"]
z=d.merge(ref[keys+refs+[k+"_hit" for k in refs]],on=keys,validate="1:1",suffixes=("_rh",""))
assert len(z)==d.fog.notna().sum() and np.allclose(z.raw_rh,z.raw)
z.to_csv(out/"spaceyear.csv",index=False)
rows=[];sites=[];ranges=[];wet=[]
for panel,stations in [("mountains",["Aso","Unzen"]),("five",d.station.unique()),("Unzen",["Unzen"]),("Aso",["Aso"])]:
    a=d[d.station.isin(stations)&d.low.notna()&d.metres.lt(999999)]
    for k in ["rain_km","km5","km10","km15"]:
        for label,s in [("all",a),("fog",a[a.symbol==2]),("precip",a[a.symbol==1]),("warm",a[a["2m_temperature"]>=275.15])]:
            y=s.metres/1000
            ranges.append([panel,label,k,len(y),y.mean(),s[k].mean(),(s[k]-y).abs().mean(),(s[k]-y).abs().median(),(s[k]<1).sum(),ap(y<1,-s[k])])
    w=a[a.symbol.isin([1,2])]
    for k in ["hmm","humidity","total","cloud","split10","physical10"]:
        wet.append([panel,k,(w.symbol==2).sum(),(w.symbol==1).sum(),w.loc[w.symbol==2,k+"_hit"].sum(),w.loc[w.symbol==1,k+"_hit"].sum(),auc(w.symbol==2,w[k])])
    if panel in ("Unzen","Aso"):continue
    e=z[z.station.isin(stations)]
    e=e[e.groupby("utc").station.transform("size")==len(stations)]
    assert len(e)==(2484 if panel=="mountains" else 6080)
    for year,g in [("all",e),*e.groupby("year")]:
        for k in refs+["hmm",*models,"physical5","physical10","physical15"]:
            y=g.fog.eq(1)
            flag=g[k+"_hit"].eq(1)
            p=flag.astype(float) if k in ["adaptive","raw"] or k.startswith("physical") else g[k]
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
