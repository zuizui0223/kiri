"""Pre-2024 S2 local cloud anomaly: full-airport-calendar incremental test."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
out=Path("out");out.mkdir(exist_ok=True)
d=pd.read_csv("air/sample.csv.gz",parse_dates=["utc"])
allowed=set("RJFF RJFO RJFR RJFS RJFT RJFU RJFK RJFM RJFC RJFG RJFE RJDB RJDT RJFY RJFZ RJFN RJFA".split())
assert set(d.station)<=allowed and len(d)==11867 and d.fog.sum()==55
d=d.merge(pd.read_csv("terrain/terrain_support.csv"),on="station",validate="m:1")
files=sorted(Path("s2").rglob("s2_ledger.csv"))
assert len(files)==11, len(files)
s=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
assert not s.duplicated(["station","scene"]).any()
assert pd.to_datetime(s.time,utc=True,format="ISO8601").dt.year.max()<=2023
a=s[s.status.eq("ok")].groupby("station").anomaly.agg(["mean","count","std"]).rename(columns={"mean":"anomaly","count":"n_s2"})
a.loc[a.n_s2<20,"anomaly"]=np.nan
a.to_csv(out/"s2_support.csv")
print("S2_SITE_SUPPORT");print(a.to_string(),flush=True)
d=d.merge(a,on="station",how="left",validate="m:1")
day=d.utc.dt.dayofyear.to_numpy();hour=d.utc.dt.hour.to_numpy()+d.utc.dt.minute.to_numpy()/60
g=2*np.pi*(day-1+(hour-12)/24)/366
eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
ha=np.deg2rad((hour*60+eq+4*d.lon.values)/4-180);lat=np.deg2rad(d.lat.values)
solar=np.degrees(np.arcsin(np.clip(np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha),-1,1)))
d["daylight"]=(solar>=10).astype(float);d["night"]=(solar<=-5).astype(float)
d["tpi5_cloud"]=np.arcsinh(d.tpi5/100)*d.wetcloud
d["tpi15_cloud"]=np.arcsinh(d.tpi15/100)*d.wetcloud
d["relief5_cloud"]=np.log1p(d.relief5/100)*d.wetcloud
d["s2_gate"]=d.anomaly*d.wetcloud*d.daylight
d["s2_night_control"]=d.anomaly*d.wetcloud*d.night
base=["mci","early","lcc","dep","speed","logblh","lograin","sat","wetcloud","valley","marine","lift","tpi5_cloud","tpi15_cloud","relief5_cloud","daylight","night"]
models={"ridge":base,"s2_day":base+["s2_gate"],"s2_night_control":base+["s2_night_control"]}
q=d[d.anomaly.notna()&(d.daylight+d.night==1)].copy()
assert q.station.nunique()>=6 and q.fog.sum()>=10 and q.loc[q.fog.eq(1),"station"].nunique()>=3
q["month"]=q.utc.dt.month
results=[]
for scheme in ("station","station_month"):
    for _,te in q.groupby(["station"] if scheme=="station" else ["station","month"]):
        tr=q[q.station.ne(te.station.iloc[0])]
        if scheme=="station_month":tr=tr[tr.month.ne(te.month.iloc[0])]
        assert tr.fog.nunique()==2
        for name,cols in models.items():
            sc=StandardScaler().fit(tr[cols]);m=LogisticRegression(C=.1,max_iter=1000).fit(sc.transform(tr[cols]),tr.fog)
            q.loc[te.index,scheme+"_"+name]=m.predict_proba(sc.transform(te[cols]))[:,1]
    for panel,t in [("all",q),("day",q[q.daylight.eq(1)]),("night",q[q.night.eq(1)])]:
        if t.fog.nunique()<2:continue
        names=list(models);cols=[scheme+"_"+k for k in names]
        f=t.groupby("station")[["fog",*cols]].mean()
        for name,k in zip(names,cols):
            err=(f.fog-f[k]).abs()*100;delta=((f.fog-f[scheme+"_ridge"]).abs()*100-err).values
            boot=np.random.default_rng(20261220).choice(delta,size=(3000,len(delta)),replace=True).mean(1)
            results.append(dict(scheme=scheme,panel=panel,model=name,n=len(t),events=int(t.fog.sum()),sites=len(f),
                auc=roc_auc_score(t.fog,t[k]),ap=average_precision_score(t.fog,t[k]),logloss=log_loss(t.fog,t[k],labels=[0,1]),
                mae_pp=err.mean(),rho=spearmanr(f.fog,f[k]).statistic,gain_pp=delta.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
        f.to_csv(out/f"sites_{scheme}_{panel}.csv")
r=pd.DataFrame(results);r.to_csv(out/"metrics.csv",index=False);print(r.to_string(index=False),flush=True)
q[["station","utc","fog","anomaly",* [c for c in q if c.startswith(("station_","station_month_"))]]].to_csv(out/"predictions.csv.gz",index=False)
