"""Satellite ablation on identical station-time support. No mountain-truth data."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
OUT=Path("out");OUT.mkdir(exist_ok=True)
d=pd.read_csv("air/sample.csv.gz",parse_dates=["utc"])
terrain=pd.read_csv("terrain/terrain_support.csv")
d=d.merge(terrain,on="station",validate="m:1")
allowed=set("RJFF RJFO RJFR RJFS RJFT RJFU RJFK RJFM RJFC RJFG RJFE RJDB RJDT RJFY RJFZ RJFN RJFA".split())
assert set(d.station)<=allowed and not d.duplicated(["station","utc"]).any()
d["tpi5_cloud"]=np.arcsinh(d.tpi5/100)*d.wetcloud
d["tpi15_cloud"]=np.arcsinh(d.tpi15/100)*d.wetcloud
d["relief5_cloud"]=np.log1p(d.relief5/100)*d.wetcloud
satfiles=list(Path("sat").rglob("ahi.csv.gz"))
assert satfiles
ahi=pd.concat([pd.read_csv(f,parse_dates=["utc"]) for f in satfiles],ignore_index=True)
assert not ahi.duplicated(["station","utc"]).any()
d=d.merge(ahi[["station","utc","B07","B13","B15"]],on=["station","utc"],how="left",validate="1:1")
s2=pd.concat([pd.read_csv(f) for f in Path("s2").rglob("s2_ledger.csv")],ignore_index=True)
assert not s2.duplicated(["station","scene"]).any()
s2["year"]=pd.to_datetime(s2.time,utc=True,format="ISO8601").dt.year
assert s2.year.max()<=2023
s2=s2[s2.status.eq("ok")]
stats=s2.groupby("station").anomaly.agg(["mean","count"]).rename(columns={"mean":"s2_anomaly","count":"s2_count"})
stats.loc[stats.s2_count<20,"s2_anomaly"]=np.nan
stats.to_csv(OUT/"s2_support.csv")
d=d.merge(stats,on="station",how="left",validate="m:1")
# Profile cloud-layer geometry from the raw ERA5 data, never observed humidity/visibility.
for p in sorted(Path("profiles").glob("profile*.npz")):
    with np.load(p) as f:
        times=f["t"];g=d[d.utc.isin(pd.DatetimeIndex(times))]
        if g.empty:continue
        t=times.searchsorted(g.utc.to_numpy("datetime64[h]"))
        assert np.array_equal(times[t],g.utc.to_numpy("datetime64[h]"))
        y=(g.lat.values-f["lat"][0])*4;x=(g.lon.values-f["lon"][0])*4
        j=y.astype(int);i=x.astype(int);p0=f["data"]
        h=c=0.
        for dy in (0,1):
            for dx in (0,1):
                weight=(1-abs(y-j-dy))*(1-abs(x-i-dx))
                h=h+weight[:,None]*p0[t,0,j+dy,i+dx,::-1]
                c=c+weight[:,None]*p0[t,1,j+dy,i+dx,::-1]
        z=g.dem.values
        rows=[]
        for H,C,Z in zip(h,c,z):
            # Cloud layer closest above or intersecting terrain. Midlevel edges remain uncertain.
            above=(H>=Z-300)&(H<=Z+3000)&(C>=.1)
            if above.any():
                k=np.flatnonzero(above)[0];high=k
                while high+1<len(H) and C[high+1]>=.1:high+=1
                lo=0.5*(H[k-1]+H[k]) if k>0 else H[k]
                hi=0.5*(H[high]+H[high+1]) if high+1<len(H) else H[high]
                gap=max(lo-Z,Z-hi,0)
                rows.append((np.exp(-gap/300),np.clip((lo-Z)/1000,-3,3),np.clip((hi-Z)/1000,-3,6)))
            else:rows.append((0.,3.,3.))
        d.loc[g.index,["layer_contact","layer_base","layer_top"]]=np.array(rows)
# True illumination approximation (solar declination + equation-of-time).
day=d.utc.dt.dayofyear.to_numpy()
hour=d.utc.dt.hour.to_numpy()+d.utc.dt.minute.to_numpy()/60
gamma=2*np.pi*(day-1+(hour-12)/24)/366
eq=229.18*(.000075+.001868*np.cos(gamma)-.032077*np.sin(gamma)-.014615*np.cos(2*gamma)-.040849*np.sin(2*gamma))
dec=.006918-.399912*np.cos(gamma)+.070257*np.sin(gamma)-.006758*np.cos(2*gamma)+.000907*np.sin(2*gamma)-.002697*np.cos(3*gamma)+.00148*np.sin(3*gamma)
ha=np.deg2rad((hour*60+eq+4*d.lon.values)/4-180)
lat=np.deg2rad(d.lat.values)
solar=np.degrees(np.arcsin(np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha)))
d["daylight"]=(solar>=10).astype(float);d["night"]=(solar<=-5).astype(float)
d["bt_gap"]=d["T"]-d.B13
d["warm_contact"]=d.layer_contact*np.exp(-np.abs(d.bt_gap)/8)
d["split_window"]=d.B13-d.B15
d["btd_night"]=(d.B13-d.B07)*d.night
d["btd_day"]=(d.B13-d.B07)*d.daylight
# Daylight S2 cloud anomaly gates only spatial allocation, not an observed ground fog label.
d["s2_contact"]=d.s2_anomaly*d.layer_contact*d.daylight
d["s2_ahi_contact"]=d.s2_anomaly*d.warm_contact*d.daylight
base=["mci","early","lcc","dep","speed","logblh","lograin","sat","wetcloud","valley","marine","lift","tpi5_cloud","tpi15_cloud","relief5_cloud"]
profile=["layer_contact","layer_base","layer_top"]
ahi_cols=["warm_contact","bt_gap","split_window","btd_day","btd_night"]
common=base+profile+["daylight"] 
models={"ridge_valley":base,"vertical":common,"vertical_AHI":common+ahi_cols,
        "vertical_S2":common+["s2_contact"],"integrated":common+ahi_cols+["s2_contact","s2_ahi_contact"]}
d["matched"]=d[["B07","B13","B15","layer_contact","s2_anomaly"]].notna().all(axis=1)&((d.daylight+d.night)==1)
d["scheduled"]=d.utc.map(lambda t:int(hashlib.sha256(str(np.datetime64(t.to_datetime64())).encode()).hexdigest()[:8],16)%2==0)
# Report actual overlap independently of the precise string representation used by the acquisition driver.
support=d.groupby("station").agg(total=("fog","size"),events=("fog","sum"),matched=("matched","sum"))
support["matched_events"]=d[d.matched].groupby("station").fog.sum()
support.to_csv(OUT/"support.csv")
q=d[d.matched].copy()
print("COMMON_SUPPORT",len(q),int(q.fog.sum()),q.station.nunique(),q.loc[q.fog.eq(1),"station"].nunique(),flush=True)
print(support.to_string(),flush=True)
if len(q)<300 or q.fog.sum()<10 or q.loc[q.fog.eq(1),"station"].nunique()<3 or q.station.nunique()<6:
    (OUT/"status.json").write_text(json.dumps({"status":"insufficient_common_support","n":len(q),"events":int(q.fog.sum())}))
    raise RuntimeError("insufficient representative satellite overlap")
assert q[list(set(sum(models.values(),[])))].notna().all().all()
q["month"]=q.utc.dt.month
metrics=[]
for scheme in ("station","station_month"):
    for key,te in q.groupby(["station"] if scheme=="station" else ["station","month"]):
        st=te.station.iloc[0]
        tr=q[q.station.ne(st)]
        if scheme=="station_month":tr=tr[tr.month.ne(te.month.iloc[0])]
        if tr.fog.nunique()<2:raise ValueError("insufficient training classes")
        q.loc[te.index,scheme+"_constant"]=tr.fog.mean()
        for name,cols in models.items():
            sc=StandardScaler().fit(tr[cols]);fit=LogisticRegression(C=.1,max_iter=1000).fit(sc.transform(tr[cols]),tr.fog)
            q.loc[te.index,scheme+"_"+name]=fit.predict_proba(sc.transform(te[cols]))[:,1]
    for panel,g in [("all",q),("day",q[q.daylight.eq(1)]),("night",q[q.night.eq(1)])]:
        if g.fog.nunique()<2:continue
        cols=[scheme+"_"+x for x in ["constant",*models]]
        f=g.groupby("station")[["fog",*cols]].mean()
        for name,k in zip(["constant",*models],cols):
            err=(f.fog-f[k]).abs()*100
            ref=(f.fog-f[scheme+"_ridge_valley"]).abs()*100
            diff=(ref-err).values
            boot=np.random.default_rng(20261220).choice(diff,size=(3000,len(diff)),replace=True).mean(1)
            metrics.append(dict(scheme=scheme,panel=panel,model=name,n=len(g),events=int(g.fog.sum()),sites=len(f),
                auc=roc_auc_score(g.fog,g[k]),ap=average_precision_score(g.fog,g[k]),logloss=log_loss(g.fog,g[k],labels=[0,1]),
                mae_pp=err.mean(),rho=spearmanr(f.fog,f[k]).statistic,
                gain_pp=diff.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
        f.to_csv(OUT/f"sites_{scheme}_{panel}.csv")
out=pd.DataFrame(metrics);out.to_csv(OUT/"metrics.csv",index=False);print(out.to_string(index=False))
q.to_csv(OUT/"predictions.csv.gz",index=False)
(OUT/"status.json").write_text(json.dumps({"status":"airport_pilot_only","n":len(q),"events":int(q.fog.sum())}))
