"""Locked primary: 2025 outside RJCK, RHw >=95 throughout lowest 50 m."""
from pathlib import Path
import numpy as np
import pandas as pd

def profiles(r):
    p=np.array([1000,975,950,925,900,850])
    z=np.array([r[f'z{i}'] for i in p])
    u=np.array([r[f'rh{i}'] for i in p])
    ps=r.ps/100
    # Extrapolate grid elevation only from the closest above-ground level.
    i=np.flatnonzero(p<ps)[0]
    g=z[i]-29.27*r.t*np.log(ps/p[i])
    t,d=r.t-273.15,r.td-273.15
    h=100*np.exp(17.67*(d/(d+243.5)-t/(t+243.5)))
    keep=(p<ps)&(z>g+2)
    Z=np.r_[g+2,z[keep]]
    H=np.r_[h,u[keep]]
    assert np.all(np.diff(Z)>0) and Z[-1]>max(g,r.dem)+500
    def layer(a,b,op):
        # Piecewise linear. Below model surface hold 2m RH constant.
        nodes=np.r_[a,Z[(Z>a)&(Z<b)],b]
        return op(np.interp(nodes,Z,H))
    return pd.Series(dict(grid_z=g,surface=h,
        lowmax=layer(g+2,g+500,max),coarse=layer(g+2,g+52,min),
        fine=layer(r.dem+2,r.dem+52,min),fine100=layer(r.dem+2,r.dem+102,min)))

def rank(g,k):
    m=g.groupby("station")[["fog",k]].mean()
    return m.fog.rank().corr(m[k].rank()) if min(m.nunique())>1 else np.nan

def metrics(g,k):
    y=g.fog.eq(1)
    a=g[k]
    tp=(a&y).sum()
    fp=(a&~y).sum()
    pos=y.sum()
    neg=len(g)-pos
    return dict(model=k,n=len(g),sites=g.station.nunique(),pos=pos,tp=tp,fp=fp,
                BA=(tp/pos+1-fp/neg)/2 if pos*neg else np.nan,
                precision=tp/(tp+fp) if tp+fp else np.nan,
                F1=2*tp/(pos+tp+fp) if pos+tp+fp else np.nan,rho=rank(g,k))

def bootstrap(g,k):
    rng=np.random.default_rng(20261220)
    dates,idx=np.unique(g.day,return_inverse=True)
    w=rng.multinomial(len(dates),np.ones(len(dates))/len(dates),size=4000)
    def total(x):return w@np.bincount(idx,weights=x,minlength=len(dates))
    y=g.fog.to_numpy()
    diff=g.dem50.astype(int)-g[k].astype(int)
    with np.errstate(invalid='ignore',divide='ignore'):
        ba=(total(y*diff)/total(y)-total((1-y)*diff)/total(1-y))/2
        means={a:pd.DataFrame({s:total(g[a]*g.station.eq(s))/total(g.station.eq(s))
                       for s in g.station.unique()}).rank(axis=1) for a in ["fog","dem50",k]}
        def rho(a):
            return means["fog"].corrwith(means[a],axis=1).where(means[a].notna().all(axis=1))
        dr=rho("dem50")-rho(k)
    for name,v in [("BA",ba),("rho",dr)]:
        print("paired",k,name,np.isfinite(v).sum(),np.nanquantile(v,[.025,.975]))

def main():
    src=Path("inputs")
    out=Path("out")
    out.mkdir(exist_ok=True)
    def read(f):return pd.read_csv(f,parse_dates=["utc"])
    keys=["station","utc"]
    a=pd.concat(map(read,sorted(src.glob("part*.csv"))),ignore_index=True)
    assert len(a)==2230
    a=pd.concat([a,a.apply(profiles,axis=1)],axis=1)
    a["humid"]=(a.t-a.td<=2)&(a.lcc>=.5)
    for k,var,th in [("sfc","surface",95),("low","lowmax",95),("grid50","coarse",95),
                     ("dem50","fine",95),("dem100","fine100",95),("dem90rh","fine",90),
                     ("dem98rh","fine",98)]:
        a[k]=a[var]>=th
    a.to_csv(out/"predictions.csv",index=False)
    pilot=read("results/jp_contact/panel.csv")
    pilot=pilot[keys+["top","qf"]].merge(read("results/hok_cases.csv")[keys+["fog","contact","common"]],on=keys)
    ahi=pd.concat(map(read,sorted(src.glob("ahi*.csv"))))
    assert len(ahi)==1830
    test=read(src/"labels.csv").merge(ahi[keys+["top","qf"]],on=keys,validate="1:1",how="left")
    print("2025 raw",len(test),"unknown",test.fog.isna().sum(),"missing tops",test.top.isna().sum())
    x=pd.concat([pilot,test.dropna(subset=["fog"])]).merge(a,on=keys,how="left",validate="1:1")
    assert x.fine.notna().all()
    x["day"]=x.utc.dt.tz_convert("Asia/Tokyo").dt.date
    x["high"]=x.top.between(2000.001,20000)
    x["cap"]=x.dem50 & x.top.between(0,2000)
    x.to_csv(out/"matched.csv",index=False)
    x[x.fog.eq(1)].to_csv(out/"fog.csv",index=False)
    v=x[x.station.ne("RJCK")]
    b=v[v.utc.dt.year.eq(2025)]
    c=v[v.utc.dt.year.eq(2024)]
    print(b[b.fog.eq(1)][["station","utc","top","qf","grid_z","dem","surface","coarse","fine","humid"]].to_string(index=False))
    print(b.groupby("station").agg({"fog":["size","sum","mean"],"dem50":["sum","mean"],"humid":"mean"}))
    rows=[]
    for name,g in [("test",b),("same_times",b[b.groupby("utc").station.transform("size")==9]),("high",b[b.high]),("high_qf0",b[b.high & b.qf.eq(0)]),("high_wet_aloft",b[b.high & (b[["rh500","rh700"]].max(axis=1)>=80)]),("top_valid",b[b.top.between(0,20000)]),
                   ("pilot",c),("common",c[c.common.eq(True)]),("09JST",b[b.utc.dt.hour.eq(0)]),
                   ("15JST",b[b.utc.dt.hour.eq(6)]),("03JST",b[b.utc.dt.hour.eq(18)]),
                   ("with_RJCK",x[x.utc.dt.year.eq(2025)]),("above_grid",b[b.dem>=b.grid_z])]:
        models=["humid","sfc","low","grid50","dem50","dem100","dem90rh","dem98rh"]
        if name=="common":models+=["contact"]
        if name=="top_valid":models+=["cap"]
        for k in models:rows.append(dict(group=name,**metrics(g,k)))
    m=pd.DataFrame(rows)
    m.to_csv(out/"metrics.csv",index=False)
    print(m.to_string(index=False))
    for k in ["humid","grid50","low"]:bootstrap(b,k)
    for s in b.station.unique():
        g=b[b.station!=s]
        print("omit",s,*[round(rank(g,k),3) for k in ["humid","grid50","dem50"]])
if __name__=="__main__":main()
