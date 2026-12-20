"""Compare unchanged dry control to state-dependent Froude and dry entrainment."""
import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from parcel import mix,es
def simulate(z,a,km,switch,dynamic,strength=.5,block=True):
    t=a["t"+str(km)].values
    d=a["d"+str(km)].values
    p=101325*np.exp(-z[0]/8430)
    speed=a.speed.values
    tau=1800*3600*speed/(km*1000)
    ambient_t,ambient_w=a.airT.values,a.airW.values
    height=a.barrier.values+200
    H=a.barrier.values
    base=a.scale.values if block else np.ones_like(t)
    wind=2*speed/(speed+3)
    cap=1/(1+a.inversion.values/2)
    B=a.blh.values
    active=np.zeros(len(a),bool)
    changed=active.copy()
    dilution=np.ones(len(a))
    gradient,tv=a.gradient.values,a.tv0.values
    # kg/kg dry air. Hydrostatic pressure and dry-static-energy change, then saturation adjustment.
    vap=mix(np.minimum(t,d),p)
    start=vap.copy()
    liquid=np.zeros_like(t)
    lost=liquid.copy()
    formed=liquid.copy()
    maxliq=liquid.copy()
    retention=np.exp(-3600/(len(z)-1)/tau)
    exchange=np.zeros_like(t)
    altitude=np.zeros_like(t)
    rel=z-z[0]
    for h0,h1 in zip(rel[:-1],rel[1:]):
        above0=np.maximum(0,h0)
        above1=np.maximum(0,h1)
        rise=np.maximum(0,above1-above0)
        scale=base
        if switch:
            saturated=vap>=mix(t,p)*(1-1e-9)
            wet=saturated & (rise>0)
            active|=wet
            # Pseudoadiabatic lapse-rate approximation, water saturation.
            ws=mix(t,p)
            gamma=9.80665/1004*(1+2.5e6*ws/(287.05*t))/(1+2.5e6**2*ws*.622/(1004*287.05*t*t))
            nm=np.sqrt(np.maximum(0.,9.80665*(gradient+gamma)/tv))
            scale=np.where(wet,np.minimum(1.,speed/np.maximum(nm*H,1e-9)),base)
            changed|=wet & (scale>base+1e-8)
        # No height jump on switching; retrace achieved fraction on descents.
        back=np.minimum(1.,above1/np.maximum(above0,1e-12))
        new=np.minimum(h1,0)+np.maximum(altitude,0)*back+rise*scale
        dz=new-altitude
        assert np.all(new<=h1+1e-6)
        rate=strength
        if dynamic:
            # Exchange increases near BL top, with shear; inhibited by a cap.
            mid=np.maximum(0.,altitude+.5*dz)
            reach=.25+.75*np.minimum(1.,mid/np.maximum(B,50))
            rate=strength*reach*wind*cap
        p=p*np.exp(-9.80665*dz/(287.05*t))
        dry=t-9.80665/1004*dz
        altitude=altitude+dz
        # Dilute only with drier air. Bring it dry-adiabatically to the parcel level.
        fraction=(1-np.exp(-rate*np.maximum(dz,0)/1000))*(ambient_w<vap)
        dilution*=1-fraction
        dry=(1-fraction)*dry+fraction*(ambient_t+9.80665/1004*(height-altitude))
        exchange+=fraction*(vap+liquid-ambient_w)
        total=(1-fraction)*(vap+liquid)+fraction*ambient_w
        liquid=liquid*(1-fraction)
        # Solve l=max(0,total-ws(Tdry+L/cp*(l-l_old),p)).
        cold=dry-2490*liquid
        l=np.zeros_like(liquid)
        ix=total>mix(cold,p)
        if ix.any():
            c,pi,s=cold[ix],p[ix],total[ix]
            b=liquid[ix]
            for _ in range(5):
                temp=c+2490*b
                q=mix(temp,pi)
                slope=q*(1+q/.622)*17.67*243.5/(temp-29.65)**2
                b=np.clip(b-(b+q-s)/(1+2490*slope),0,s)
            l[ix]=b
        t=cold+2490*l
        vap=total-l
        formed+=np.maximum(l-liquid,0)
        lost+=l*(1-retention)
        liquid=l*retention
        maxliq=np.maximum(maxliq,liquid)
    assert np.allclose(start,vap+liquid+lost+exchange,atol=1e-10,rtol=0)
    assert (vap-mix(t,p)).max()<1e-7
    # Relative humidity below saturation. Retained liquid breaks saturated ties.
    score=100*p*(vap+liquid)/(.622+vap+liquid)/es(t)
    return score,1000*liquid,1000*exchange,active,changed,1-dilution,altitude


out=Path("out")
out.mkdir(exist_ok=True)
rows=[]
sites=[]
audit=[]
models=["raw","parcel","mixed","both","phase","variable","adaptive","half","double","free"]
for km in [10,5,30]:
 a=pd.read_csv(f"data/state{km}.csv",parse_dates=["utc"])
 z=np.load(f"data/path{km}.npz")["z"]
 for name,sw,dyn,strength in [("replay",False,False,.5),("phase",True,False,.5),
        ("variable",False,True,.5),("adaptive",True,True,.5),
        ("half",True,True,.25),("double",True,True,1.),("free",False,True,.5)]:
    res=simulate(z,a,km,sw,dyn,strength,name!="free")
    if name=="replay":
        for v,col in zip([res[0],res[1],res[-1]],["both","both_liq","effective"]):
            print("check",km,col,np.max(np.abs(v-a[col])))
            assert np.allclose(v,a[col],rtol=0,atol=1e-5)
        continue
    for k,v in zip(["","_liq","_removed","_wet","_change","_fraction","_z"],res):
        a[name+k]=v
 a.to_csv(out/f"adaptive{km}.csv",index=False)
 for panel,stations in [("peaks",["Unzen","Aso"]),("five",list(a.station.unique()))]:
  for target in ["fog","low"]:
   b=a[a.station.isin(stations)].dropna(subset=[target])
   b=b[b.groupby("utc").station.transform("size")==len(stations)]
   if target=="fog" and panel=="peaks":assert len(b)==2484
   for year,g in [("all",b),*b.groupby(b.utc.dt.year)]:
    y=g[target].eq(1)
    if target=="fog":
     for st,v in g.groupby("station"):
      for col,ref in [("adaptive","variable"),("phase","both")]:
       audit.append(dict(km=km,panel=panel,year=year,station=st,model=col,n=len(v),fog=v.fog.sum(),
        active=v[col+"_wet"].sum(),lift_changed=v[col+"_change"].sum(),
        wet_fog=v.loc[v.fog.eq(1),col+"_wet"].sum(),flags_changed=(v[col].ge(95)!=v[ref].ge(95)).sum(),
        mean_fraction=v[col+"_fraction"].mean(),mean_lift=v[col+"_z"].mean()))

    n,p=(~y).sum(),y.sum()
    budget=((g.raw>=95)&~y).sum()
    for key in models:
     v=g[key]
     flag=v.ge(95)
     t=(flag&y).sum()
     fp=(flag&~y).sum()
     m=g.assign(hit=flag).groupby("station")[[target,"hit"]].mean()
     for st,row in m.iterrows():
      sites.append([km,panel,target,year,key,st,100*row[target],100*row.hit])
     rho=m.hit.rank().corr(m[target].rank()) if m.nunique().min()>1 else np.nan
     cut=v[~y].nlargest(budget+1).iloc[-1]
     rows.append(dict(km=km,panel=panel,target=target,year=year,model=key,N=len(y),pos=p,tp=t,fp=fp,
       AP=average_precision_score(y,v),AUC=roc_auc_score(y,v),BA=(t/p+1-fp/n)/2,
       rho=rho,mae=100*(m.hit-m[target]).abs().mean(),btp=((v>cut)&y).sum(),bfp=((v>cut)&~y).sum(),
       aso=100*m.loc["Aso","hit"],unzen=100*m.loc["Unzen","hit"]))
pd.DataFrame(audit).to_csv(out/"switching.csv",index=False)
r=pd.DataFrame(rows)
print(r.query("year=='all' and target=='fog'").to_string(index=False))
r.to_csv(out/"scores.csv",index=False)
pd.DataFrame(sites,columns="km panel target year model station observed estimated".split()).to_csv(out/"sites.csv",index=False)
