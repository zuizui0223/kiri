from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
out=Path("out");out.mkdir(exist_ok=True)
z=pd.read_csv("prior/heldout.csv.gz")
z["utc"]=pd.to_datetime(z.utc,format="mixed")
assert len(z)==93881 and z.fog.sum()==314 and z.station.nunique()==65
files=sorted(Path("inputs").glob("outlet*.csv.gz"))
assert len(files)==36
x=pd.concat([pd.read_csv(p) for p in files])
x["utc"]=pd.to_datetime(x.utc,format="mixed")
z=z.merge(x,on=["station","utc"],validate="1:1")
assert len(z)==93881 and z.fog.sum()==314
terrain=pd.read_csv(out/"outlets.csv")
assert len(terrain)==65*2*72
wet=expit((z.raw-90)/4)
cool=1-np.exp(-z.cooling.clip(lower=0)/2)
# Outward projected wind, gravity-current speed and stability-dependent
# ventilation, relative to a 1 m/s reference. The same prior outflow is
# multiplied by the dimensionless capacity. Cold air inflow is untouched.
def calc(t,site,radius,mode):
    a=terrain[(terrain.station==site)&(terrain.radius==radius)].sort_values("bearing")
    theta=np.deg2rad(a.bearing.to_numpy())[None,:]
    H=t.depth.to_numpy()[:,None]
    S=t.strength.to_numpy()[:,None]
    if mode=="no_depth":H=np.where(H>0,50.,0.)
    if mode=="no_strength":S=np.where(H>0,1.,0.)
    head=np.maximum(H-a.sill.to_numpy()[None,:],0)
    area=a.width.to_numpy()[None,:]*head
    A=area/(2*np.pi*270*np.maximum(H,1))
    openness=A.sum(axis=1)
    A=A/np.maximum(openness[:,None],1.)
    wind=np.maximum(0,t.night_u.to_numpy()[:,None]*np.sin(theta)+t.night_v.to_numpy()[:,None]*np.cos(theta))
    grav=np.sqrt(9.80665*S/280*head)
    # Stability reduces wind-driven ventilation, while density contrast drives
    # gravitational drainage. The relative velocity is a prescribed proxy.
    vent=wind/(1+S/2)
    if mode=="geometry":speed=np.ones_like(head)
    elif mode=="no_wind":speed=grav
    else:speed=grav+vent
    scale=np.minimum(2.,(A*np.minimum(speed,3.)).sum(axis=1))
    # If no inversion was resolved in the two snapshots, do not assume trapping.
    scale=np.where(H[:,0]>0,scale,1.)
    return scale,np.minimum(1.,openness)
modelspec={"dynamic":(1980,"full"),"dynamic5":(4950,"full"),"geometry_only":(1980,"geometry"),"no_wind":(1980,"no_wind"),"no_depth":(1980,"no_depth"),"no_strength":(1980,"no_strength")}
for name,(radius,mode) in modelspec.items():
    for site,t in z.groupby("station"):
        scale,op=calc(t,site,radius,mode)
        z.loc[t.index,name+"_scale"]=scale
        if name=="dynamic":z.loc[t.index,"outlet_open_fraction"]=op
    z[name+"_outflow"]=z.main_outflow*z[name+"_scale"]
    z[name+"_net"]=(z.main_inflow-z[name+"_outflow"]).clip(lower=0)
    z[name+"_term"]=wet*cool*(-np.expm1(-z[name+"_net"]/6))
assert np.isfinite(z[[n+"_scale" for n in modelspec]]).all().all()
cols={name:name+"_term" for name in modelspec}
coefs=[]
for region,t in z.groupby("region"):
    g=z[z.region!=region]
    X=g[["lee","sea"]].values;y=g.fog.to_numpy()
    prior=np.log([1,.01])
    def objective(theta):
        coef=np.exp(theta);h=X@coef;p=-np.expm1(-h)
        return ((1-y)*h-y*np.log(p)).sum()+.5*np.sum((theta-prior)**2),(X.T@(1-y/p))*coef+theta-prior
    f=minimize(objective,prior,jac=True,method="L-BFGS-B",bounds=[(-16,5)]*2)
    assert f.success,f.message
    h0=X@np.exp(f.x);ht=t[["lee","sea"]].values@np.exp(f.x)
    assert np.max(np.abs(-np.expm1(-ht)-t.sea_only))<1e-6
    for name,col in cols.items():
        q=g[col].values;pr=np.log(.01)
        def obj(theta):
            b=np.exp(theta[0]);h=h0+b*q;p=-np.expm1(-h)
            return ((1-y)*h-y*np.log(p)).sum()+.5*(theta[0]-pr)**2,np.array([(q@(1-y/p))*b+theta[0]-pr])
        v=minimize(obj,[pr],jac=True,method="L-BFGS-B",bounds=[(-16,5)])
        assert v.success,v.message
        b=np.exp(v.x[0])
        z.loc[t.index,name]=-np.expm1(-ht-b*t[col].values)
        coefs.append([region,name,*np.exp(f.x),b])
pd.DataFrame(coefs,columns=["region","model","background_coef","sea_coef","valley_coef"]).to_csv(out/"coefficients.csv",index=False)
models=["recal","sea_only","shallow","budget","inflow_only","total_storage",*cols]
rows=[];sites=[]
for reg,g in [("all",z),*z.groupby("region")]:
    for name in models:
        f=g.groupby("station")[["fog",name]].mean()
        rows.append([reg,name,len(g),len(f),g.fog.sum(),ap(g.fog,g[name]),auc(g.fog,g[name]),f.fog.corr(f[name],method="spearman"),100*(f.fog-f[name]).abs().mean(),100*(g[name].mean()-g.fog.mean())])
        if reg!="all":
            for st,(obs,p) in f.iterrows():sites.append([reg,name,st,obs,p])
scores=pd.DataFrame(rows,columns="region model n stations fog AP AUC rho mae bias".split())
scores.to_csv(out/"scores.csv",index=False)
scores[scores.region!="all"].groupby("model")[["AP","AUC","rho","mae","bias"]].mean().to_csv(out/"macro.csv")
pd.DataFrame(sites,columns="region model station obs predicted".split()).to_csv(out/"sites.csv",index=False)
rng=np.random.default_rng(20261220)
intervals=[]
for reg,g in z.groupby("region"):
    ids=[a.index.to_numpy() for _,a in g.groupby("station")]
    f=g.groupby("station")[["fog","recal","inflow_only","dynamic"]].mean().to_numpy()
    y=z.fog.to_numpy();p=z[["recal","inflow_only","dynamic"]].to_numpy()
    vals=[]
    for i in range(300):
        w=rng.integers(0,len(ids),len(ids));j=np.concatenate([ids[k] for k in w])
        if len(np.unique(y[j]))<2:continue
        rr=[spearmanr(f[w,0],f[w,k]).statistic for k in range(1,4)]
        a=[ap(y[j],p[j,k]) for k in range(3)]
        vals.append([a[2]-a[0],a[2]-a[1],rr[2]-rr[0],rr[2]-rr[1]])
    for name,v in zip(["AP_vs_recal","AP_vs_inflow","rho_vs_recal","rho_vs_inflow"],np.array(vals).T):
        intervals.append([reg,name,np.nanquantile(v,.025),np.nanquantile(v,.975),np.isfinite(v).sum()])
pd.DataFrame(intervals,columns=["region","metric","lo","hi","valid_draws"]).to_csv(out/"intervals.csv",index=False)
diagnostics=[]
for reg,g in z.groupby("region"):
    for label,a in [("all",g),("fog",g[g.fog==1]),("no_fog",g[g.fog==0])]:
        diagnostics.append([reg,label,len(a),int((a.dynamic_term>0).sum()),a.depth.mean(),a.strength.mean(),a.outlet_open_fraction.mean(),a.dynamic_scale.mean(),a.main_inflow.mean(),a.main_outflow.mean(),a.dynamic_outflow.mean(),a.dynamic_net.mean()])
pd.DataFrame(diagnostics,columns="region label n active depth strength open_fraction export_scale inflow old_outflow dynamic_outflow retained".split()).to_csv(out/"diagnostics.csv",index=False)
z.to_csv(out/"heldout.csv.gz",index=False)
print(scores.to_string(index=False))
