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
from sklearn.linear_model import Ridge
p=pd.read_csv("calibration/predictions.csv")
p=p[p.campaign=="IGRA"]
assert len(p)==193 and p.site.nunique()==4
sf=["raw_s","alt_s","raw_gradient","alt_gradient","radiation","wind","cool","dz"]
X=p[sf].values;Y=p.obs_s.values;w=p.site.map(1/p.site.value_counts()).values;w=w/w.mean()
mu=np.average(X,axis=0,weights=w);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=w));sd=np.where(sd<1e-6,1,sd)
reg=Ridge(alpha=10).fit((X-mu)/sd,Y,sample_weight=w)
pd.DataFrame(dict(feature=sf,mean=mu,sd=sd,coef=reg.coef_,lo=X.min(0),hi=X.max(0),intercept=reg.intercept_)).to_csv(out/"frozen_strength_coefficients.csv",index=False)
files=sorted(Path("inputs").glob("strength*.csv.gz"));assert len(files)==36
wx=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);wx["day"]=pd.to_datetime(wx.day,format="mixed")
assert len(wx)==65*731*2
wx=wx.merge(pd.read_csv("out/basin.csv"),on="station",validate="m:1")
z["day"]=z.utc.dt.normalize()
z["lag"]=np.where(z.depth03>z.depth00,6,9)
z=z.merge(wx,on=["station","day","lag"],validate="m:1")
assert len(z)==93881 and z.fog.sum()==314
levels=[0,30,60,100,200,350,500]
for m in ["raw","alt"]:
    T=z[[f"{m}_{h}" for h in levels]].values
    z[m+"_s"]=(T-T[:,[0]]).max(1)
    z[m+"_gradient"]=z[f"{m}_100"]-z[f"{m}_0"]
z["dz"]=z.elev-z.era_elev
z["cool"]=z.radiation/(1+z.wind/3)*(1-np.exp(-z.dep15/100))
xx=z[sf].values
assert np.isfinite(xx).all()
z["out_of_support"]=((xx<X.min(0))|(xx>X.max(0))).sum(1)
z["pred_strength"]=np.clip(reg.predict((np.clip(xx,X.min(0),X.max(0))-mu)/sd),0,20)
z["pred_strength_unbounded"]=np.clip(reg.predict((xx-mu)/sd),0,20)
# Preserve the old contiguous-inversion depth and occurrence. Translate the
# common-grid strength correction into a multiplicative ratio when detectable.
active=(z.depth>0)&(z.raw_s>=.5)
for label,pred in [("strength_ratio",z.pred_strength),("strength_ratio_unbounded",z.pred_strength_unbounded)]:
    ratio=np.clip(pred/np.maximum(z.raw_s,.5),.25,4)
    z[label+"_S"]=np.where(active,np.clip(z.strength*ratio,0,20),z.strength)
z["strength_delta_S"]=np.where(active,np.clip(z.strength+z.pred_strength-z.raw_s,0,20),z.strength)
terrain=pd.read_csv("outlet/outlets.csv")
axes=pd.read_csv("prior/axes.csv")
assert len(axes)==130 and len(terrain)==65*2*72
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
modelspec=["strength_ratio","strength_ratio_unbounded","strength_delta"]
# Reproduce the frozen axis correction before comparing modified strength.
for name in ["axis_check",*modelspec]:
    for site,t in z.groupby("station"):
        a=axes[(axes.station==site)&(axes.radius==1980)].iloc[0]
        t=t.copy();proj=t.night_u*a.ax+t.night_v*a.ay
        t["night_u"]=proj*a.ax;t["night_v"]=proj*a.ay
        if name!="axis_check":t["strength"]=t[name+"_S"]
        scale,op=calc(t,site,1980,"full")
        z.loc[t.index,name+"_scale"]=scale
    if name=="axis_check":
        assert np.max(np.abs(z.axis_check_scale-z.axis2_scale))<1e-6
        continue
    z[name+"_outflow"]=z.main_outflow*z[name+"_scale"]
    z[name+"_net"]=(z.main_inflow-z[name+"_outflow"]).clip(lower=0)
    z[name+"_term"]=wet*cool*(-np.expm1(-z[name+"_net"]/6))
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
models=["recal","sea_only","inflow_only","dynamic","axis2","no_wind",*cols]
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
    f=g.groupby("station")[["fog","axis2","inflow_only","strength_ratio"]].mean().to_numpy()
    y=z.fog.to_numpy();p=z[["axis2","inflow_only","strength_ratio"]].to_numpy()
    vals=[]
    for i in range(300):
        w=rng.integers(0,len(ids),len(ids));j=np.concatenate([ids[k] for k in w])
        if len(np.unique(y[j]))<2:continue
        rr=[spearmanr(f[w,0],f[w,k]).statistic for k in range(1,4)]
        a=[ap(y[j],p[j,k]) for k in range(3)]
        vals.append([a[2]-a[0],a[2]-a[1],rr[2]-rr[0],rr[2]-rr[1]])
    for name,v in zip(["AP_vs_axis","AP_vs_inflow","rho_vs_axis","rho_vs_inflow"],np.array(vals).T):
        intervals.append([reg,name,np.nanquantile(v,.025),np.nanquantile(v,.975),np.isfinite(v).sum()])
pd.DataFrame(intervals,columns=["region","metric","lo","hi","valid_draws"]).to_csv(out/"intervals.csv",index=False)
diagnostics=[]
for reg,g in z.groupby("region"):
    for label,a in [("all",g),("fog",g[g.fog==1]),("no_fog",g[g.fog==0])]:
        diagnostics.append([reg,label,len(a),int((a.strength_ratio_term>0).sum()),int(((a.depth>0)&(a.raw_s>=.5)).sum()),int((a.out_of_support>0).sum()),a.strength.mean(),a.strength_ratio_S.mean(),a.pred_strength.mean(),a.axis2_outflow.mean(),a.strength_ratio_outflow.mean()])
pd.DataFrame(diagnostics,columns="region label n active eligible extrapolated old_strength corrected_strength common_pred original_outflow corrected_outflow".split()).to_csv(out/"diagnostics.csv",index=False)
z.to_csv(out/"heldout.csv.gz",index=False)
print(scores.to_string(index=False))
