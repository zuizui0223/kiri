from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
out=Path("out");out.mkdir(exist_ok=True)
z=pd.read_csv("prior/heldout.csv.gz")
z["utc"]=pd.to_datetime(z.utc,format="mixed")
z["day"]=z.utc.dt.normalize()
assert len(z)==93881 and z.fog.sum()==314 and z.station.nunique()==65
files=sorted(Path("inputs").glob("night*.csv.gz"));assert len(files)==24
w=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);w["day"]=pd.to_datetime(w.day)
assert len(w)==65*731 and not w.duplicated(["station","day"]).any()
z=z.merge(w,on=["station","day"],validate="m:1").merge(pd.read_csv("out/terrain.csv"),on="station",validate="m:1")
assert len(z)==93881 and z.fog.sum()==314
# Existing fixed inflow term. No observed visibility used in any feature.
wet=expit((z.raw-90)/4);cool=-np.expm1(-z.cooling.clip(lower=0)/2)
z["term_inflow"]=wet*cool*(-np.expm1(-z.main_inflow/6))
z["retention"]=-np.expm1(-z.main_storage.clip(lower=0)/6)
z["deficit"]=(z.te-z.de).clip(lower=0)
# 5% prescribed fraction of net radiative loss drawn from cold pool air; not fitted.
# Effective air-column thickness = connected DEM volume divided by its plan area.
# Existing storage is a dimensionless index, not a volume or a temperature.
for eta,h,label in [(.05,50,"full"),(.02,50,"eta02"),(.10,50,"eta10"),(.05,20,"H20"),(.05,100,"H100")]:
    q=eta*z.qnight.clip(lower=0)*1e6/(1.2*1005*z["H"+str(h)])
    z["capacity_"+label]=q.clip(0,15)
    z["margin_"+label]=(q*(.25+.75*z.retention)).clip(0,15)-z.deficit
    z["term_"+label]=z.term_inflow*expit(z["margin_"+label])
z["term_no_storage"]=z.term_inflow*expit(z.capacity_full-z.deficit)
z["term_storage"]=z.term_inflow*(.25+.75*z.retention)
# A simpler saturation condition using the preceding night's ERA5 dawn dewpoint deficit;
# diagnostic, not a physical forecast from evening energy balance.
z["term_dawn"]=z.term_inflow*expit(1-(z.tm-z.dm).clip(lower=0))
variants=["inflow","full","no_storage","storage","dawn","eta02","eta10","H20","H100"]
def fit_fold(g,t,check):
    X=g[["lee","sea"]].values;y=g.fog.to_numpy();pr=np.log([1,.01])
    def obj(theta):
        c=np.exp(theta);h=X@c;p=-np.expm1(-h)
        return ((1-y)*h-y*np.log(p)).sum()+.5*np.sum((theta-pr)**2),(X.T@(1-y/p))*c+theta-pr
    f=minimize(obj,pr,jac=True,method="L-BFGS-B",bounds=[(-16,5)]*2)
    assert f.success,f.message
    h0=X@np.exp(f.x);ht=t[["lee","sea"]].values@np.exp(f.x)
    if check:assert np.max(np.abs(-np.expm1(-ht)-t.sea_only))<1e-6
    co=[]
    for m in variants:
        q=g["term_"+m].values;pp=np.log(.01)
        def obj1(theta):
            b=np.exp(theta[0]);h=h0+b*q;p=-np.expm1(-h)
            return ((1-y)*h-y*np.log(p)).sum()+.5*(theta[0]-pp)**2,np.array([(q@(1-y/p))*b+theta[0]-pp])
        v=minimize(obj1,[pp],jac=True,method="L-BFGS-B",bounds=[(-16,5)])
        assert v.success,v.message
        b=np.exp(v.x[0]);pred=-np.expm1(-ht-b*t["term_"+m].values)
        if check and m=="inflow":assert np.max(np.abs(pred-t.inflow_only))<1e-6
        z.loc[t.index,("p_" if check else "py_")+m]=pred
        co.append([m,*np.exp(f.x),b])
    return co
co=[]
for reg,t in z.groupby("region"):
    for a in fit_fold(z[z.region!=reg],t,True):co.append(["region",reg,"all",*a])
    for yr,tt in t.groupby("year"):
        for a in fit_fold(z[(z.region!=reg)&(z.year!=yr)],tt,False):co.append(["region_year",reg,yr,*a])
pd.DataFrame(co,columns=["split","region","year","model","background_coef","sea_coef","valley_coef"]).to_csv(out/"coefficients.csv",index=False)
def metric(g,m):
    f=g.groupby("station")[["fog",m]].mean()
    return [len(g),len(f),g.fog.sum(),ap(g.fog,g[m]) if g.fog.nunique()==2 else np.nan,auc(g.fog,g[m]) if g.fog.nunique()==2 else np.nan,f.fog.corr(f[m],method="spearman"),100*(f.fog-f[m]).abs().mean(),100*(g[m].mean()-g.fog.mean())]
rows=[];site=[]
sub=[("all",z),("non_kushiro",z[~z.NAME.str.contains("KUSHIRO",case=False)]),("non_hokkaido",z[z.region!="Hokkaido"]),*z.groupby("region")]
for reg,g in sub:
    for m in ["recal","sea_only","inflow_only","axis2",*["p_"+x for x in variants],*["py_"+x for x in variants]]:
        rows.append([reg,m,*metric(g,m)])
    if reg in z.region.unique():
        for st,a in g.groupby("station"):
            site.append([reg,st,a.NAME.iloc[0],len(a),a.fog.sum(),a.fog.mean(),a.inflow_only.mean(),a.p_full.mean(),a.py_inflow.mean(),a.py_full.mean()])
scores=pd.DataFrame(rows,columns="region model n stations fog AP AUC rho mae bias".split())
scores.to_csv(out/"scores.csv",index=False)
scores[scores.region.isin(z.region.unique())].groupby("model")[["AP","AUC","rho","mae","bias"]].mean().to_csv(out/"macro.csv")
pd.DataFrame(site,columns="region station name n positives obs inflow full year_inflow year_full".split()).to_csv(out/"sites.csv",index=False)
# Cluster bootstrap by station, paired. Compare primary to both previous models.
rng=np.random.default_rng(20261223);ci=[]
for reg,g in sub:
    ids=[a.index.to_numpy() for _,a in g.groupby("station")]
    f=g.groupby("station")[["fog","inflow_only","recal","p_full"]].mean().to_numpy()
    yy=z.fog.to_numpy();p=z[["inflow_only","recal","p_full"]].to_numpy();vals=[]
    for i in range(300):
        v=rng.integers(0,len(ids),len(ids));j=np.concatenate([ids[k] for k in v])
        if len(np.unique(yy[j]))<2:continue
        aa=[ap(yy[j],p[j,k]) for k in range(3)];rr=[spearmanr(f[v,0],f[v,k]).statistic for k in range(1,4)]
        vals.append([aa[2]-aa[0],aa[2]-aa[1],rr[2]-rr[0],rr[2]-rr[1]])
    for name,v in zip(["AP_vs_inflow","AP_vs_recal","rho_vs_inflow","rho_vs_recal"],np.array(vals).T):
        ci.append([reg,name,np.nanquantile(v,.025),np.nanquantile(v,.975),np.isfinite(v).sum()])
pd.DataFrame(ci,columns=["region","metric","lo","hi","draws"]).to_csv(out/"intervals.csv",index=False)
di=[]
for reg,g in sub:
    for label,a in [("all",g),("fog",g[g.fog==1]),("nonfog",g[g.fog==0])]:
        di.append([reg,label,len(a),a.retention.mean(),a.deficit.mean(),a.capacity_full.mean(),a.margin_full.mean(),(a.margin_full>=0).mean(),((a.tm-a.dm)<=1).mean(),a.term_inflow.mean(),a.term_full.mean(),a.H50.mean()])
pd.DataFrame(di,columns="region label n retention deficit capacity margin margin_nonnegative dawn_near_sat inflow_term full_term H50".split()).to_csv(out/"diagnostics.csv",index=False)
z[["station","utc","region","fog","retention","deficit","qnight","H50","capacity_full","margin_full","inflow_only","recal",*["p_"+x for x in variants],*["py_"+x for x in variants]]].to_csv(out/"heldout.csv.gz",index=False)
print(scores.to_string(index=False))
