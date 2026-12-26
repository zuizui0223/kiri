"""Out-of-fold vertical overlap with zero change to the full-area mean."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from pathlib import Path
out=Path('vertical_results')
out.mkdir(exist_ok=True)
old=pd.read_csv("prior/sites.csv",dtype={"test":str,"panel":str})
d=pd.read_csv("input/nested.csv",dtype={"panel":str}).query("outer==fold").copy()
events=pd.read_csv("tracking/events.csv.gz",dtype={"panel":str},parse_dates=["utc"])
assert not events.duplicated(["panel","station","utc"]).any()
assert events.sat_p.between(0,1).all()
rows=[]; sites=[]; summary=[]; paired=[]; audit=[]; prob=[]
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
def load_data(pattern,n):
    paths=sorted(Path("data").glob(pattern))
    assert len(paths)==n,(pattern,len(paths))
    return pd.concat([pd.read_csv(p,parse_dates=["utc"]) for p in paths],ignore_index=True)
train=load_data("ccm_*.csv.gz",4)
train["source"]="CCM"
train["orbit"]=train.orbit.astype(str)
ec=load_data("earth.csv.gz",1)
ec["source"]="EarthCARE"
ec["land"]=False # no common land flag; land-only evaluation below restricted to CCM
train=pd.concat([train,ec],ignore_index=True)
met=load_data("vertical_*.csv.gz",12)
events=events[(events.panel=="landsat")&(events.utc.dt.hour==1)].copy()
N=len(events)
events=events.merge(met,on=["station","utc"],validate="1:1")
assert N==len(events)
train["latcell"]=(train.lat*4).round()
train["loncell"]=(train.lon*4).round()
train["wt"]=1/train.groupby(["orbit","hour","latcell","loncell"]).station.transform("size")
assert train.orbit.nunique()==6 and not (train.lat.between(23,47)&train.lon.between(122,149)).any()
features=["low_"+x for x in ["lwc","rh","omega"]]
def fit(t,cols):
    w=t.wt/t.wt.mean()
    return HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=7,max_depth=3,learning_rate=.06,l2_regularization=5,min_samples_leaf=80,early_stopping=False,random_state=1227).fit(t[cols],t.low.astype(int),sample_weight=w)
stats=[]
for orb,t in train.groupby("orbit"):
    tr=train[train.orbit!=orb]
    y=t.low.astype(int)
    prev=np.average(tr.low,weights=tr.wt)
    pr=fit(tr,features).predict_proba(t[features])[:,1]
    for lab,sel in [("all",np.ones(len(t),bool)),("CCM_land",t.land.astype(bool))]:
        if not sel.sum():continue
        obs=y[sel];weight=t.wt[sel]
        stats.append([orb,lab,len(obs),obs.sum(),weight.sum(),np.average((obs-prev)**2,weights=weight),np.average((obs-pr[sel])**2,weights=weight),roc_auc_score(obs,pr[sel],sample_weight=weight) if obs.nunique()>1 else np.nan])
pd.DataFrame(stats,columns="orbit domain profiles positive cells ref_brier tree_brier auc".split()).to_csv(out/"orbits.csv",index=False)
for src in ["CCM","EarthCARE"]:
    part=train[train.source==src]
    other=train[train.source!=src]
    model=fit(part,features)
    pred=model.predict_proba(other[features])[:,1]
    events[src]=model.predict_proba(events[features])[:,1]
    stats.append([src+"_transfer","other_sensor",len(other),other.low.sum(),other.wt.sum(),np.average((other.low.astype(int)-np.average(part.low,weights=part.wt))**2,weights=other.wt),np.average((other.low.astype(int)-pred)**2,weights=other.wt),roc_auc_score(other.low,pred,sample_weight=other.wt)])
pd.DataFrame(stats,columns="orbit domain profiles positive cells ref_brier tree_brier auc".split()).to_csv(out/"orbits.csv",index=False)
for key in ["vertical","omit_omega","omit_lwc","omit_rh"]:
    cols=[x for x in features if key!="omit_"+x[4:]]
    events[key]=fit(train,cols).predict_proba(events[cols])[:,1]
print("training",len(train),train.land.sum(),"complete cases",events[features].notna().all(axis=1).sum(),"events",N)
events[["area","station","utc","sat_p","vertical"]+features].to_csv(out/"probabilities.csv.gz",index=False)
def corr(y,p):
    a=rankdata(y); a-=a.mean()
    b=rankdata(p,axis=1); b-=b.mean(1,keepdims=True)
    return b@a/(np.linalg.norm(a)*np.linalg.norm(b,axis=1))

def run(label,min_n):
    tag=label if min_n==5 else "min10"
    obs=old[old.test==tag]
    weights=obs.groupby("area").w.first()
    a=d[(d.panel==label)&d.area.isin(weights.index)].copy()
    a["w"]=a.area.map(weights)
    a["adaptive"]=a.visible+a.w*(a.raw-a.visible-(a.raw-a.visible).groupby(a.area).transform("mean"))
    h=events[(events.panel==label)&events.station.isin(a.station)].copy()
    p=h.sat_p
    models=["adaptive","vertical","blend","CCM","EarthCARE","omit_omega","omit_rh","omit_lwc"]
    for m in models[1:]:
        vals=h["vertical" if m=="blend" else m]
        use=vals.notna()
        adjust=(.5 if m=="blend" else 1.)*(vals.fillna(p)-p)
        inc=(h.weight*adjust).groupby(h.station).sum()
        change=a.w*a.station.map(inc).fillna(0)
        change-=change.groupby(a.area).transform("mean")
        a[m]=a.adaptive+change
        assert a[m].between(0,1).all()
        for name,t in a.groupby("area"):
            drift=t[m].mean()-t.visible.mean()
            assert abs(drift)<1e-12
            ix=h.area==name
            audit.append([tag,name,m,len(t),drift,ix.sum(),use[ix].sum(),adjust[ix].abs().max(),(t[m]-t.adaptive).abs().max()])
    b=obs[["station","area","truth","adaptive","local"]].merge(a[["station","area"]+models],on=["station","area"],suffixes=("_prev",""),validate="1:1")
    assert len(b)==len(obs) and np.allclose(b.adaptive_prev,b.adaptive,rtol=0,atol=1e-10)
    sites.append(b.assign(test=tag))

    for name,u in b.groupby("area"):
        for m in models:
            rows.append([tag,name,len(u),m,100*(u[m]-u.truth).abs().mean(),corr(u.truth,u[m].to_numpy()[None,:])[0]])
    g=pd.DataFrame(rows,columns=cols)
    g=g[g.test==tag]
    assert np.isfinite(g.rho).all()
    n=g.groupby("area").n.first().to_numpy()
    ix=np.random.default_rng(1226).integers(0,len(n),(10000,len(n)))
    mae=g.pivot(index="area",columns="model",values="mae")
    rho=g.pivot(index="area",columns="model",values="rho")
    for m in models:
        summary.append([tag,m,len(b),len(n),np.average(mae[m],weights=n),rho[m].mean()])
        if m=="adaptive":continue
        base="vertical" if m.startswith("omit") else "adaptive"
        e=(mae[m]-mae[base]).to_numpy()
        r=(rho[m]-rho[base]).to_numpy()
        paired.append([tag,m,base,np.average(e,weights=n),*np.quantile(np.average(e[ix],axis=1,weights=n[ix]),[.025,.975]),r.mean(),*np.quantile(r[ix].mean(1),[.025,.975]),sum(e< -1e-10),sum(r>1e-10),sum((e< -1e-10)&(r>1e-10))])
cols="test area n model mae rho".split()
run("landsat",5)
run("landsat",10)

for file,values,fields in [("areas",rows,cols),("metrics",summary,"test model n areas MAE_pp rho".split()),("paired",paired,"test model ref delta_MAE lo hi delta_rho low high mae_wins rho_wins both".split()),("checks",audit,"test area model n drift masked active max_event_change max_site_change".split())]:
    t=pd.DataFrame(values,columns=fields)
    t.to_csv(out/(file+".csv"),index=False)
    if file in ["metrics","paired"]:print(t.round(6).to_string(index=False))
pd.concat(sites).to_csv(out/"sites.csv",index=False)

