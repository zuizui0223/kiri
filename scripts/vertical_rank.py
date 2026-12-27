"""Separate rank, amplitude and mean on the frozen spatial folds."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from pathlib import Path
out=Path('rank_results')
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
met=pd.read_csv("pool/probabilities.csv.gz",parse_dates=["utc"])
events=events[(events.panel=="landsat")&(events.utc.dt.hour==1)].copy()
N=len(events)
events=events.merge(met,on=["station","utc","area","sat_p"],validate="1:1")
assert N==len(events)
train["latcell"]=(train.lat*4).round()
train["loncell"]=(train.lon*4).round()
train["wt"]=1/train.groupby(["orbit","hour","latcell","loncell"]).station.transform("size")
assert train.orbit.nunique()==6 and not (train.lat.between(23,47)&train.lon.between(122,149)).any()
features=["low_"+x for x in ["lwc","rh","omega"]]
def fit(t,cols):
    w=t.wt/t.wt.mean()
    return HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=7,max_depth=3,learning_rate=.06,l2_regularization=5,min_samples_leaf=80,early_stopping=False,random_state=1227).fit(t[cols],t.low.astype(int),sample_weight=w)

events["moisture"]=fit(train,features[:2]).predict_proba(events[features[:2]])[:,1]
for model in ["vertical","moisture"]:
    delta=events.weight*(events[model]-events.sat_p)
    d[model]=d.raw+d.station.map(delta.groupby(events.station).sum()).fillna(0)
    assert d[model].between(0,1).all()

from scipy.stats import spearmanr
metrics=[]; folds=[]; controls=[]
def generate(tag):
    ref=old[old.test==tag].set_index("station")
    a=d[(d.panel=="landsat")&d.area.isin(ref.area)].copy().set_index("station")
    assert a.index.is_unique
    groups=a.groupby("area")
    w=ref.groupby("area").w.first()
    a["base"]=a.visible+a.area.map(w)*(a.raw-a.visible-(a.raw-a.visible).groupby(a.area).transform("mean"))
    assert np.allclose(a.loc[ref.index,"base"],ref.adaptive,atol=1e-10,rtol=0)
    a["test"]=tag
    a["truth"]=ref.truth
    # Optional calibration of the direct satellite mean using only other folds.
    # Satellite-completed fields cancel the original held-out tree predictions.
    observed=a.dropna(subset=["truth"])
    for outer,te in a.groupby("outer"):
        tr=observed[observed.fold!=outer]
        assert set(tr.area).isdisjoint(te.area)
        offset=(tr.truth-tr.vertical).groupby(tr.area).mean().median()
        # Like-for-like area offsets trained only on other mountains.
        # Neither target uses the previous site tree on the training areas.
        visible_offset=(tr.truth-tr.visible).groupby(tr.area).mean().median()
        folds.append([tag,outer,tr.area.nunique(),offset,visible_offset])
        a.loc[te.index,"visible_offset"]=visible_offset
        a.loc[te.index,"offset"]=offset
    for area,t in a.groupby("area"):
        x=t.base.to_numpy()
        mu=x.mean()
        sat=t.vertical.mean()
        sd=t.moisture.std(ddof=0)
        unit=(x-mu)/x.std()
        assert sd>0
        for name,target,spread in [
            ("base",mu,x.std()),("mean",sat,x.std()),("spread",mu,sd),
            ("both",sat,sd),("calibrated",sat+t.offset.iloc[0],sd),
            ("base_cal",mu+t.visible_offset.iloc[0],x.std()),
            ("spread_cal",mu+t.visible_offset.iloc[0],sd),
            ("mean_cal",sat+t.offset.iloc[0],x.std()),
            ("uniform_two_thirds",sat+t.offset.iloc[0],x.std()*2/3),
            ("uniform_half",sat+t.offset.iloc[0],x.std()/2),
            ("half_spread",mu,(sd+x.std())/2)]:
            assert 0<target<1
            scale=min(spread,(1-target)/unit.max(),target/(-unit.min()))
            y=target+scale*unit
            assert np.array_equal(rankdata(x),rankdata(y))
            assert abs(y.mean()-target)<1e-12 and y.min()>-1e-12 and y.max()<1+1e-12
            a.loc[t.index,name]=y
            controls.append([tag,area,name,len(t),target,y.mean(),spread,scale])
    sites.append(a.reset_index())
    b=a.loc[ref.index]
    models=["base","mean","spread","both","calibrated","base_cal","spread_cal","mean_cal","uniform_two_thirds","uniform_half","half_spread"]
    for area,t in b.groupby("area"):
        for name in models:
            error=t[name]-t.truth
            rho=spearmanr(t.truth,t[name]).statistic
            rows.append([tag,area,name,len(t),100*error.abs().mean(),100*error.mean(),rho])
    results=pd.DataFrame(rows,columns=cols)
    results=results[results.test==tag]
    diff=results.pivot(index="area",columns="model",values="mae")
    n=results.groupby("area").n.first().to_numpy()
    ix=np.random.default_rng(1227).integers(len(n),size=(10000,len(n)))
    for name in models:
        t=results[results.model==name]
        for comparator in ["base","base_cal","mean_cal","spread_cal","uniform_half","uniform_two_thirds"]:
            change=(diff[name]-diff[comparator]).to_numpy()
            draws=np.average(change[ix],axis=1,weights=n[ix])
            metrics.append([tag,name,comparator,len(b),len(n),np.average(diff[name],weights=n),100*(b[name]-b.truth).mean(),t.rho.mean(),np.average(change,weights=n),*np.quantile(draws,[.025,.975]),sum(change< -1e-10)])

cols="test area model n mae bias rho".split()
for tag in ["landsat","min10"]:generate(tag)
for file,data,header in [
    ("metrics",metrics,"test model ref n areas mae bias rho delta_mae lo hi wins"),
    ("areas",rows," ".join(cols)),
    ("controls",controls,"test area model n target actual sd_target sd_actual"),
    ("folds",folds,"test fold n_train offset visible_offset")]:
    t=pd.DataFrame(data,columns=header.split())
    t.to_csv(out/(file+".csv"),index=False)
    if file=="metrics":print(t[t.ref=="base"].to_string(index=False))
pd.concat(sites).to_csv(out/"sites.csv",index=False)
