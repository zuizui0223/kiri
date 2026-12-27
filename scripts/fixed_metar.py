from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr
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
train["latcell"]=(train.lat*4).round()
train["loncell"]=(train.lon*4).round()
train["wt"]=1/train.groupby(["orbit","hour","latcell","loncell"]).station.transform("size")
assert train.orbit.nunique()==6 and not (train.lat.between(23,47)&train.lon.between(122,149)).any()
features=["low_"+x for x in ["lwc","rh","omega"]]
def fit(t,cols):
    w=t.wt/t.wt.mean()
    return HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=7,max_depth=3,learning_rate=.06,l2_regularization=5,min_samples_leaf=80,early_stopping=False,random_state=1227).fit(t[cols],t.low.astype(int),sample_weight=w)

out=Path('results');out.mkdir(exist_ok=True)
d=pd.read_csv('grid.csv')
w=load_data('part_*.csv.gz',12)
assert w.groupby('cell').utc.nunique().eq(96).all() and not w.duplicated(['cell','utc']).any()
w['ph']=fit(train,features).predict_proba(w[features])[:,1]
hi=w[w.upper>=.5].groupby('cell').ph.agg(['mean','size'])
assert hi['size'].min()>=5 and set(d.cell)==set(hi.index)
print('upper counts',hi['size'].describe())
d=d.join(hi.rename(columns={'mean':'ph','size':'n_upper'}),on='cell')
d['inc']=d.ph*d.warm_high
# Freeze both the membership and the offset before reading any target labels.
used=set()
for folder in ('prior','last'):
    p=pd.read_csv(folder+'/sites.csv')
    used.update(p.loc[p.panel=='airport','station'])
d=d[d.panel=='airport'].copy()
assert len(used)>25 and not d.station.duplicated().any()
d['new']=~d.station.isin(used)
d['newbox']=~d.area.isin(d.loc[~d.new,'area'])
d['offset']=d.groupby('area').inc.transform('mean')
d['members']=d.groupby('area').station.transform('size')
d['base']=d.warm
d['uniform']=d.base+d.groupby('area').offset.first().mean()
d['visible']=d.warm_corrected
d['partial']=d.base+.6269322100094212*d.offset
d['full']=d.base+d.offset
for k in ['partial','full']:
    assert d[k].between(0,1).all()
    assert d.groupby('area')[k].rank().equals(d.groupby('area').base.rank())
d.to_csv(out/'fixed.csv',index=False)
rows=[];results=[]
for period,files in [('early',['early']),('recent',['extra','old'])]:
    m=pd.concat([pd.read_csv(f+'/metar.csv.gz') for f in files],ignore_index=True)
    time=pd.to_datetime(m.t,utc=True)+pd.Timedelta(hours=9)
    t=time.dt.round('h')
    assert set(t.dt.year)==(set(range(2017,2021)) if period=='early' else set(range(2021,2027)))
    m=m.assign(gap=(t-time).abs().dt.total_seconds(),slot=t,month=t.dt.month,hour=t.dt.hour)
    m=m[(m.gap<=300)&m.hour.isin([8,10,11,12,15])&m.month.between(5,10)]
    m=m[m.gap==m.groupby(['station','slot']).gap.transform('min')]
    labels=['low','ceiling']+(['middle'] if period=='early' else [])
    h=m.groupby(['station','slot','month','hour'])[labels].mean().reset_index()
    for method in ['day','1030']:
        z=h if method=='day' else h[h.hour.isin([10,11])]
        bins=z.groupby(['station','month','hour'])
        n=bins.size().groupby(level=0).agg(['size','min','sum'])
        n=n[(n['size']==(30 if method=='day' else 12))&(n['min']>=5)]
        for label in labels:
            avg=bins[label].mean().groupby(level=[0,2]).mean().unstack()
            y=(avg[10]+avg[11])/2
            if method=='day':y=(avg[8]+y+avg[12]+avg[15])/4
            q=d[d.station.isin(n.index)].copy()
            if method=='1030':
                for k in ['partial','full','uniform']:q[k]=q[k]-q.base+q.warm_1030
                q['base']=q.warm_1030
            q['truth']=q.station.map(y)
            q['reports']=q.station.map(n['sum'])
            assert q.truth.notna().all() and q.full.le(1).all()
            for k in ['partial','full']:assert q.groupby('area')[k].rank().equals(q.groupby('area').base.rank())
            rows.append(q.assign(period=period,window=method,label=label))
            for tag,x in [('new',q[q.new]),('newbox',q[q.newbox]),('high_new',q[q.new&(q.elev>=200)]),('high_all',q[q.elev>=200]),('all',q),('new_multi',q[q.new&(q.members>=2)])]:
                if not len(x):continue
                err=x[['base','partial','full','uniform']+(['visible'] if method=='day' else [])].sub(x.truth,axis=0)*100
                v=err.abs().groupby(x.area).mean()
                ids=np.random.default_rng(627).integers(len(v),size=(20000,len(v)))
                r=dict(period=period,window=method,label=label,panel=tag,sites=len(x),boxes=len(v),reports=x.reports.sum())
                for k in v:
                    r[k]=v[k].mean()
                    r['bias_'+k]=err[k].groupby(x.area).mean().mean()
                for k,ctrl in [('partial','base'),('full','base'),('full','partial'),('full','uniform')]+([('full','visible')] if method=='day' else []):
                    diff=v[k]-v[ctrl];key=k+'_vs_'+ctrl
                    r[key]=diff.mean()
                    r[key+'_wins']=(diff<0).sum()
                    r[key+'_lo'],r[key+'_hi']=np.quantile(diff.to_numpy()[ids].mean(1),[.025,.975])
                results.append(r)
z=pd.DataFrame(results)
print(z.query("window=='day' and panel in ['new','high_new','newbox']").round(3).to_string(index=False))
assert len(z.query("period=='early' and window=='day' and panel=='new' and label=='low'"))==1
z.to_csv(out/'summary.csv',index=False)
pd.concat(rows).to_csv(out/'sites.csv',index=False)
