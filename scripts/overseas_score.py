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

out=Path('out');out.mkdir(exist_ok=True)
import sys
country=sys.argv[1]
d=pd.read_csv("p/grid.csv",dtype={'id':str})
w=load_data('part_*.csv.gz',12)
assert w.groupby('cell').utc.nunique().eq(96).all() and not w.duplicated(['cell','utc']).any()
w['ph']=fit(train,features).predict_proba(w[features])[:,1]
hi=w[w.upper>=.5].groupby('cell').ph.agg(['mean','size'])
assert set(d.cell)==set(hi.index)
print('upper counts',hi['size'].describe())
d=d.join(hi.rename(columns={'mean':'ph','size':'n_upper'}),on='cell')

from scipy.ndimage import gaussian_filter
q=np.load('p/px.npz')
shape=(int(q['i'].max())+1,int(q['j'].max())+1)
def highpass(x):
    a=np.full(shape,np.nan,'f4');a[q['i'],q['j']]=x
    ok=np.isfinite(a)
    return np.where(ok,a-gaussian_filter(np.where(ok,a,0),20)/np.maximum(gaussian_filter(ok.astype('f4'),20),1e-6),0)[q['i'],q['j']]
slots=[np.load(f'map/slot{i}.npz') for i in range(4)]
def total(key):return sum(m[key].astype(float) for m in slots)
K,Q,H,S=map(total,'KQHS')
snow=(S>.05*np.maximum(Q-H,1)).any(0)
change=[];valid=[]
for slot,m in enumerate(slots):
    g=np.where(snow,np.nan,m['gk'])
    delta=g-m['ahi']
    valid.append(np.isfinite(delta))
    change.append(highpass(delta))
    print(country,slot,len(m['times']),np.isfinite(delta).mean())
assert (Q.sum(0)>0).any()
base=np.where((Q>=30).all(0),np.mean(K/np.maximum(Q,1),0),np.nan)
hidden=np.mean(H/np.maximum(Q,1),0)
lookup=np.full(shape,-1,int)
lookup[q['i'],q['j']]=np.arange(len(base))
idx=lookup[d.i,d.j];assert (idx>=0).all()
d['base']=np.clip(base+.5*np.mean(change,0),0,1)[idx]
d['gk_slots']=np.sum(valid,0)[idx]
d['warm_high']=hidden[idx]
d['inc']=d.ph*d.warm_high
d['shift']=d.groupby('box').inc.transform('mean')
d['uniform']=d.base+.19879135716225116
d['full']=d.base+d['shift']
d['country']=country
assert not d.station.isin(pd.read_csv("jp/fixed.csv").station).any()
assert d.station.str.startswith("RK" if country=="korea" else "Z").all()
assert d.n_upper.min()>=5
assert d.station.is_unique
for k in ['uniform','full']:
    assert d.groupby('box')[k].rank().equals(d.groupby('box').base.rank())
    assert d[k].dropna().between(0,1).all()
d.to_csv(out/'predictions.csv',index=False)
print(d[['station','box','elev','gk_slots','base','uniform','full','n_upper']].round(4).to_string(index=False))
files=sorted(Path('obs').glob('obs*.csv.gz'))
assert len(files)==5
x=pd.concat([pd.read_csv(f,dtype={'id':str}) for f in files],ignore_index=True)
x['slot']=pd.to_datetime(x.slot,utc=True)
samples=[];rows=[];boxes=[]
for period,years in [('all',range(2021,2026)),('complete',range(2021,2025)),('earlier',range(2021,2024)),('overlap',[2024,2025])]:
    z=x[x.slot.dt.year.isin(years)]
    z=z[z.gap==z.groupby(['id','slot']).gap.transform('min')]
    h=z.groupby(['id','slot']).truth.mean().reset_index()
    bins=h.groupby(['id',h.slot.dt.month.rename('month'),h.slot.dt.hour.rename('hour')])
    n=bins.size().groupby(level=0).agg(['size','min','sum'])
    n=n[(n['size']==30)&(n['min']>=5)]
    v=bins.truth.mean().groupby(level=[0,2]).mean().unstack()
    y=(v[8]+(v[10]+v[11])/2+v[12]+v[15])/4
    a=d[d.id.isin(n.index)&d.base.notna()].copy()
    a['truth']=a.id.map(y);a['reports']=a.id.map(n['sum'])
    a['period']=period
    assert a.truth.notna().all()
    samples.append(a)
    for panel,b in [('all',a),('upland',a[a.elev>=200]),('high',a[a.elev>=500]),('multi',a[a.groupby('box').id.transform('size')>=2]),('full_inputs',a[a.gk_slots==4]),('dem100',a[(a.ground-a.elev).abs()<=100])]:
        if not len(b): continue
        err=b[['base','uniform','full']].sub(b.truth,axis=0).abs()*100
        c=err.groupby(b.box).mean()
        c['n']=b.groupby('box').size()
        c['delta']=c.full-c.uniform
        boxes.append(c.reset_index().assign(period=period,panel=panel))
        lo,hi=np.quantile(np.random.default_rng(132).choice(c.delta.to_numpy(),(20000,len(c))).mean(1),[.025,.975]) if len(c)>1 else (np.nan,np.nan)
        rows.append(dict(period=period,panel=panel,n=len(b),reports=b.reports.sum(),boxes=len(c),multi=(c.n>1).sum(),wins=(c.delta<0).sum(),base=c.base.mean(),uniform=c.uniform.mean(),full=c.full.mean(),delta=c.delta.mean(),lo=lo,hi=hi))
r=pd.DataFrame(rows);print(r.round(4).to_string(index=False))
assert len(r)
r.to_csv(out/'summary.csv',index=False)
pd.concat(samples).to_csv(out/'sites.csv',index=False)
pd.concat(boxes).to_csv(out/'boxes.csv',index=False)
