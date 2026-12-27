"""Himawari P2 hidden-low pilot. No refit of the released product."""
import numpy as np,pandas as pd,glob
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,average_precision_score
from scipy.stats import spearmanr
import rasterio
out=Path("out");out.mkdir(exist_ok=True)
def classify(a, hi, hod, mon, sel):
    """0 no low cloud, 1 low cloud, 2 hidden by high cloud, 3 snow surface, 255 unknown; clear-sky reference from the selected times only."""
    y = np.full(a.shape, 255, np.uint8); ar = np.arange(a.shape[1])
    for h in np.unique(hod):
        for m in range(1, 13):
            w = sel & (hod == h) & np.isin(mon, [(m - 2) % 12 + 1, m, m % 12 + 1]); u = np.flatnonzero(sel & (hod == h) & (mon == m))
            if w.sum() < 25 or not len(u): continue
            b = a[w]; b[b == 253] = 255; b.sort(0); n = (b < 255).sum(0); clr = b[np.floor(.12 * np.maximum(n - 1, 0)).astype(int), ar].astype(np.int16); bad = (n < 25) | (clr > 50)
            for i in u: x = a[i]; y[i] = np.where((x == 255) | bad, 255, np.where(hi[i], 2, np.where(x == 253, 3, (x > clr + 16) & (x > 30))))
    return y



loc=pd.read_csv("input/grid.csv")
b=[];h=[];dates=[]
files=sorted(glob.glob("input/sat_*.npz"))
assert len(files)==12
for f in files:
    with np.load(f) as x:
        assert np.array_equal(x["station"],loc.station.to_numpy(str))
        b.append(x["a"]);h.append(x["h"]);dates.extend(x["t"])
times=pd.to_datetime(dates,utc=True)
y=classify(np.vstack(b),np.vstack(h).astype(bool),np.asarray(times.hour),np.asarray((times+pd.Timedelta(hours=9)).month),np.ones(len(times),bool))
a=pd.DataFrame(y,index=times,columns=loc.station).rename_axis("utc").reset_index().melt("utc",var_name="station",value_name="code")
a.utc=a.utc.dt.tz_localize(None).astype("datetime64[ns]")
files=sorted(glob.glob("input/era_*.csv.gz"));assert len(files)==24,len(files)
f=pd.concat([pd.read_csv(x,parse_dates=["utc"]) for x in files],ignore_index=True)
assert not f.duplicated(["station","utc"]).any()
a=a.merge(f,on=["station","utc"],validate="1:1").merge(loc[["station","area","panel","elev","lat","lon","km","ground"]],on="station",validate="m:1")
a=a[a.code<3].copy()
a["yr"]=a.utc.dt.year
a["month"]=a.utc.dt.month
a["hour"]=a.utc.dt.hour
a["hidden"]=(a.code==2).astype(int)
a["baseline"]=(a.code==1).astype(float)
a["fold"]=a.area.map({k:i%5 for i,k in enumerate(sorted(a.area.unique()))})
a["slot"]=a.utc.dt.strftime("%m%d%H%M")
# Paired negative control: use counterpart year's actual upper cloud as a mask on visible slope pixels.
a["other"]=4049-a.yr
slope=a[a.panel=="slope"].copy()
slope=slope.merge(slope[["station","yr","slot","hidden"]].rename(columns={"yr":"other","hidden":"fake"}),on=["station","other","slot"],how="left",validate="1:1")
assert slope.fake.eq(1).any() and slope.fake.eq(0).any()
core=["elev","hour","month","speed"]
vertical=["under","near","lower","middle","above","upper"]
groups={"profile":vertical+["water_"+k for k in vertical],"base":["cb","contact","base_grid","no_base","zerr"],"terrain":["rise","barrier"]}
allcols=core+sum(groups.values(),[])
variants={"tree":allcols,**{"omit_"+k:[f for f in allcols if f not in v] for k,v in groups.items()}}
def fit(train,cols,target):
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=45,l2_regularization=4,early_stopping=False,random_state=1226).fit(train[cols],train[target])

from scipy.stats import rankdata
def corr(y,p):
    a=rankdata(y); a-=a.mean()
    b=rankdata(p,axis=1); b-=b.mean(1,keepdims=True)
    return b@a/(np.linalg.norm(a)*np.linalg.norm(b,axis=1))
def best(t):
    w=np.linspace(0,1,21)
    y=t.truth.to_numpy()
    p=t.visible.to_numpy()+w[:,None]*(t.fixed-t.visible).to_numpy()
    loss=np.abs(p-y).mean(1)/.10+1-corr(y,p)
    return w[np.argmin(loss+1e-10*abs(w-.5))]


# Geographic split set before using any METAR outcomes
ref=pd.read_csv('ref/sites.csv').query("test=='landsat'").dropna(subset=["truth"])
known=set(ref.area)

centres=loc.query("panel=='slope'").groupby('area')[['lat','lon']].mean()
hold=set(centres.index)-known
assert len(hold)==7 and len(known)==9
g=loc.query("panel=='airport'").copy()
dist=pd.DataFrame({k:np.hypot((g.lat-v.lat)*111,(g.lon-v.lon)*111*np.cos(np.deg2rad(v.lat))) for k,v in centres.iterrows()})
g['area']=dist.idxmin(axis=1)
g['distance']=dist.min(axis=1)
g['buffer']=dist[sorted(hold)].min(axis=1)
g['split']=np.where(g.area.isin(hold),'test','train')
g['eligible']=(g.distance<=125)&((g.split=='test')|(g.buffer>125))
# Fresh evaluation excludes all prior 34 airport stations and near development slopes.
new={'Iwate':(39.85,141.0,'RJSI RJSK RJSR'),
     'SouthernAlps':(35.67,138.24,'RJAF RJNS RJTF'),
     'Amami':(28.1,129.3,'RJKA RJKB RJKI')}
for name,(lat,lon,ids) in new.items():
    idx=g.station.isin(ids.split())
    assert idx.sum()==3
    distance=np.hypot((g.lat-lat)*111,(g.lon-lon)*111*np.cos(np.deg2rad(lat)))
    assert distance[idx].max()<=125
    g.loc[idx,'distance']=distance[idx]
    g.loc[idx,'area']=name
    g.loc[idx,'split']='fresh'
    g.loc[idx,'eligible']=True
known-= {'Iwate','Yatsugatake','Tanzawa'}
ref=ref[ref.area.isin(known)]
hold|=set(new)
m=pd.read_csv("obs/metar.csv.gz",parse_dates=['t'])
m=m[m.t.dt.minute.eq(0)&m.t.dt.hour.isin([1,2])].copy()
m['utc']=m.t.dt.tz_localize(None).dt.normalize()+pd.Timedelta(minutes=90)
m['clock']=m.t.dt.hour+9
m=m.groupby(['station','utc','clock']).low.mean().unstack().dropna().rename(columns={10:'ten',11:'eleven'}).reset_index()
ap=a.query("panel=='airport' and hour==1").drop(columns='area').merge(g.query("eligible")[['station','area','distance','split']],on='station').merge(m,on=['station','utc'],validate='1:1')
g['days']=g.station.map(ap.groupby('station').size()).fillna(0)
g[['station','area','distance','elev','split','eligible','days']].to_csv(out/'inventory.csv',index=False)
ap=ap[ap.station.isin(g[g.days>=120].station)]
ap=ap[ap.groupby('area').station.transform('nunique')>=3]
ap=ap[ap.groupby(['area','utc']).station.transform('size')==ap.groupby('area').station.transform('nunique')].copy()
ap=ap[ap.groupby('station').utc.transform('size')>=100].copy()
print(ap.groupby(['split','area']).station.nunique())
# Refit the regional estimator exclusively on the nine development ranges
sl=slope[slope.area.isin(known)].copy()
pred=[]
for fold in sorted(sl.fold.unique()):
    for yr in (2024,2025):
        tr=sl[(sl.fold!=fold)&(sl.yr!=yr)&(sl.hidden==0)]
        te=sl[(sl.fold==fold)&(sl.yr==yr)&(sl.hour==1)].copy()
        te['p']=fit(tr,allcols,'baseline').predict_proba(te[allcols])[:,1]
        pred.append(te)
for yr in (2024,2025):
    tr=sl[(sl.yr!=yr)&(sl.hidden==0)]
    mask=ap.yr==yr
    ap.loc[mask,'p']=fit(tr,allcols,'baseline').predict_proba(ap.loc[mask,allcols])[:,1]
def summarize(t):
    t=t.copy()
    t['visible']=t.baseline.where(t.hidden==0)
    t['raw']=np.where(t.hidden,t.p,t.baseline)
    cols=['visible','raw']+[c for c in ['completed','ten','eleven'] if c in t]
    q=t.groupby(['area','station','month'])[cols].mean()
    q=q.dropna()
    q=q[q.groupby(level=[0,1]).raw.transform('size').eq(6)]
    if 'completed' in cols: assert q.shape[0]==6*t.station.nunique()
    q=q.groupby(level=[0,1]).mean().reset_index()
    q['fixed']=q.raw+(q.visible-q.raw).groupby(q.area).transform('mean')
    return q
q=summarize(pd.concat(pred)).merge(ref[['station','truth']],on='station')
assert len(q)==len(ref) and len(known)==6
target=pd.Series({k:best(t) for k,t in q.groupby('area')})
cols=['base','relief','wind','cover']
z=pd.read_csv('prior/features.csv').query("panel=='landsat'").set_index('area').loc[target.index,cols]
A=(z-z.mean())/z.std(ddof=0).replace(0,1)
A['intercept']=1.
coef=np.linalg.solve(A.T@A+np.diag([8,8,8,8,2]),A.T@(target.to_numpy()-.5))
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
def pooled_fit(t,cols):
    w=t.wt/t.wt.mean()
    return HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=7,max_depth=3,learning_rate=.06,l2_regularization=5,min_samples_leaf=80,early_stopping=False,random_state=1227).fit(t[cols],t.low.astype(int),sample_weight=w)


met=load_data('vertical_*.csv.gz',12)
inv=pd.concat([pd.read_csv(p,parse_dates=['utc']) for p in Path('met').glob('inv_*.csv.gz')])
n=len(ap)
ap=ap.merge(met,on=['station','utc'],validate='1:1').merge(inv.rename(columns={'above':'above_inv'}),on=['station','utc'],validate='1:1')
assert len(ap)==n
ap['completed']=np.where(ap.hidden,pooled_fit(train,features).predict_proba(ap[features])[:,1],ap.baseline)
x=summarize(ap)
x=x.merge(g[['station','distance','split','elev']],on='station')
x['days']=x.station.map(ap.groupby('station').size())
c=ap[~ap.no_base].groupby('station').cb.quantile([.1,.9]).unstack()
ap['span']=ap.station.map(c[.9]-c[.1])
b=ap.groupby(['area','station']).agg(span=('span','first'),rise=('rise','mean'),barrier=('barrier','mean'),elev=('elev','first'),cover=('hidden','mean'))
v=b.groupby(level=0).agg(base=('span','median'),relief=('elev',lambda t:t.max()-t.min()),wind=('barrier','std'),lift=('rise','std'),cover=('cover','mean'))
v['wind']=np.hypot(v.wind,v.lift)
B=(v[cols]-z.mean())/z.std(ddof=0).replace(0,1)
B['intercept']=1.
x['w']=x.area.map((.5+B@coef).clip(0,1))
x['base']=x.visible+x.w*(x.fixed-x.visible)

x['truth']=(x.ten+x.eleven)/2
ap['cross']=np.where(ap.no_base,0,np.tanh(ap.cb/400))
ap['shelter']=ap.barrier.clip(lower=0)
variables=['rise','shelter','cross','contact','no_base','near_inv','above_inv','below','strength','inv']
x=x.join(ap.groupby('station')[variables].mean(),on='station')
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
def standard(t):
    return (t-t.mean())/t.std(ddof=0)
groups=x.groupby('area')
x['regional_z']=groups.base.transform(standard)
D=x[variables]-groups[variables].transform('mean')
dev=x.split=='train'
assert not set(x[dev].area)&hold and x[dev].area.nunique()>=2
assert x[dev].station.nunique()==17
assert x[x.split=='fresh'].station.nunique()==9
assert set(x[x.split=='fresh'].station).isdisjoint(pd.read_csv('docs/direct_rank/sites.csv').station)
offset=(x.truth-x.completed)[dev].groupby(x.area[dev]).mean().median()
x['mu']=x.groupby('area').completed.transform('mean')+offset
x['simple']=x.base+(x.truth-x.base)[dev].groupby(x.area[dev]).mean().median()
D=D/D[dev].std().replace(0,1)
D['regional_z']=x.regional_z
pairs=[];labels=[];weights=[]
for name,t in x[dev].groupby('area'):
    i,j=np.where(t.truth.to_numpy()[:,None]>t.truth.to_numpy())
    diff=D.loc[t.index].to_numpy()[i]-D.loc[t.index].to_numpy()[j]
    pairs.extend([diff,-diff]);labels.extend([np.ones(len(i)),np.zeros(len(i))])
    weights.extend([np.full(len(i),1/len(i))]*2)
model=LogisticRegression(C=1,fit_intercept=False).fit(np.vstack(pairs),np.concatenate(labels),sample_weight=np.concatenate(weights))
pd.Series(model.coef_[0],index=D.columns).to_csv(out/'coefficients.csv')
x['score']=model.decision_function(D.to_numpy())
# identical regional frequency distribution, only permute sites
x['control']=x.mu+(x.base-groups.base.transform('mean'))*2/3
x['ranked']=np.nan
for name,t in groups:
    assert t.score.is_unique
    x.loc[t.sort_values('score').index,'ranked']=np.sort(t.control)
assert x[['base','simple','control','ranked']].apply(lambda t:t.between(0,1).all()).all()
assert (x.groupby('area').ranked.mean()-x.groupby('area').mu.first()).abs().max()<1e-10
te=x[~dev]
te.to_csv(out/'sites.csv',index=False)
rows=[]
for label in ['truth','ten','eleven']:
    for k,t in te.groupby('area'):
        for col in ['base','simple','control','ranked']:
            rows.append([t.split.iloc[0],label,k,col,len(t),t.days.min(),t.mu.mean(),100*abs(t[label]-t[col]).mean(),spearmanr(t[label],t[col]).statistic])
res=pd.DataFrame(rows,columns='split label area model n days mean mae rho'.split())
res.to_csv(out/'metrics.csv',index=False)
print('offset',offset)
print(res.query('label=="truth"').to_string(index=False))
print(res.groupby(['split','label','model'])[['mae','rho']].mean())
