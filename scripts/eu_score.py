"""Transfer of Kiri regional and fixed-mean rank models using European sensor inputs."""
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

known-={'Iwate','Yatsugatake','Tanzawa'}
ref=ref[ref.area.isin(known)]
sites=pd.read_csv('eu/sites.csv').merge(pd.read_csv('eu/terrain.csv'),on='station')
obs=pd.concat([pd.read_csv('eu/'+k+'.csv') for k in ['airport','lidar']],ignore_index=True)
obs['utc']=pd.to_datetime(obs.utc)
obs=obs.rename(columns={'lat':'olat','lon':'olon','elev':'oelev'})
era=pd.concat([pd.read_csv(p,parse_dates=['utc']) for p in sorted(Path('eu').glob('era*.csv'))])
assert len(era)==48*len(sites)
ap=era.merge(sites,on='station',validate='m:1')
for col,name in [('edge','rise'),('top','barrier')]:
    ap[name]=ap[[col+str(i) for i in range(16)]].to_numpy()[np.arange(len(ap)),ap.bin]-ap.elev
ap.rise=-ap.rise
ap['month']=ap.utc.dt.month
ap['yr']=ap.utc.dt.year
ap['hour']=1 # retain the Japan model's local morning slot
ap['hidden']=ap.upper>=.5
ap['era_low']=ap[['near','lower','middle']].max(axis=1)
ap=ap.merge(obs,on=['station','utc'],validate='1:1')
ap['km']=np.hypot((ap.olat-ap.lat)*111,(ap.olon-ap.lon)*111*np.cos(np.deg2rad(ap.lat)))
print(ap.groupby('station').km.mean())
assert ap.km.max()<0.5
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
train=train[~(train.lat.between(33,52)&train.lon.between(-9,22))].copy()
train["latcell"]=(train.lat*4).round()
train["loncell"]=(train.lon*4).round()
train["wt"]=1/train.groupby(["orbit","hour","latcell","loncell"]).station.transform("size")
assert train.orbit.nunique()==6 and not (train.lat.between(23,47)&train.lon.between(122,149)).any()
features=["low_"+x for x in ["lwc","rh","omega"]]
def pooled_fit(t,cols):
    w=t.wt/t.wt.mean()
    return HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=7,max_depth=3,learning_rate=.06,l2_regularization=5,min_samples_leaf=80,early_stopping=False,random_state=1227).fit(t[cols],t.low.astype(int),sample_weight=w)



ap['prob']=pooled_fit(train,features).predict_proba(ap[features])[:,1]
ap['cross']=np.where(ap.no_base,0,np.tanh(ap.cb/400))
ap['shelter']=ap.barrier.clip(lower=0)
variables=['rise','shelter','cross','contact','no_base','near_inv','above_inv','below','strength','inv']
ap['lidar']=ap.station.str.islower()
ap['block']=ap.area.replace({'Central':'Apennines','South':'Apennines'})
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
def standard(a):
    return (a-a.mean())/max(a.std(ddof=0),1e-8)
def run(ap,tag):
    ap=ap.copy()
    ap=ap[ap.groupby('station').utc.transform('size')>=24].copy()
    ap=ap[ap.groupby(['area','utc']).station.transform('size')==ap.groupby('area').station.transform('nunique')].copy()
    print(tag,ap.groupby('area').agg(n=('station','nunique'),days=('utc','nunique')))
    ap=ap[(ap.groupby('area').station.transform('nunique')>=3)&(ap.groupby('area').utc.transform('nunique')>=12)].copy()
    if ap.block.nunique()<3:return
    ap['visible']=ap.baseline.where(~ap.hidden)
    ap['raw']=np.where(ap.hidden,ap.p,ap.baseline)
    ap['completed']=np.where(ap.hidden,ap.prob,ap.baseline)
    x=ap.groupby(['area','block','station','lidar'])[['visible','raw','completed','truth','elev']+variables].mean().reset_index()
    x['days']=x.station.map(ap.groupby('station').size())
    x['fixed']=x.raw+(x.visible-x.raw).groupby(x.area).transform('mean')
    assert x.notna().all().all()
    c=ap[~ap.no_base].groupby('station').cb.quantile([.1,.9]).unstack()
    ap['span']=ap.station.map(c[.9]-c[.1])
    b=ap.groupby(['area','station']).agg(span=('span','first'),rise=('rise','mean'),barrier=('barrier','mean'),elev=('elev','first'),cover=('hidden','mean'))
    v=b.groupby(level=0).agg(base=('span','median'),relief=('elev',lambda t:t.max()-t.min()),wind=('barrier','std'),lift=('rise','std'),cover=('cover','mean'))
    v['wind']=np.hypot(v.wind,v.lift)
    B=(v[cols]-z.mean())/z.std(ddof=0).replace(0,1)
    B['intercept']=1.
    x['w']=x.area.map((.5+B@coef).clip(0,1))
    x['base']=x.visible+x.w*(x.fixed-x.visible)
    x['tag']=tag
    groups=x.groupby('area')
    x['regional_z']=groups.base.transform(standard)
    D=x[variables]-groups[variables].transform('mean')
    for block in sorted(x.block.unique()):
        dev=x.block!=block
        te=x.loc[~dev].copy()
        assert set(te.area).isdisjoint(x[dev].area)
        off=(x.truth-x.completed)[dev].groupby(x.area[dev]).mean().median()
        simple=(x.truth-x.base)[dev].groupby(x.area[dev]).mean().median()
        te['simple']=(te.base+simple).clip(0,1)
        te['mu']=(te.groupby('area').completed.transform('mean')+off).clip(.001,.999)
        F=D/D[dev].std().replace(0,1)
        F['regional_z']=x.regional_z
        pairs=[];labels=[];weights=[]
        for name,t in x[dev].groupby('area'):
            i,j=np.where(t.truth.to_numpy()[:,None]>t.truth.to_numpy())
            if not len(i):continue
            diff=F.loc[t.index].to_numpy()[i]-F.loc[t.index].to_numpy()[j]
            pairs.extend([diff,-diff]);labels.extend([np.ones(len(i)),np.zeros(len(i))])
            weights.extend([np.full(len(i),1/len(i))]*2)
        model=LogisticRegression(C=1,fit_intercept=False).fit(np.vstack(pairs),np.concatenate(labels),sample_weight=np.concatenate(weights))
        te['score']=model.decision_function(F.loc[te.index].to_numpy())
        for name,t in te.groupby('area'):
            t=t.copy()
            centered=t.base-t.base.mean()
            mu=t.mu.iloc[0]
            t['mean_only']=mu+min(1.,mu/max(1e-10,-centered.min()),(1-mu)/max(1e-10,centered.max()))*centered
            scale=min(2/3,mu/max(1e-10,-centered.min()),(1-mu)/max(1e-10,centered.max()))
            t['control']=mu+scale*centered
            t.loc[t.sort_values('score').index,'ranked']=np.sort(t.control)
            assert abs(t.ranked.mean()-mu)<1e-10
            predictions.append(t)
            for col in ['base','simple','mean_only','control','ranked']:
                rows.append([tag,block,name,col,len(t),int(t.lidar.sum()),t.days.min(),off,100*abs(t.truth-t[col]).mean(),spearmanr(t.truth,t[col]).statistic])
rows=[];predictions=[]
ap['baseline']=ap.era_low
run(ap,'era')
run(ap[~ap.lidar],'era_airport')
if Path('eu/sat.csv').exists():
    sat=pd.read_csv('eu/sat.csv',parse_dates=['utc'])
    sat=sat[sat.bright.between(1,255)].copy()
    # Daily display RGB proxy. Require both bright and above the local clear reference.
    ref_b=sat.groupby('station').bright.transform(lambda t:t.quantile(.12))
    sat['reflect']=((sat.bright>ref_b+40)&(sat.bright>140)).astype(float)
    a=ap.merge(sat,on=['station','utc'],validate='1:1')
    a['baseline']=a.reflect
    run(a,'terra')
    a[['station','area','utc','truth','fraction','lidar','km','hidden','bright','baseline','prob','p','era_low']].to_csv(out/'matches.csv',index=False)
    for threshold in [.25,.5]:
        alt=a.copy()
        alt.loc[alt.lidar,'truth']=(alt.loc[alt.lidar,'fraction']>=threshold).astype(float)
        run(alt,'lidar_'+str(threshold))
    for b in [120,160]:
        alt=a.copy()
        alt['baseline']=((alt.bright>alt.station.map(ref_b.groupby(sat.station).first())+40)&(alt.bright>b)).astype(float)
        run(alt,'rgb_'+str(b))
    run(a[~a.lidar],'terra_airport')
pd.concat(predictions).to_csv(out/'predictions.csv',index=False)
res=pd.DataFrame(rows,columns='tag block area model n lidar days offset mae rho'.split())
res.to_csv(out/'scores.csv',index=False)
print(res.to_string(index=False))
print(res.groupby(['tag','model'])[['mae','rho']].mean())

# Perturb only the observed reference dates, holding the fitted fields fixed.
rng=np.random.default_rng(241227)
summary=[]
for name,t in pd.concat(predictions).query("tag=='terra'").groupby('area'):
    obs=a[a.area==name].pivot(index='utc',columns='station',values='truth')[t.station].dropna().to_numpy()
    assert len(obs)==t.days.iloc[0] and np.allclose(obs.mean(0),t.truth)
    Y=obs[rng.integers(len(obs),size=(5000,len(obs)))].mean(axis=1)
    r=rankdata(Y,axis=1)
    r-=r.mean(1,keepdims=True)
    def compare(col):
        v=t[col].to_numpy()
        p=rankdata(v)
        p-=p.mean()
        return 100*np.abs(Y-v).mean(1),r@p/(np.linalg.norm(p)*np.linalg.norm(r,axis=1))
    err0,r0=compare('base')
    err,r1=compare('ranked')
    ok=np.isfinite(r0)&np.isfinite(r1)
    summary.append([name,len(obs),ok.sum(),np.mean((err[ok]<err0[ok]-1e-9)&(r1[ok]>r0[ok]+1e-9)),*np.nanquantile(err-err0,[.025,.975]),*np.nanquantile(r1-r0,[.025,.975])])
pd.DataFrame(summary,columns='area days valid joint_fraction mae_lo mae_hi rho_lo rho_hi'.split()).to_csv(out/'date_sensitivity.csv',index=False)
