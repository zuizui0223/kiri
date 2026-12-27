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
groups={'aomori':'RJSA RJSH RJSM','hokuriku':'RJNK RJNT RJNW','kanto':'RJAA RJAH RJAK','tokai':'RJGG RJNN RJNG','sanin':'RJOC RJOH RJOR','sanyo':'RJOA RJOB RJOI','shikoku':'RJOK RJOM RJOT RJOS','southkyushu':'RJFK RJFM RJFY','okinawa':'ROAH RODN ROTM'}
prior=pd.read_csv('prior/sites.csv')
rows=[];sites=[]
def score(x,panel):
    ref=prior[prior['sample']==panel.removesuffix('_5min')]
    assert len(ref) and not set(x.station)&set(prior.station)
    assert not set(x.area)&set(ref.area)
    # Equal weight for each development region. No new outcomes used for fitting.
    a=ref.area
    u=ref.base-ref.base.groupby(a).transform('mean')
    v=ref.truth-ref.truth.groupby(a).transform('mean')
    amp=np.clip((u*v).groupby(a).mean().mean()/(u*u).groupby(a).mean().mean(),.25,3.)
    alpha=np.clip(((ref.truth-ref.base).groupby(a).mean()/ref.inc.groupby(a).mean()).median(),0,1)
    for area,g in x.groupby('area'):
        if len(g)<3 or g.truth.nunique()<2: continue
        g=g.copy()
        mu=g.base.mean()
        delta=g.base-mu
        shift=g.inc.mean()
        assert 0<mu<mu+shift<1 and delta.max()>0
        for model,c,b in [('base',0.,1.),('mean',1.,1.),('adjust',1.,amp),('cal_mean',alpha,1.),('cal_adjust',alpha,amp),('spread',0.,amp)]:
            target=mu+c*shift
            scale=min(b,target/-delta.min(),(1-target)/delta.max())
            pred=target+scale*delta if model!='base' else g.base
            assert scale>0 and pred.between(-1e-12,1+1e-12).all()
            assert g.base.rank().equals(pred.rank()) and abs(pred.mean()-target)<1e-12
            g[model if model!='mean' else 'mean_only']=pred
            rows.append(dict(sample=panel,area=area,n=len(g),model=model,alpha=c,scale=scale,truth=g.truth.mean(),estimate=pred.mean(),mae=100*(pred-g.truth).abs().mean(),rmse=100*np.sqrt(((pred-g.truth)**2).mean()),center_mae=100*(pred-target-g.truth+g.truth.mean()).abs().mean(),rho=spearmanr(pred,g.truth).statistic))
        sites.append(g.assign(sample=panel))
forest=pd.concat([pd.read_csv(p) for p in Path('forest').glob('*.csv')])
f=d[d.panel=='forest'].copy()
for g in [f,forest]:
    for c in ['lat','lon']:g[c]=g[c].round(5)
f=f.merge(forest,on=['area','lat','lon'],validate='1:1')
assert f.area.nunique()==8
score(f.assign(truth=f.proxy,base=f.warm_1030),'forest')
for folder in ['extra','old']:
    m=pd.read_csv(folder+'/metar.csv.gz')
    t=pd.to_datetime(m.t,utc=True)+pd.Timedelta(hours=9)
    original=m
    time=t
    for tol in (0,5):
        suffix='_5min' if tol else ''
        t=time.dt.round('h')
        gap=(t-time).abs().dt.total_seconds()
        m=original.assign(gap=gap,rounded=t)
        m=m[m.gap<=tol*60]
        m=m[m.gap==m.groupby(['station','rounded']).gap.transform('min')]
        t=t.loc[m.index]
        m=m.assign(hour=t.dt.hour,day=t.dt.date,month=t.dt.month,year=t.dt.year)
        m=m[t.dt.hour.isin([8,10,11,12,15])&t.dt.month.between(5,10)&(t.dt.minute==0)]
        print(folder,m.groupby('year').size())
        for label in ['low','ceiling']:
            blocks=[]; mid=[]
            for a,codes in groups.items():
                q=d[d.station.isin(codes.split())].copy()
                q['area']=a
                if len(q)<3:continue
                r=m[m.station.isin(q.station)].pivot_table(index=['month','day','hour'],columns='station',values=label).reindex(columns=q.station).dropna()
                means=r.groupby(level=['month','hour']).mean()
                am=r.loc[r.index.get_level_values('hour').isin([10,11])]
                if am.groupby(level=['month','hour']).size().ge(5).sum()==12:
                    mid.append(q.assign(base=q.warm_1030,truth=q.station.map(am.groupby(level=['month','hour']).mean().mean()),common=len(am)))
                if len(means)!=30 or r.groupby(level=['month','hour']).size().min()<5:
                    print('missing',folder,a,len(means));continue
                y=means.groupby(level='hour').mean()
                q['truth']=q.station.map((y.loc[8]+(y.loc[10]+y.loc[11])/2+y.loc[12]+y.loc[15])/4)
                q['common']=len(r)
                blocks.append(q.assign(base=q.warm))
            if mid:score(pd.concat(mid),folder+'_'+label+'_1030'+suffix)
            if blocks:score(pd.concat(blocks),folder+'_'+label+suffix)
    
r=pd.DataFrame(rows)
assert np.isfinite(r.rho).all()
assert r.query("sample=='forest'").area.nunique()==8
assert 'extra_low' in set(r['sample'])
summary=[]
for panel,x in r.groupby('sample'):
    base=x[x.model=='base'].set_index('area')
    for k,y in x.groupby('model'):
        y=y.set_index('area').loc[base.index]
        assert (y.rho==base.rho).all()
        ctrl={'adjust':'mean','cal_adjust':'cal_mean'}.get(k,'base')
        diff=y.mae-base.mae
        extra=y.mae-x[x.model==ctrl].set_index('area').loc[base.index].mae
        idx=np.random.default_rng(132).integers(len(y),size=(20000,len(y)))
        def ci(s):return np.quantile(s.to_numpy()[idx].mean(1),[.025,.975])
        lo,hi=ci(diff);l,h=ci(extra)
        summary.append(dict(sample=panel,model=k,areas=len(y),n=y.n.sum(),mae=y.mae.mean(),rmse=y.rmse.mean(),center_mae=y.center_mae.mean(),rho=y.rho.mean(),wins=(diff< -1e-10).sum(),delta=diff.mean(),lo=lo,hi=hi,control=ctrl,vs_ctrl=extra.mean(),ctrl_lo=l,ctrl_hi=h))
z=pd.DataFrame(summary)
print(z[z['sample'].isin(['forest','extra_low','extra_low_1030'])].round(6).to_string(index=False))
for name,x in [('sites',pd.concat(sites)),('areas',r),('summary',z)]:x.to_csv(out/(name+'.csv'),index=False)
