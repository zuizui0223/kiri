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
groups={'akan':'RJCK RJCN RJCM','yotei':'RJCO RJCC RJCH','chokai':'RJSY RJSC RJSK','amagi':'RJTO RJNS RJTT RJTF','kongo':'RJOY RJBB RJBE RJOO','unzen':'RJFU RJFS RJFT'}
rows=[];sites=[]
def score(x,panel):
    for a,g in x.groupby('area'):
        if len(g)<3 or g.truth.nunique()<2:
            print('ineligible',panel,a,len(g));continue
        g=g.copy()
        g['hidden']=(g.base+g.inc).clip(0,1)
        # Preserve mean by a bounded common shift.
        lo,up=-1.,1.
        for _ in range(50):
            h=(lo+up)/2
            if (g.hidden+h).clip(0,1).mean()>g.base.mean():up=h
            else:lo=h
        g['fixed']=(g.hidden+h).clip(0,1)
        assert abs(g.fixed.mean()-g.base.mean())<1e-10
        sites.append(g.assign(sample=panel))
        for k in ['base','hidden','fixed']+(['warm_corrected'] if panel!='forest' and not panel.endswith('_1030') else []):
            rows.append(dict(sample=panel,area=a,model=k,n=len(g),truth=g.truth.mean(),estimate=g[k].mean(),mae=100*(g[k]-g.truth).abs().mean(),rho=spearmanr(g.truth,g[k]).statistic))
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
        if mid:score(pd.concat(mid),folder+'_'+label+'_1030')
        if blocks:score(pd.concat(blocks),folder+'_'+label)
r=pd.DataFrame(rows)
assert np.isfinite(r.rho).all()
assert r.query("sample=='forest'").area.nunique()==8
assert 'extra_low' in set(r['sample'])
summary=[]
for panel,x in r.groupby('sample'):
    b=x[x.model=='base'].set_index('area')
    for k,y in x.groupby('model'):
        y=y.set_index('area').loc[b.index]
        dm=y.mae-b.mae; dr=y.rho-b.rho
        ids=np.random.default_rng(132).integers(len(b),size=(20000,len(b)))
        def ci(v):return np.quantile(v.to_numpy()[ids].mean(1),[.025,.975])
        l,u=ci(dm);s,t=ci(dr)
        summary.append(dict(sample=panel,model=k,areas=len(b),n=b.n.sum(),mae=y.mae.mean(),rho=y.rho.mean(),dmae=dm.mean(),drho=dr.mean(),both=((dm<0)&(dr>0)).sum(),mae_lo=l,mae_hi=u,rho_lo=s,rho_hi=t))
z=pd.DataFrame(summary)
print(z.round(5).to_string(index=False))
for name,x in [('sites',pd.concat(sites)),('areas',r),('summary',z)]:x.to_csv(out/(name+'.csv'),index=False)
