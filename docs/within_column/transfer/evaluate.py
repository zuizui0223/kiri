import numpy as np, pandas as pd, hashlib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sys import argv
def load(path):
    return pd.concat([pd.read_csv(Path(path)/f'part{k}.csv') for k in range(12)],ignore_index=True)
r=load('../repeat')
r['p']=r.pair.str[0]
q=load('..')
q=q[q.lo.isin([15302099999,15316099999])].copy()
q['p']=q.lo.map({15302099999:'Predeal',15316099999:'Cuntu'}).str[0]
w=pd.read_csv('obs24/events.csv')
assert not w.duplicated(['pair','slot']).any()
w['p']=w.pair.str[0]
q=q.merge(w[['p','slot','tl','th','wh','highfog']],on=['p','slot','highfog'],validate='one_to_one')
assert len(q)==288
obs=pd.concat([r,q],ignore_index=True).rename(columns={'tl':'obs_l','th':'obs_h','wh':'obs_w'})
obs.slot=pd.to_datetime(obs.slot)
obs['year']=obs.slot.dt.year
obs['day']=obs.slot.dt.date
obs['dz']=(obs.zh-obs.zl)/1000
obs['cloud']=obs.czh-obs.czl
obs['obs_g']=(obs.obs_h-obs.obs_l)/obs.dz
key=['slot','p']
hrs=pd.read_csv('hours.csv',dtype=str)
hrs.slot=pd.to_datetime(hrs.slot,format='%Y%m%d%H')
assert len(hrs.merge(obs,on=key,validate='one_to_one'))==len(hrs)==len(obs)==740
sources=['obs','tempObs']
if '--station' not in argv:
    names=[f'met{k}.csv' for k in range(20)]
    m=pd.concat([pd.read_csv(n,parse_dates=['slot']) for n in names])
    assert len(m)==740
    obs=obs.merge(m,on=key,how='inner',validate='one_to_one')
    assert len(obs)==740
    obs['era_g']=(obs.th-obs.tl)/obs.dz
    obs['era_w']=np.hypot(obs.uh,obs.vh)
    sources+=['era','commonObs','commonEra']
    Path('inputs.sha256').write_text(''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in names+['obs24/events.csv','hours.csv']))
obs=obs.sort_values(key).reset_index(drop=True)
results=[];pred=[]
for source in sources:
    origin='obs' if source.lower().endswith('obs') else 'era'
    cols=[origin+'_g',origin+'_w','cloud']
    if source=='tempObs':cols=['obs_g','cloud']
    if source.startswith('common'):cols+=['obs_g','obs_w','era_g','era_w']
    d=obs.dropna(subset=cols).copy()
    d['gradient']=d[origin+'_g']
    d['wind']=d[origin+'_w']
    d['interaction']=d.cloud*d.gradient
    models={'temp_only':['gradient'],'cloud':['cloud'],'gradient':['cloud','gradient'],'wind':['cloud','wind'],'additive':['cloud','gradient','wind'],'full':['cloud','gradient','wind','interaction']}
    if source=="tempObs": models={k:v for k,v in models.items() if "wind" not in v}
    for (pair,year),te in d.groupby(['p','year']):
        tr=d[(d.p!=pair)&(d.year!=year)&(d.year<=2023)]
        assert not set(te.slot)&set(tr.slot)
        assert te.highfog.nunique()==tr.highfog.nunique()==2
        y=te.highfog
        frame=te[['slot','day','highfog','both_codes']].copy()
        frame['source']=source;frame['pair']=pair;frame['year']=year
        for label,features in models.items():
            scale=StandardScaler().fit(tr[features])
            model=LogisticRegression(C=1,class_weight='balanced',tol=1e-9,max_iter=1000).fit(scale.transform(tr[features]),tr.highfog)
            s=model.decision_function(scale.transform(te[features]))
            frame[label]=s
            results.append([source,pair,year,label,len(tr),len(te),int((y==0).sum()),te.day[y==0].nunique(),roc_auc_score(y,s),balanced_accuracy_score(y,s>0),roc_auc_score(y,te.cloud)])
        pred.append(frame)
scores=pd.DataFrame(results,columns='source pair year model train test low low_dates auc balanced raw_auc'.split())
pred=pd.concat(pred,ignore_index=True)
scores['period']=np.where(scores.year==2024,'2024','2021-23')
scores['gain']=scores.auc-scores.raw_auc
scores.to_csv('scores.csv',index=False,float_format='%.7f')
mean=scores.groupby(['source','period','model'])[['auc','gain','balanced']].mean()
mean.to_csv('means.csv',float_format='%.7f')
print(mean.round(4))
print(scores.query('model=="full" and source in ["obs","era"]').round(4).to_string(index=False))
# Paired date bootstrap conditional on fitted models, including all events on a date.
rng=np.random.default_rng(867)
rows=[]
for (source,pair,yr),g in pred.groupby(['source','pair','year']):
    a,b=[g[g.highfog.eq(i)] for i in (1,0)]
    dates=pd.Index(g.day.unique())
    w=rng.multinomial(len(dates),np.ones(len(dates))/len(dates),size=3000)
    u,v=w[:,dates.get_indexer(a.day)],w[:,dates.get_indexer(b.day)]
    n=u.sum(1)*v.sum(1)
    def rank_matrix(col):
        return .5+.5*np.sign(a[col].values[:,None]-b[col].values)
    for col in ['gradient','wind','additive','full']:
        if source=='tempObs' and col!='gradient':continue
        M=rank_matrix(col)-rank_matrix('cloud')
        boot=np.einsum('ij,jk,ik->i',u,M,v)[n>0]/n[n>0]
        h=g[g.both_codes]
        codes=roc_auc_score(h.highfog,h[col])-roc_auc_score(h.highfog,h.cloud) if h.highfog.nunique()==2 else np.nan
        rows.append([source,pair,yr,col,M.mean(),*np.quantile(boot,[.025,.975]),len(boot),len(h),codes])
pd.DataFrame(rows,columns='source pair year model gain p025 p975 draws codes_n codes_gain'.split()).to_csv('sensitivity.csv',index=False,float_format='%.7f')
if 'era' in sources:
    rows=[]
    for (pair,year),g in obs.groupby(['p','year']):
        for metric in ('g','w'):
            a,b='obs_'+metric,'era_'+metric
            t=g.dropna(subset=[a,b])
            rows.append([pair,year,metric,len(t),t[a].corr(t[b]),(t[a]-t[b]).abs().mean(),t[a].std(),t[b].std()])
    pd.DataFrame(rows,columns='pair year metric n r mae station_sd era_sd'.split()).to_csv('agreement.csv',index=False,float_format='%.7f')
