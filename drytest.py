import pandas as pd,numpy as np,json
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
out=Path('score')
out.mkdir(exist_ok=True)
r=pd.read_csv('input/records.csv.gz')
e=pd.read_csv('input/environment.csv.gz')
beta=json.load(open('fixed30.json'))
assert np.allclose(e.delta,sum(e[k]*v for k,v in beta.items()))
assert not e.duplicated(['location','unit']).any()
control=['Dryopteris','Polystichum']
targets=['Hymenophyllaceae','Lepisorus','Pyrrosia']
stats=r.groupby('taxon').agg(cells=('unit','nunique'),datasets=('dataset','nunique'),species=('species','nunique'))
for k in ['precise','wood','rock']:
 stats[k]=r[r[k]].groupby('taxon').unit.nunique()
print(stats)
stats.fillna(0).to_csv(out/'taxa.csv')
def auc(y,x):
 n=y.sum()
 return (rankdata(x)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
def predict(train,test,cols):
 mu=train[cols].mean()
 sd=train[cols].std().replace(0,1)
 a,b=[np.column_stack([np.ones(len(g)),(g[cols]-mu)/sd]) for g in [train,test]]
 y=train.y.values
 def fun(w):
    z=a@w
    return np.logaddexp(0,z).sum()-y@z+2*w[1:]@w[1:],a.T@(expit(z)-y)+np.r_[0,4*w[1:]]
 fit=minimize(fun,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B')
 assert fit.success,fit.message
 return b@fit.x
rows=[];coverage=[];local=[]
rng=np.random.default_rng(30)
def panel(test,target):
 a=r
 if test=='known':a=a[a.precise]
 if test=='specimen':a=a[a.basis=='PRESERVED_SPECIMEN']
 if test=='recent':a=a[a.year>=2000]
 if test.startswith('omit_'):
    a=a[a.dataset!=test[5:]]
 if test=='exclude_top':
    top=r.loc[r.taxon==target,'dataset'].value_counts().idxmax()
    a=a[a.dataset!=top]
 bg=a[a.taxon.isin(control)]
 pos=a[a.taxon==target]
 f=bg.groupby('unit').agg(effort=('species','nunique'),years=('year','nunique'),sources=('dataset','nunique'))
 if test=='matched':
    pos=pos.merge(bg[['unit','dataset','year']].drop_duplicates(),on=['unit','dataset','year'])
 f['y']=f.index.isin(pos.unit).astype(int)
 if test=='contrast':
    f=f.reindex(f.index.union(pos.unit.unique())).fillna(0)
    f['y']=f.index.isin(pos.unit).astype(int)
 d=e[e.location==('center' if test.startswith('center') else 'record')].join(f,on='unit',how='inner')
 d=d[(d.relief>=300)&(d.z>=100)&d.fixed.notna()].copy()
 if test.endswith('_common'):
    other=e[(e.z>=100)&(e.relief>=300)&e.fixed.notna()].groupby('unit').size()
    d=d[d.unit.isin(other[other==2].index)]
 if test=='strict':d=d[d.strict]
 if test=='partial':d=d[d.below_lowest_level_share<.999999]
 d['z2']=d.z**2
 for k in ['effort','years','sources']:d[k]=np.log1p(d[k])
 return d
ex=pd.read_csv('exposure/exposure.csv.gz')
models={'old':[],'freq':['frequency'],'short':['shortened'],'both':['frequency','shortened'],'climate':['hours','duration'],'full':['hours','duration','frequency','shortened'],'timing':['hours','duration','contact','shortened'],'count':['hours','duration','contact'],'peak':['frequency','maxcut']}
comparisons=[('old','both'),('old','freq'),('old','short'),('old','climate'),('climate','full'),('count','timing'),('old','peak')]
def assess(g,target,test,area,scale,block):
 y=g.y.values
 if y.min()==y.max():return
 for name in models:
    p=g[name].values
    rows.append([target,test,area,scale,block,name,len(y),y.sum(),auc(y,p),np.mean((expit(p)-y)**2),np.mean(np.logaddexp(0,p)-y*p)])
for target in targets:
 for test in ['main','strict','specimen','known','matched','center','exclude_top','buffer','annual','dense','higher','zero','recent']:
    spec=test if test in ['dense','higher','zero'] else 'main'
    d=panel(test,target).merge(ex[ex.spec==spec],on=['unit','location','block'],validate='1:1')
    if test=='strict':d=d[d.below==0]
    coverage.append([target,test,len(d),d.y.sum(),d.block.nunique(),(d.contact>0).sum(),*d[['hours','duration','frequency','contact','shortened','maxcut','wet_hours']].mean()])
    if test=='main':
        d[['unit','area','block','y','hours','duration','frequency','contact','shortened','maxcut','wet_hours','below','strict']].to_csv(out/(target+'.csv.gz'),index=False)
    for area,g in d.groupby('area'):
        train=d[d.area!=area]
        if test=='buffer':
            xy=g.block.str.split('_',expand=True).astype(int).drop_duplicates().values
            xx=train.block.str.split('_',expand=True).astype(int).values
            train=train[np.max(abs(xx[:,None,:]-xy[None,:,:]),axis=2).min(axis=1)>1]
        if g.y.value_counts().reindex([0,1],fill_value=0).min()<2 or train.y.nunique()<2:continue
        base=['z','z2','relief','effort','years','sources','cif_annual' if test=='annual' else 'cif_day']
        g=g.copy()
        for name,extra in models.items():
            g[name]=predict(train,g,base+extra)
        assess(g,target,test,area,'area','all')
        for block,u in g.groupby('block'):
            assess(u,target,test,area,'local',block)
a=pd.DataFrame(rows,columns='taxon test area scale block model n presence auc brier loss'.split())
a.to_csv(out/'all.csv.gz',index=False)
a.query("scale=='area' and test=='main'").to_csv(out/'areas.csv',index=False)
pd.DataFrame(coverage,columns='taxon test n presence blocks any_contact hours duration frequency contact shortened maxcut wet_hours'.split()).to_csv(out/'coverage.csv',index=False)
summary=[]
for (taxon,test,scale),q in a.groupby(['taxon','test','scale']):
 for old,new in comparisons:
    x=q[q.model==old]
    g=x.groupby('area')[['auc','loss','brier']].mean()
    h=q[q.model==new].groupby('area')[['auc','loss','brier']].mean()
    diff=h.auc-g.auc
    lo,hi=np.quantile(rng.choice(diff.to_numpy(),size=(10000,len(g))).mean(axis=1),[.025,.975]) if len(g)>=4 else (np.nan,np.nan)
    summary.append([taxon,test,scale,old,new,len(g),len(x),x.n.sum(),x.presence.sum(),g.auc.mean(),h.auc.mean(),diff.mean(),lo,hi,(diff>0).sum(),g.brier.mean(),h.brier.mean(),100*(1-h.loss.mean()/g.loss.mean())])
s=pd.DataFrame(summary,columns='taxon test scale ref model areas groups n presence auc0 auc1 delta lo hi wins brier0 brier1 logloss_gain_pct'.split())
s.to_csv(out/'summary.csv',index=False)
print(s.query("test=='main' and model in ['both','full']").round(5).to_string(index=False))
