import pandas as pd,numpy as np,json
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
out=Path('bio')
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
for target in targets:
 providers=r[r.taxon==target].groupby('dataset').unit.nunique().nlargest(4).index
 for test in ['main','strict','partial','known','specimen','recent','exclude_top','matched','center','contrast','buffer','record_common','center_common']+['omit_'+key for key in providers]:
    d=panel(test,target)
    coverage.append([target,test,len(d),d.y.sum(),d.strict.sum(),d.area.nunique(),d.block.nunique()])
    for area,g in d.groupby('area'):
        train=d[d.area!=area]
        if test=='buffer':
            xy=g.block.str.split('_',expand=True).astype(int).drop_duplicates().values
            xx=train.block.str.split('_',expand=True).astype(int).values
            train=train[np.max(abs(xx[:,None,:]-xy[None,:,:]),axis=2).min(axis=1)>1]
        if g.y.value_counts().reindex([0,1],fill_value=0).min()<2 or train.y.nunique()<2:continue
        base=['z','z2','relief']+([] if test=='contrast' else ['effort','years','sources'])
        g=g.copy()
        for name,extra in [('env',[]),('old',['cif_day']),('new',['fixed'])]:
            g[name]=predict(train,g,base+extra)
        for (zone,block),v in g.groupby(['area','block']):
            if v.y.nunique()<2:continue
            y=v.y.values
            local.append([target,test,zone,block,len(v),y.sum(),*[auc(y,v[k].values) for k in ['cif_day','fixed','env','old','new']]])
        y=g.y.values
        rows.append([target,test,area,len(g),y.sum(),*[auc(y,g[k].values) for k in ['cif_day','fixed','env','old','new']],*[np.mean((expit(g[k])-y)**2) for k in ['old','new']]])
columns='taxon test area n presence raw corrected env old new brier0 brier1'.split()
a=pd.DataFrame(rows,columns=columns)
a.to_csv(out/'areas.csv',index=False)
b=pd.DataFrame(local,columns=columns[:3]+['block']+columns[3:-2])
b.to_csv(out/'blocks.csv',index=False)
pd.DataFrame(coverage,columns='taxon test n presence strict areas blocks'.split()).to_csv(out/'coverage.csv',index=False)
summary=[]
for scale,table in [('area',a),('local',b)]:
 for (taxon,test),g in table.groupby(['taxon','test']):
    j=g.groupby('area').mean(numeric_only=True)
    v=j.mean()
    diff=j.new-j.old
    low,high=np.quantile(rng.choice(diff.to_numpy(),size=(10000,len(j))).mean(axis=1),[.025,.975]) if len(j)>=4 else (np.nan,np.nan)
    summary.append([scale,taxon,test,len(j),len(g),g.n.sum(),g.presence.sum(),v.raw,v.corrected,v.env,v.old,v.new,diff.mean(),low,high,(diff>0).sum(),v.get('brier0'),v.get('brier1')])
s=pd.DataFrame(summary,columns='scale taxon test areas groups n presence raw corrected env old new delta low high wins brier0 brier1'.split())
s.to_csv(out/'summary.csv',index=False)
print(s[s.test.isin(['main','strict','known'])].round(5).to_string(index=False))
