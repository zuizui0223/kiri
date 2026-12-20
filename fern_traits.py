import pandas as pd,numpy as np,json
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
out=Path('validation')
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
 return b@fit.x,fit.x[-1]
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
 pos=a[a.species==target]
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

ex=pd.read_csv('exposure/leaf.csv.gz')
land=pd.read_csv('geom/islands.csv')
land=land[land.island!='other']

import itertools
traits=pd.read_csv('mesophyll.csv').set_index('species')
traits['mid']=(traits.low+traits.high)/2
species=sorted(set(r[r.taxon.isin(targets)].species)-{'?'})
base=['z','z2','relief','effort','years','sources','cif_day','rainhours','rainhits','rainmax','rainload']
def loss(y,v):return np.mean(np.logaddexp(0,v)-y*v)
for t in ['main','weak','strong','small','large','shade','exposed','center','strict','matched']:
 spec=t if t in set(ex.spec) else 'main'
 env=ex[ex.spec==spec].merge(land,on='unit')
 for sp in species:
    d=panel(t,sp).merge(env,on=['unit','block','location'],validate='1:1')
    d.loc[d.area=='SouthIslands','area']=np.where(d.loc[d.area=='SouthIslands','block'].str.split('_').str[0].astype(int)>=524,'South_E','South_W')
    m=d[d.island=='Kyushu'].copy()
    yk=d[d.island=='Yakushima']
    n=int(m.y.sum())
    if t=='main':coverage.append([sp,n,int(yk.y.sum()),m.loc[m.y==1,'area'].nunique(),sp in traits.index])
    if n<10:continue
    # Estimate the response to within-block wet-hour variation, controlling
    # for background climate, baseline MCI, elevation and sampling effort.
    m['within']=m.extra-m.groupby('block').extra.transform('mean')
    m['between']=m.extra-m.within
    factors=pd.get_dummies(m.area,dtype=float).add_prefix('region_')
    m=m.join(factors)
    def slope(b):
        if b.y.nunique()<2:return np.nan
        return predict(b,b,base+list(factors)+['between','within'])[1]
    beta=slope(m)
    if t=='main':
        omit=[slope(m[m.area!=k]) for k in sorted(m.area.unique())]
        se=np.sqrt((len(omit)-1)*np.var(omit))
    else:se=np.nan
    rows.append([sp,t,n,beta,se,beta-2.262*se,beta+2.262*se])
    if t!='main' or n<20:continue
    for area,g in list(m.groupby('area'))+[('Yakushima',yk)]:
        train=m[m.area!=area]
        if g.y.sum()<3 or g.y.nunique()<2 or train.y.nunique()<2:continue
        v0=predict(train,g,base)[0]
        v1=predict(train,g,base+['extra'])[0]
        y=g.y.values
        local.append([sp,area,int(y.sum()),auc(y,v0),auc(y,v1),loss(y,v0),loss(y,v1)])
a=pd.DataFrame(rows,columns='species test positives beta se lower upper'.split())
a.to_csv(out/'slopes.csv',index=False)
pd.DataFrame(coverage,columns='species Kyushu Yakushima areas measured'.split()).to_csv(out/'coverage.csv',index=False)
b=pd.DataFrame(local,columns='species area n auc0 auc1 loss0 loss1'.split())
b.to_csv(out/'regional.csv',index=False)
c=b[b.area!='Yakushima'].groupby('species').agg(areas=('area','size'),auc0=('auc0','mean'),auc1=('auc1','mean'),loss0=('loss0','mean'),loss1=('loss1','mean'))
c['change']=c.auc1-c.auc0
c['loss_gain']=100*(1-c.loss1/c.loss0)
c.to_csv(out/'predict.csv')
print(c.round(4))
def corr(x,y):
    rx=rankdata(x);ry=rankdata(y)
    return np.corrcoef(rx,ry)[0,1]
res=[]
for t,g in a.groupby('test'):
    v=g.set_index('species').join(traits,how='inner')
    for subset,z in [('eligible',v),('genus',v[v.index.str.startswith('Lepisorus ')]),('min20',v[v.positives>=20]),('no_thunbergianus',v.drop('Lepisorus thunbergianus',errors='ignore'))]:
        if len(z)<3:continue
        for col in ['mid','low','high']:
            rho=corr(z[col],z.beta)
            null=[corr(z[col],p) for p in itertools.permutations(z.beta)]
            res.append([t,subset,col,len(z),rho,np.mean(np.abs(null)>=abs(rho)-1e-10)])
q=pd.DataFrame(res,columns='test subset thickness n rho exact_p'.split())
q.to_csv(out/'trait.csv',index=False)
print(q.query("test=='main'"))
print(a[a.test=='main'].set_index('species').join(traits).round(4))
