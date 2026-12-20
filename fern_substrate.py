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


tag=pd.read_csv('tags/tag.csv')
tag=tag[tag.taxon.isin(targets)]
base=['z','z2','relief','effort','years','sources','cif_day']
rain=['rainhours','rainhits','rainmax','rainload']
groups={'trunk_example':['Vandenboschia auriculata'],'rock_example':['Hymenophyllum riukiuense'],
 'Shikoku_rock':['Hymenophyllum barbatum','Vandenboschia kalamocarpa'],
 'Shikoku_dual':['Pyrrosia lingua','Lepisorus thunbergianus'],
 **{k:r.loc[r.taxon==k,'species'].unique() for k in targets}}
scores=[];counts=[]
for spec in ['main','weak','strong']:
 env=ex[ex.spec==spec].merge(land,on='unit')
 d=panel('main','none').merge(env,on=['unit','block','location'],validate='1:1')
 d.loc[d.area=='SouthIslands','area']=np.where(d.loc[d.area=='SouthIslands','block'].str.split('_').str[0].astype(int)>=524,'South_E','South_W')
 for island,g in d.groupby('island'):
    g=g.reset_index(drop=True)
    if spec=='main':
        for name,sub in [('all',targets)]+[(k,[k]) for k in targets]:
            a=tag[tag.taxon.isin(sub)]
            z=set(g.unit)&set(r[r.taxon.isin(sub)].unit)
            w=z&set(a[a.wood].unit);b=z&set(a[a.rock].unit)
            counts.append([island,name,len(g),len(z),len(w-b),len(b-w),len(w&b),len(z-w-b)])
    for name,spp in groups.items():
        g['y']=g.unit.isin(r[r.taxon==name].unit if name in targets else r[r.species.isin(spp)].unit).astype(int)
        if spec=='main' and name in targets:
            assert g.y.sum()==next(row[3] for row in counts if row[:2]==[island,name])
        if g.y.sum()<3:continue
        for scheme in (['area','block'] if island=='Kyushu' else ['sector','quadrant']):
            pred=np.full((len(g),4),np.nan)
            for key,v in g.groupby(scheme):
                tr=g[g[scheme]!=key]
                if tr.y.nunique()<2:continue
                for j,cols in enumerate([base,base+['extra'],base+rain,base+rain+['extra']]):
                    pred[v.index,j]=predict(tr,v,cols)[0]
            for area,v in g.groupby('area'):
                y=v.y.values
                p=pred[v.index]
                if not np.isfinite(p).all() or min(y.sum(),len(y)-y.sum())<2:continue
                scores.append([spec,island,name,scheme,area,len(v),y.sum()]+[auc(y,s) for s in p.T]+[np.mean((expit(s)-y)**2) for s in p.T])
pd.DataFrame(counts,columns='island group cells recorded tree_only rock_only both neither'.split()).to_csv(out/'support.csv',index=False)
s=pd.DataFrame(scores,columns='spec island group scheme area n positive mci plus rain full b0 b1 b2 b3'.split())
s.to_csv(out/'areas.csv',index=False)
s['gain']=s.plus-s.mci
s['rain_gain']=s.full-s.rain
s['win']=s.gain>0
a=s.groupby(['spec','island','group','scheme'])
m=a[['mci','plus','gain','rain_gain','b0','b1','b2','b3']].mean().join(a[['n','positive','win']].sum()).join(a.size().rename('areas'))
m.to_csv(out/'summary.csv')
print(m.loc['main'].round(4).to_string())
