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

ex=pd.read_csv('exposure/counter.csv.gz')
land=pd.read_csv('geom/islands.csv')
land=land[land.island!='other']
for t in ['main','dense','gross','onset1','onset6','strict','matched','center','annual','log','exclude_top','support']:
 for target in targets:
    d=panel(t,target).merge(land,on=['unit','block'],validate='1:1')
    z=ex[ex.spec==('dense' if t=='dense' else 'main')]
    d=d.merge(z,on=['unit','location'],validate='1:1')
    if t=='support':d=d[(d.wet==0)|(d.matched>=.75*d.wet)]
    if t=='strict':d=d[d.below==0]
    d.loc[d.area=='SouthIslands','area']=np.where(d.loc[d.area=='SouthIslands','block'].str.split('_').str[0].astype(int)>=524,'South_E','South_W')
    if t=='main' and target==targets[0]:
        for name,g in d.groupby('island'):
            print(name,g[['observed','potential','avoided','gross','wet','matched','rewet','longest']].describe())
    for name,g in d.groupby('island'):
        coverage.append([t,target,name,len(g),g.y.sum(),g.sector.nunique(),g.matched.sum()/max(1,g.wet.sum()),*g['observed potential avoided gross dry wet rainmax rewet longest'.split()].mean()])
    base=['z','z2','relief','effort','years','sources','cif_annual' if t=='annual' else 'cif_day']
    if t=='log':
        d['avoided']=np.arcsinh(d.avoided)
        d['rewet']=np.log1p(d.rewet)
        d['longest']=np.log1p(d.longest)
    wet={'onset1':'rewet1','onset6':'rewet6'}.get(t,'rewet')
    gain='gross' if t=='gross' else 'avoided'
    trio=[gain,wet,'longest']
    models={'MCI':[],'joint':trio,'load':['potential'],'all':['potential']+trio,'climate':['potential','dry','rainmax'],'adjusted':['potential','dry','rainmax']+trio,'VPD':[gain],'rewet':[wet],'longest':['longest']}
    main=d[d.island=='Kyushu']
    island=d[d.island=='Yakushima']
    def apply(train,test):
        if train.y.nunique()<2 or test.empty:return None
        assert not set(train.unit)&set(test.unit)
        g=test.copy()
        for model,cols in models.items():g[model]=predict(train,g,base+cols)
        return g
    def score(g,where,fold):
        if g is None or g.y.nunique()<2:return
        y=g.y.values
        for m in models:
            v=g[m].values
            rows.append([t,target,where,fold,m,len(g),sum(y),auc(y,v),np.mean((expit(v)-y)**2),np.mean(np.logaddexp(0,v)-y*v)])
        if t=='main' and where=='transfer':
            local.append(g[['sector','y','MCI','joint','all']].assign(taxon=target))
    for area,g in main.groupby('area'):
        score(apply(main[main.area!=area],g),'mainland',area)
    score(apply(main,island),'transfer','Yakushima')
    for field in ['quadrant','sector']:
        hold=[apply(island[island[field]!=k],g) for k,g in island.groupby(field)]
        if hold and all(g is not None for g in hold):
            score(pd.concat(hold),'island_'+field,'pooled')
a=pd.DataFrame(rows,columns='test taxon domain fold model n positive auc brier loss'.split())
a.to_csv(out/'all.csv.gz',index=False)
a.query("test=='main'").to_csv(out/'folds.csv',index=False)
pd.DataFrame(coverage,columns='test taxon domain n positive sectors support observed potential avoided gross dry wet rainmax rewet longest'.split()).to_csv(out/'coverage.csv',index=False)
pairs=[('MCI','joint'),('MCI','all'),('MCI','VPD'),('MCI','rewet'),('MCI','longest'),('MCI','load'),('load','all'),('climate','adjusted')]
pred=pd.concat(local)
result=[]
for (test,taxon,domain),g in a.groupby(['test','taxon','domain']):
 for ref,model in pairs:
    if test!='main' and model not in ['joint','all']:continue
    r0=g[g.model==ref].set_index('fold')
    r1=g[g.model==model].set_index('fold')
    delta=r1.auc-r0.auc
    lo=hi=np.nan
    if domain=='mainland' and len(delta)>=4:
        lo,hi=np.quantile(rng.choice(delta.values,(10000,len(delta))).mean(1),[.025,.975])
    if domain=='transfer' and test=='main' and ref=='MCI' and model in ['joint','all']:
        b=pred[pred.taxon==taxon]
        # Paired sector-resampling on fixed out-of-island predictions.
        sectors,ii=np.unique(b.sector,return_inverse=True)
        W=rng.multinomial(len(sectors),np.ones(len(sectors))/len(sectors),10000)[:,ii].astype(float)
        pos=b.y.values==1
        den=W[:,pos].sum(1)*W[:,~pos].sum(1)
        def boot(name):
            x=b[name].values
            gap=x[pos,None]-x[None,~pos]
            z=(W[:,pos]@((gap>0)+.5*(gap==0))*W[:,~pos]).sum(1)
            return z[den>0]/den[den>0]
        lo,hi=np.quantile(boot(model)-boot(ref),[.025,.975])
    result.append([test,taxon,domain,ref,model,len(delta),r0.n.sum(),r0.positive.sum(),r0.auc.mean(),r1.auc.mean(),delta.mean(),lo,hi,(delta>0).sum(),r0.brier.mean(),r1.brier.mean(),100*(1-r1.loss.mean()/r0.loss.mean())])
s=pd.DataFrame(result,columns='test taxon domain ref model folds n positive auc0 auc1 delta lo hi wins brier0 brier1 loss_gain_pct'.split())
s.to_csv(out/'summary.csv',index=False,float_format='%.9g')
print(s.query("test=='main' and ref=='MCI' and model=='joint'").round(4).to_string(index=False))
