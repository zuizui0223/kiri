"""Run in kyushu/. Training inputs use only other ferns, including location and effort."""
import pandas as pd,numpy as np
from scipy.stats import spearmanr,false_discovery_control
from sklearn.metrics import roc_auc_score
out='community/'
d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
s=pd.read_csv('site_metrics.csv')
v=np.load('july.npz')['vpd'].reshape(31,24,-1)[:,:9].reshape(279,-1)
s['moist']=-np.quantile(v,.9,axis=0)
s['lowmean']=-s.ambient
e=pd.read_csv('events.csv.gz').query('n>0 and cut==0')
for w in [1,3]:
 s['relief'+str(w)]=s.site.map(e[e.window==w].groupby('site').relief.mean())
a=d[(d.target==0)&d.species.notna()].merge(s,on=['x','y','region'],validate='many_to_one')
assert 'Hymenophyllaceae' not in set(a.family)
a['major']=a.datasetKey.str.startswith('848f7570')
a['early']=a.year<=2010
metrics=['moist','lowmean','cloud','relief1','relief3']
results=[];effects=[];matched=[];coverage=[]
def run(q,scenario,width,penalty):
 b=q.groupby('unit').agg(dict(region='first',z='mean',x='mean',y='mean',species='nunique',key='size',major='mean',early='mean',sub='mean',datasetKey=lambda x:x.mode().iloc[0],**{k:'mean' for k in metrics}))
 idx=b.index
 X=pd.crosstab(q.unit,q.species).loc[idx].gt(0).astype(float)
 fam=q.drop_duplicates('species').set_index('species').loc[X.columns,'family']
 F=pd.get_dummies(fam,dtype=float).values
 X=X.values/b.species.to_numpy()[:,None]
 # Random effects at family and species levels on mean community membership
 H=np.column_stack([X@F,X])
 Z=np.column_stack([b.z,b.z**2,b.x,b.y,np.log1p(b.key),np.log1p(b.species),b.major,b.early,b['sub']])
 g=(np.floor(b.x/width)*1000+np.floor(b.y/width)).values
 main=b.region.eq('Kyushu').values
 g[~main]=-1
 pred=np.full((len(b),len(metrics)),np.nan);base=pred.copy()
 for group in np.unique(g):
  test=g==group
  for j,k in enumerate(metrics):
   y=b[k].values
   tr=main&~test&np.isfinite(y)
   assert not np.any(tr&test)
   zz=(Z-Z[tr].mean(0))/np.maximum(Z[tr].std(0),1e-6)
   A=np.column_stack([np.ones(len(b)),zz,H])
   P=np.r_[0,np.ones(Z.shape[1])*.01,np.ones(H.shape[1])*penalty]
   coef=np.linalg.solve(A[tr].T@A[tr]+np.diag(P),A[tr].T@y[tr])
   base[test,j]=A[test,:-H.shape[1]]@coef[:-H.shape[1]]
   pred[test,j]=H[test]@coef[-H.shape[1]:]
   if group==-1 and scenario=='primary':
    vals=np.where((X[tr]>0).sum(0)>0,F@coef[-H.shape[1]:-X.shape[1]]+coef[-X.shape[1]:],np.nan)
    for sp,f,n,val in zip(fam.index,fam,(X[tr]>0).sum(0),vals):
     if n:effects.append([k,f,sp,n,val])
 # target labels first used here
 t=d[d.target==1]
 if scenario=='major_only':t=t[t.datasetKey.str.startswith('848f7570')]
 if scenario=='other_source':t=t[~t.datasetKey.str.startswith('848f7570')]
 if scenario=='recent':t=t[t.year>=2011]
 b['target']=idx.isin(t.unit).astype(int)
 for region,mask in [('Kyushu',main),('Yakushima',~main)]:
  u=b[mask].copy();y=u.target.values
  coverage.append([scenario,region,len(u),sum(y),(X[mask].sum(0)>0).sum()])
  if not len(u) or len(np.unique(y))<2:continue
  # Hold provider, geography, terrain and observed nonfocal richness approximately fixed.
  u['box']=np.floor(u.x/.5)*1000+np.floor(u.y/.5)
  u['band']=np.floor(u.z/200)
  u['rich']=np.minimum(u.species,5)
  keys=['box','band','rich','datasetKey']
  sets=[ix for ix in u.groupby(keys).indices.values() if np.ptp(y[ix])>0]
  for j,k in enumerate(metrics):
   score=pred[mask,j];env=u[k].values;ok=np.isfinite(env)
   r=spearmanr(score[ok],env[ok]-base[mask,j][ok]).statistic if ok.sum()>3 else np.nan
   auc=roc_auc_score(y,score)
   results.append([scenario,region,k,len(y),sum(y),ok.sum(),r,auc])
   if not sets:continue
   rng=np.random.default_rng(423)
   num=den=nc=nt=0;sim=np.zeros(4999)
   for ix in sets:
    yy=y[ix];ss=score[ix];ss=ss-ss.mean()
    nc+=yy.sum();nt+=len(ix);num+=yy@ss;den+=((yy-yy.mean())**2).sum()
    sim+=rng.permuted(np.broadcast_to(ss,(len(sim),len(ix))),axis=1)@yy
   matched.append([scenario,region,k,len(sets),nt,nc,num/den/score.std(),(1+(abs(sim)>=abs(num)-1e-14).sum())/5000])
for name,q,w,p in [('primary',a,.5,10),('small_blocks',a,.2,10),('less_pooling',a,.5,2),('more_pooling',a,.5,50),('major_only',a[a.major],.5,10),('other_source',a[a.major],.5,10),('recent',a[a.year>=2011],.5,10)]:
 run(q,name,w,p)
r=pd.DataFrame(results,columns='scenario region metric n cases n_env rho_residual auc'.split())
m=pd.DataFrame(matched,columns='scenario region metric strata n cases delta_sd p'.split())
m['q_primary']=np.nan
ii=m.scenario=='primary'
m.loc[ii,'q_primary']=false_discovery_control(m.loc[ii,'p'])
for f,t in [('evaluation',r),('matched',m),('weights',pd.DataFrame(effects,columns='metric family species grids weight'.split())),('coverage',pd.DataFrame(coverage,columns='scenario region grids cases species'.split()))]:
 t.to_csv(out+f+'.csv',index=False)
print(r.merge(m,on=['region','scenario','metric'],how='left').query("scenario=='primary' or (metric=='moist' and region=='Kyushu')").round(4).to_string(index=False))
