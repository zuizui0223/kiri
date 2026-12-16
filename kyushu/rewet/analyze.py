import pandas as pd,numpy as np
from scipy.stats import spearmanr,false_discovery_control
from sklearn.metrics import roc_auc_score
d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
a=d[(d.target==0)&d.species.notna()].copy()
a['major']=a.datasetKey.str.startswith('848f7570')
a['early']=a.year<=2010
assert 'Hymenophyllaceae' not in set(a.family)
rows=[]
def matched(u,score,y):
 # Compare within like sampling and elevation strata
 rng=np.random.default_rng(774)
 sets=[i for i in u.groupby(['box','band','rich','provider']).indices.values() if np.ptp(y[i])>0]
 if not sets or np.std(score)==0:return [0,0,0,np.nan,np.nan]
 num=den=nc=nt=0;sim=np.zeros(4999)
 for ix in sets:
  yy=y[ix];ss=score[ix]-score[ix].mean()
  nc+=yy.sum();nt+=len(ix);num+=yy@ss;den+=((yy-yy.mean())**2).sum()
  sim+=rng.permuted(np.broadcast_to(ss,(len(sim),len(ix))),axis=1)@yy
 return [len(sets),nt,nc,num/den/score.std(),(1+(abs(sim)>=abs(num)-1e-14).sum())/5000]
def evaluate(name,threshold,water):
 s=pd.read_csv(f'rewet/local_{threshold}_{water}.csv')
 q=a.merge(s,on=['x','y','region'],validate='many_to_one')
 if name=='strict':q=q[q.strict]
 if name=='other_source':q=q[q.major]
 if name=='multi':q=q[q.onsets>=3]
 # All axes point toward greater moisture
 q['fast']=-q.wait;q['short']=-q.peak;q['liquid']=np.log1p(q.dose)
 metrics=['return24','fast','short','liquid','excess','return6']
 b=q.groupby('unit').agg(dict(region='first',z='mean',x='mean',y='mean',species='nunique',key='size',major='mean',early='mean',sub='mean',**{k:'mean' for k in metrics+['wet_hours','burden','dry_hours']}))
 idx=b.index
 b['provider']=q.groupby(['unit','datasetKey']).size().reset_index(name='n').sort_values(['unit','n'],ascending=[True,False],kind='stable').drop_duplicates('unit').set_index('unit').datasetKey
 b['box']=np.floor(b.x/.5)*1000+np.floor(b.y/.5);b['band']=np.floor(b.z/200);b['rich']=np.minimum(b.species,5)
 X=pd.crosstab(q.unit,q.species).loc[idx].gt(0).astype(float)
 fam=q.drop_duplicates('species').set_index('species').loc[X.columns,'family']
 F=pd.get_dummies(fam,dtype=float).values
 X=X.values/b.species.to_numpy()[:,None]
 H=np.column_stack([X@F,X])
 Z=np.column_stack([b.z,b.z**2,b.x,b.y,np.log1p(b.key),np.log1p(b.species),b.major,b.early,b['sub']])
 if name=='adjust':Z=np.column_stack([Z,b.wet_hours,b.burden,b.dry_hours])
 main=b.region.eq('Kyushu').values
 g=b.box.to_numpy().copy();g[~main]=-1
 pred=np.full((len(b),len(metrics)),np.nan);base=pred.copy()
 for group in np.unique(g):
  test=g==group
  for cols in [[2],[0,1,3,4,5]]:
   y=b[metrics].values[:,cols]
   tr=main&~test&np.isfinite(y).all(1)
   assert not np.any(tr&test) and tr.sum()>5
   zz=(Z-Z[tr].mean(0))/np.maximum(Z[tr].std(0),1e-6)
   A=np.column_stack([np.ones(len(b)),zz,H])
   P=np.r_[0,np.ones(Z.shape[1])*.01,np.ones(H.shape[1])*10]
   B=A[tr]
   coef=np.linalg.solve(B.T@B+np.diag(P),B.T@y[tr])
   base[np.ix_(test,cols)]=A[test,:-H.shape[1]]@coef[:-H.shape[1]]
   pred[np.ix_(test,cols)]=H[test]@coef[-H.shape[1]:]
 t=d[d.target==1]
 if name=='other_source':t=t[~t.datasetKey.str.startswith('848f7570')]
 b['target']=idx.isin(t.unit).astype(int)
 for region,mask in [('Kyushu',main),('Yakushima',~main)]:
  u=b[mask].copy()
  for j,k in enumerate(metrics):
   env=u[k].values;ok=np.isfinite(env)
   sc=pred[mask,j]
   rho=spearmanr(sc[ok],env[ok]-base[mask,j][ok]).statistic if ok.sum()>3 and sc[ok].std()>0 and env[ok].std()>0 else np.nan
   for method,select,values in [('weather',ok,env),('community',np.ones(len(u),bool),sc)]:
    sub=u[select];y=sub.target.values;score=values[select]
    if len(np.unique(y))<2:continue
    rows.append([name,threshold,water,region,method,k,len(y),sum(y),ok.sum(),rho if method=='community' else np.nan,roc_auc_score(y,score),score[y==1].mean(),score[y==0].mean(),*matched(sub,score,y)])
for args in [('primary',.5,10),('adjust',.5,10),('multi',.5,10),('strict',.5,10),('other_source',.5,10),('low',.3,10),('high',.75,10),('trace',.5,1),('dense',.5,30)]:
 print(args,flush=True);evaluate(*args)
r=pd.DataFrame(rows,columns='scenario threshold water region method metric n cases n_env rho auc recorded other strata matched_n matched_cases delta_sd p'.split())
ii=(r.scenario=='primary')&r.p.notna()
r.loc[ii,'q']=false_discovery_control(r.loc[ii,'p'])
r.to_csv('rewet/tests.csv',index=False)
print(r[ii].round(4).to_string(index=False))
