from model import predict,roc_auc_score
import numpy as np,pandas as pd,os
d=pd.read_csv('points.csv.gz')
d=d[(d.region!='other')&(d.quality!='coarse')].copy()
d['z2']=(d.z/1000)**2
rows=[];groups=[];detail=[]
def run(q,name,features,extras,scenario):
 if not len(q):return
 b=q.groupby('unit').agg(dict(target='max',key='size',**{k:'mean' for k in ['x','y','z','z2','source']+features+extras})).reset_index()
 b.key=np.log1p(b.key)
 y=b.target.values
 for k in features:
  groups.append([name,scenario,k,len(y),y.sum(),b.loc[y==1,k].mean(),b.loc[y==0,k].mean()])
 if y.sum()<4 or (1-y).sum()<4:return
 for size in [.2,.5]:
  block=np.floor(b.x/size).astype(int)*1000+np.floor(b.y/size).astype(int)
  # each test block scored by its own training complement
  test=np.unique(block)[:,None]==block.values[None,:]
  train=~test
  if min(train@y)<2 or min(train@(1-y))<2:continue
  for space in [0,1]:
   for effort in [0,1]:
    cols=['z','z2','source']+['x','y']*space+['key']*effort+extras
    def fit(c):
     p,beta=predict(b[c].values.astype(float),y,train,test)
     return -np.log(np.clip(np.where(y,p,1-p),1e-12,1)),roc_auc_score(y,p),beta
    l0,auc0,_=fit(cols)
    for k in features:
     if not b[k].std()>1e-12:continue
     l1,auc1,beta=fit(cols+[k])
     rows.append([name,scenario,k,len(y),sum(y),size,space,effort,auc0,auc1,100*(1-l1.mean()/l0.mean()),beta])
     if size==.5 and space and effort:
      t=pd.DataFrame(dict(block=block,base=l0,plus=l1)).groupby('block').sum().values
      r=t[np.random.default_rng(444).integers(len(t),size=(2000,len(t)))].sum(1)
      detail.append([name,scenario,k,len(t),*np.percentile(100*(1-r[:,1]/r[:,0]),[2.5,97.5])])
def subsets(q):
 yield 'main',q[q.region=='Kyushu']
 yield 'known',q[(q.region=='Kyushu')&(q.quality=='known')]
 yield 'recent',q[(q.region=='Kyushu')&(q.year>=2011)]
 yield 'island',q[q.region=='Yakushima']
 yield 'no_major_focal_source',q[(q.region=='Kyushu')&~q.datasetKey.str.startswith('ddc02a7f')]
for name,q in subsets(d[d.valid]):
 run(q,name,['annual','day','night','july'],[],'MCI')
if os.path.exists('site_metrics.csv'):
 p=pd.read_csv('site_metrics.csv')
 v=d.merge(p,on=['x','y','region'])
 for name,q in subsets(v):
  run(q,name,['ambient','cloud'],['sub'],'weather')
 e=pd.read_csv('events.csv.gz')
 for (cut,w),u in e[e.n>0].groupby(['cut','window']):
  v2=v.merge(u.groupby('site').mean(numeric_only=True).reset_index(),on='site')
  for name,q in subsets(v2):
   f=['relief','hours30','hours50','hours75','hours100','load30','load50','load75','load100']
   if w==3:f+=['run30','run50','run75','run100']
   run(q,name,f,['sub','cloud','pred'],f'cut{cut}_w{w}')
r=pd.DataFrame(rows,columns='area scenario feature n pos size space effort auc0 auc1 gain beta'.split())
r.to_csv('fits.csv',index=False)
s=r.groupby(['area','scenario','feature','n','pos']).agg(auc0=('auc0','median'),auc1=('auc1','median'),gain=('gain','median'),wins=('gain',lambda x:(x>0).sum()),tests=('gain','size'),beta=('beta','median')).reset_index()
s.to_csv('results.csv',index=False)
pd.DataFrame(groups,columns='area scenario feature n pos focal other'.split()).to_csv('groups.csv',index=False)
pd.DataFrame(detail,columns='area scenario feature blocks lo hi'.split()).to_csv('intervals.csv',index=False)
print(s.query("scenario=='MCI' or (area=='main' and scenario in ['weather','cut0.0_w3','cut0.0_w1'])").round(4).to_string(index=False))
