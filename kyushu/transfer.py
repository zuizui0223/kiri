from model import predict,roc_auc_score
import numpy as np,pandas as pd
d=pd.read_csv('points.csv.gz')
d=d[(d.region=='Kyushu')&(d.quality!='coarse')].copy()
d['z2']=(d.z/1000)**2

rows=[]
def run(q,features,extras,name):
 for split in [2010,2020]:
  old=set(d[d.year<=split].unit)
  fit_split(q,features,extras,name,old,split)
def fit_split(q,features,extras,name,old,split):
 q=q[(q.year<=split)|(((q.quality=='known')|(split==2010))&~q.unit.isin(old))].copy()
 q['new']=q.year>split
 b=q.groupby(['new','unit']).agg(dict(target='max',key='size',**{k:'mean' for k in ['x','y','z','z2','source']+features+extras})).reset_index()
 y=b.target.to_numpy();new=b.new.to_numpy()
 b.key=np.log1p(b.key)
 info=[name,split,len(y)-sum(new),sum(y[~new]),sum(new),sum(y[new])]
 print(info)
 if y[new].sum()<2 or (1-y[new]).sum()<2 or y[~new].sum()<4:return
 for size in [.2,.5]:
  g=np.floor(b.x/size).astype(int)*1000+np.floor(b.y/size).astype(int)
  same=np.unique(g[new])[:,None]==g.values[None,:]
  train=~same&~new;test=same&new
  if min(train@y)<2:continue
  for space in [0,1]:
   for effort in [0,1]:
    cols=['z','z2','source']+['x','y']*space+['key']*effort+extras
    def fit(c):
     p,beta=predict(b[c].values.astype(float),y,train,test)
     return -np.log(np.clip(np.where(y[new],p,1-p),1e-12,1)).mean(),roc_auc_score(y[new],p),beta
    l0,a0,_=fit(cols)
    for k in features:
     if q[k].std()>1e-12:
      l1,a1,beta=fit(cols+[k])
      rows.append(info+[size,space,effort,k,a0,a1,100*(1-l1/l0),beta])
run(d[d.valid],['annual','day','night','july'],[],'MCI')
p=pd.read_csv('site_metrics.csv')
v=d.merge(p,on=['x','y','region'])
run(v,['ambient','cloud'],['sub'],'weather')
e=pd.read_csv('events.csv.gz')
for (cut,w),u in e[e.n>0].groupby(['cut','window']):
 v2=v.merge(u.groupby('site').mean(numeric_only=True).reset_index(),on='site')
 run(v2,['relief','hours50','load50','run50'],['sub','cloud','pred'],f'cut{cut}_w{w}')
r=pd.DataFrame(rows,columns='scenario split train train_pos test test_pos size space effort feature auc0 auc1 gain beta'.split())
r.to_csv('transfer.csv',index=False)
if len(r):print(r.groupby(['scenario','split','feature'])[['auc0','auc1','gain','beta']].median())
