# Follow-up to negative differences from rotated dates. Cluster uncertainty by box.
import pandas as pd,numpy as np
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
out=[]
for name in ['main','trace','day','nearest','dense','strict','separate']:
 s=pd.read_csv('rain/local_'+('main' if name in ('strict','separate') else name)+'.csv')
 if name=='strict':s=s[s.strict]
 a=d[(d.target==0)&d.species.notna()].merge(s.drop(columns='z'),on=['x','y','region'])
 t=d[d.target==1]
 if name=='separate':
  a=a[a.datasetKey.str.startswith('848f7570')];t=t[~t.datasetKey.str.startswith('848f7570')]
  a=a[a.unit.isin(d[(d.target==0)&~d.datasetKey.str.startswith('848f7570')].unit)]
 b=a.groupby('unit').agg(dict(z='mean',x='mean',y='mean',species='nunique',**{k:'mean' for k in ['hit','shifted','excess','rain_mm','wet_hours','free_hours','sub']}))
 b['provider']=a.groupby('unit').datasetKey.agg(lambda x:x.mode().iloc[0])
 b['box']=np.floor(b.x/.5)*1000+np.floor(b.y/.5)
 b['band']=np.floor(b.z/200);b['rich']=np.minimum(b.species,5)
 b['target']=b.index.isin(t.unit).astype(int)
 group=b.groupby(['provider','box','band','rich'])
 b=b[group.target.transform('nunique')==2]
 cols=['target','hit','shifted','excess','rain_mm','wet_hours','free_hours','sub']
 q=b[cols]-b.groupby(['provider','box','band','rich'])[cols].transform('mean')
 for metric,adj in [('hit',[]),('shifted',[]),('excess',[]),('excess',['shifted','wet_hours','free_hours','rain_mm','sub'])]:
  x=q[['target']+adj].values;y=q[metric].values
  coef=np.linalg.lstsq(x,y,rcond=None)[0][0]
  mats=[(x[ix].T@x[ix],x[ix].T@y[ix]) for ix in b.groupby('box').indices.values()]
  G,H=map(np.array,zip(*mats))
  w=np.random.default_rng(42).multinomial(len(G),np.ones(len(G))/len(G),size=4999)
  bb=(np.linalg.pinv(np.einsum('ij,jkl->ikl',w,G))@(w@H)[:,:,None])[:,0,0]
  out.append([name,metric,bool(adj),len(q),len(G),coef,*np.quantile(bb,[.025,.975])])
r=pd.DataFrame(out,columns='scenario metric adjusted n blocks difference low high'.split())
print(r.round(4).to_string(index=False));r.to_csv('rain/diagnostic.csv',index=False)
