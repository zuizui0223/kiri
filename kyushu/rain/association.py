import pandas as pd,numpy as np
from scipy.stats import false_discovery_control
d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
q=d[(d.target==0)&d.species.notna()].merge(pd.read_csv('rain/local_main.csv').drop(columns='z'),on=['x','y','region'],validate='many_to_one')
rows=[]
for reg,a in q.groupby('region'):
 cols=['frac','hit','dose','gain','excess']
 b=a.groupby('unit').agg(dict(z='mean',x='mean',y='mean',species='nunique',**{k:'mean' for k in cols}))
 b['provider']=a.groupby('unit').datasetKey.agg(lambda x:x.mode().iloc[0])
 b['box']=np.floor(b.x/.5)*1000+np.floor(b.y/.5)
 b['band']=np.floor(b.z/200);b['rich']=np.minimum(b.species,5)
 y=b.index.isin(d[d.target==1].unit).astype(int)
 for col in cols:
  x=b[col].values;assert np.isfinite(x).all()
  u=den=cnt=0;z=np.zeros(4999);rng=np.random.default_rng(49)
  for ix in b.groupby(['provider','box','band','rich']).indices.values():
   if not np.ptp(y[ix]):continue
   yy=y[ix]-y[ix].mean();xx=x[ix]-x[ix].mean()
   u+=xx@yy;den+=yy@yy;cnt+=len(ix)
   z+=rng.permuted(np.broadcast_to(xx,(len(z),len(ix))),axis=1)@yy
  rows.append([reg,col,len(y),y.sum(),x[y==1].mean(),x[y==0].mean(),cnt,u/den,(1+(abs(z)>=abs(u)-1e-12).sum())/5000 if np.std(z)>0 else np.nan])
r=pd.DataFrame(rows,columns='region metric n cases recorded other compared adjusted_diff p'.split())
ok=r.p.notna();r.loc[ok,'q']=false_discovery_control(r.loc[ok,'p'])
print(r.round(5).to_string(index=False));r.to_csv('rain/association.csv',index=False)
