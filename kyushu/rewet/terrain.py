import pandas as pd,numpy as np
d=pd.read_csv('points.csv.gz').drop_duplicates(['x','y'])
a=pd.read_csv('rewet/local_0.5_10.csv').merge(d[['x','y','z']],on=['x','y'],validate='one_to_one')
assert len(a)==5997
a['band']=pd.cut(a.z,[-1,250,500,750,1000,1500,3000],right=False)
a['hit']=a.onsets*a.return24
a['zero']=a.wet_hours==0
rows=[]
for support,x in [('all',a),('strict',a[a.strict])]:
 for (region,band),b in x.groupby(['region','band'],observed=True):
  rows.append([support,region,band,len(b),b.onsets.sum(),b.hit.sum()/b.onsets.sum(),b.return24.mean(),b.wait.mean(),b.peak.median(),b.wet_hours.median(),b.zero.sum()])
t=pd.DataFrame(rows,columns='support region band n events rate mean_rate mean_wait peak wet zero'.split())
t.to_csv('rewet/terrain.csv',index=False)
print(t.round(3).to_string(index=False))
print(a.groupby('region').z.describe())
