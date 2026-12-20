import pandas as pd,numpy as np,os,glob
from scipy.special import expit
from scipy.stats import spearmanr
from pathlib import Path
os.makedirs('out',exist_ok=True)
if Path('results/range_points.csv').exists():
 d=pd.read_csv('results/range_points.csv',dtype={'key':str})
else:
 frames=[]
 for f in sorted(Path('cases').rglob('paths.csv')):
  a=pd.read_csv(f,dtype={'station':str})
  assert a.groupby('station').size().eq(72).all()
  h=a.groupby('station').mean(numeric_only=True)
  g=pd.read_csv(f.parent/'eligible.csv',dtype={'key':str})
  frames.append(g.join(h,on='key'))
 d=pd.concat(frames,ignore_index=True)
 assert d.groupby('key').size().eq(2).all()
 cols=['net','climb','ridge']
 tr=pd.read_csv('freeze/train.csv')[cols]
 d['outside']=((d[cols]<tr.min())|(d[cols]>tr.max())).any(axis=1)
 for p,g in d.groupby('period'):
  a=np.load('freeze/'+p+'.npz')
  def f(x):
   return expit(a['env']+a['slopes']@np.arcsinh(x/50)).mean()
  ref=f(tr.median().values)
  d.loc[g.index,'base']=g['cif_'+p]
  for name,x in [('raw',g[cols]),('fixed',g[cols].clip(tr.min(),tr.max(),axis=1))]:
   d.loc[g.index,name]=g['cif_'+p]+[f(row)-ref for row in x.values]
 d['gap']=(d.z-d.h30).abs()
 d=d['area key x y z h30 relief gap period n months fog humid base fixed raw strict below_lowest_level_share outside net climb ridge'.split()]
 d.to_csv('out/points.csv',index=False)
assert not d.duplicated(['key','period']).any()
print('available',d.groupby('period').size())
main=(d.gap<=100)&(d.relief>=300)
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
d['range']=d.area
for area,g in d[main&(d.period=='day')].groupby('area'):
 if len(g)<2:continue
 la,lo=np.radians(g.y.values),np.radians(g.x.values)
 dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
 labels=fcluster(linkage(squareform(dist,checks=False),method='complete'),125,criterion='distance')
 for key,label in zip(g.key,labels):d.loc[d.key==key,'range']=area+'_'+str(label)
rows=[]
for panel,keep,y in [('main',main,'fog'),('compact',main,'fog'),('strict',main&d.strict,'fog'),('partial',main&(d.below_lowest_level_share<.99999),'fog'),('all_relief',d.gap<=100,'fog'),('unfiltered',d.z.notna(),'fog'),('unaligned',d.relief>=300,'fog'),('humid',main,'humid')]:
 for (area,p),g in d[keep].groupby(['range' if panel=='compact' else 'area','period']):
  if len(g)<3:continue
  v=g[y].values*100
  i,j=np.triu_indices(len(g),1)
  la,lo=np.radians(g.y.values),np.radians(g.x.values)
  dist=12742*np.arcsin(np.sqrt(np.sin((la[i]-la[j])/2)**2+np.cos(la[i])*np.cos(la[j])*np.sin((lo[i]-lo[j])/2)**2))
  ok=v[i]!=v[j]
  near=ok&(dist<=125)
  if panel=='main' and p=='day':print('GROUP',area,len(g),int(g.strict.sum()),int(g.outside.sum()),round(np.median(dist)),int((dist<=125).sum()))
  for k in ['base','fixed','raw']:
   x=g[k].values*100
   wins=.5+.5*np.sign((x[i]-x[j])*(v[i]-v[j]))
   rho=spearmanr(x,v).statistic if np.ptp(v)>0 and np.ptp(x)>0 else np.nan
   rows.append([panel,p,area,k,len(g),np.std(x-v),rho,ok.sum(),wins[ok].sum(),near.sum(),wins[near].sum(),np.mean(abs(x-g.base.values*100))])
s=pd.DataFrame(rows,columns='panel period area model n rmse rho pairs wins near nearwins shift'.split())
s.to_csv('out/scores.csv',index=False)
print('MAIN')
print(s[s.panel=='main'].to_csv(index=False,float_format='%.8f'))
print('ENDMAIN')
print(s.groupby(['panel','period','model']).agg({'area':'size','n':'sum','rmse':'mean','rho':'mean','pairs':'sum','wins':'sum','near':'sum','nearwins':'sum','shift':'mean'}).round(6).to_string())

for (panel,p),g in s[s.panel.isin(['main','compact'])].groupby(['panel','period']):
 b=g[g.model=='base'].set_index('area')
 a=g[g.model=='fixed'].set_index('area')
 diff=a[['rmse','rho']]-b[['rmse','rho']]
 print('BOTH',panel,p,diff[(diff.rmse<0)&(diff.rho>0)].index.tolist())
 for k in diff:
  x=diff[k].dropna().values
  if len(x):print('CI',panel,p,k,len(x),x.mean(),np.quantile(np.random.default_rng(77).choice(x,(10000,len(x))).mean(1),[.025,.975]))
for j,b in enumerate(np.array_split(d.index.to_numpy(),4)):
 print('START'+str(j))
 print(d.loc[b].drop(columns='range').to_csv(index=False))
 print('STOP'+str(j))
