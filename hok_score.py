import numpy as np,pandas as pd,os
from pathlib import Path
os.makedirs('out',exist_ok=True)
p=Path('results/hok_cases.csv')
if p.exists():
 d=pd.read_csv(p)
else:
 d=pd.read_csv('in/features.csv')
 d['common']=(d.offset_km.le(4)&d.top.between(0,20000)&d.dem.between(-50,4000)&d.base.between(-200,5000)&d.cover.between(.01,100)&d.grid_z.notna()&d.base.le(d.top))
 d['contact']=d.common&(d.top<=2000)&d.dem.between(d.base,d.top)
 d['speed']=np.hypot(d.u,d.v)
 d['dep']=d['T']-d.Td
 d['inv']=np.where((d.ps>97500)&(d.gp/9.80665>d.z),d.T975-d['T'],np.nan)
 d=d['station utc fog common contact z bowl rise sea speed dep inv blh lcc'.split()]
 print('CASES')
 print(d.to_csv(index=False,float_format='%.7f'))
 print('ENDCASES')
 d.to_csv('out/cases.csv',index=False)
assert len(d)==272 and d.fog.sum()==11 and d.common.sum()==144 and d.contact.sum()==5
assert d[['dep','speed','sea','rise','bowl','blh','lcc']].notna().all().all()
t=pd.to_datetime(d.utc,utc=True).dt.tz_convert('Asia/Tokyo')
d['hour']=t.dt.hour
d['day']=t.dt.date
d['humid']=(d.dep<=2)&(d.lcc>=.5)
d['valley']=d.humid&(d.speed<=3)&(d.bowl>=10)&((d.inv>0)|(d.blh<=200))&(d.hour<=9)
d['marine']=d.humid&(d.speed>=2)&(d.sea>=.5)
d['mountain']=d.humid&(d.speed>=2)&(d.rise>=30)
d['formation']=d.valley|d.marine|d.mountain
d['combined']=d.contact|d.formation
d['simple']=d.contact|d.humid
d['multi']=d[['valley','marine','mountain']].sum(axis=1)>1
d.to_csv('out/classified.csv',index=False)
print(d.groupby('station')[['z','bowl','rise']].mean())
print(d[d.fog==1].to_string(index=False))
print('overlap',d.multi.sum())
rows=[]
for group,m in [('common',d.common),('without_RJCK',d.common&(d.station!='RJCK')),('03',d.common&(d.hour==3)),('09',d.common&(d.hour==9)),('all',d.fog.notna())]:
 g=d[m]
 for k in ['contact','humid','simple','valley','marine','mountain','formation','combined']:
  if group=='all' and k in ['contact','simple']:continue
  y=g.fog==1;z=g[k]
  tp=(z&y).sum();fp=(z&~y).sum();fn=(~z&y).sum();tn=(~z&~y).sum()
  ba=.5*(tp/y.sum()+tn/(~y).sum())
  h=g.groupby('station')[['fog',k]].mean()
  rho=h.fog.rank().corr(h[k].rank()) if h[k].nunique()>1 else np.nan
  rows.append([group,k,len(g),y.sum(),tp,fp,fn,tn,ba,2*tp/(2*tp+fp+fn),rho])
s=pd.DataFrame(rows,columns='panel model n pos tp fp fn tn BA F1 rho'.split())
print('METRICS')
print(s.to_csv(index=False,float_format='%.6f'))
print('ENDMETRICS')
s.to_csv('out/metrics.csv',index=False)
rng=np.random.default_rng(12)
for block in ['day','station']:
 a=d[d.common]
 for k in ['contact','simple']:
  y=a.fog.values;diff=a.combined.values.astype(float)-a[k].values
  m=pd.DataFrame(dict(hit=diff*y,false=diff*(1-y),pos=y,neg=1-y)).groupby(a[block].values).sum().values
  x=rng.integers(0,len(m),(10000,len(m)))
  h,f,p,n=m[x].sum(1).T
  ok=(p*n)>0
  print('BA difference',block,k,ok.sum(),np.quantile(.5*(h[ok]/p[ok]-f[ok]/n[ok]),[.025,.975]))
