from pathlib import Path
import pandas as pd,numpy as np
out=Path('liq_out')
d=pd.read_csv(out/'features.csv',dtype={'STATION':str})
src=Path('lag/liquid_cal.py').read_text()
exec('from scipy.special'+src.split('from scipy.special')[1].split('out=Path')[0])
exec('def normalize'+src.split('def normalize')[1].split('p=[]')[0].replace('len(cols)*.25','2.5'))
v=d[d.year==2024]
rows=[]
for subset,drop in [('all',[]),('continental',['Hawaii','Alaska'])]:
 s=v[~v.region.isin(drop)]
 for r,t in s.groupby('region'):
  a=s[s.region!=r]
  for k,omit in {'full':[],'common':models['physics'],'noWater':['liquid','liquidShare'],'noGeometry':['depth','position','above'],'noLift':['liftNear'],'noInversion':['inversion'],'noUnder':['under']}.items():
   x=fit(a,t,[c for c in models['physics'] if c not in omit])
   rows.append([subset,r,k,100*abs(x-t.matched.values).mean()])
m=pd.DataFrame(rows,columns=['set','region','model','MAE'])
m.to_csv(out/'sensitivity.csv',index=False)
print(m.groupby(['set','model']).MAE.mean())
