from pathlib import Path
import numpy as np,pandas as pd
out=Path('ext_out')
m=pd.read_csv(out/'cal_regions.csv')
rng=np.random.default_rng(1218)
rows=[]
for tag,t in [('new',m[m.panel=='new']),('prior',m[m.panel=='prior']),('low',m[m.obs<1])]:
 for metric in ['rho','pair','MAE','localMAE','RMSE','biasAbs']:
  p=t.pivot(index='region',columns='model',values=metric)
  for control in ['common','equal']:
   for model in ['humidity','shift']:
    v=(p[model]-p[control]).dropna().values
    if len(v)<2:continue
    loo=(v.sum()-v)/(len(v)-1)
    ci=np.quantile(rng.choice(v,(10000,len(v))).mean(1),[.025,.975])
    rows.append([tag,metric,model,control,len(v),v.mean(),*ci,loo.min(),loo.max()])
pd.DataFrame(rows,columns='panel metric model control n delta lo hi omitMin omitMax'.split()).to_csv(out/'contrasts.csv',index=False)
