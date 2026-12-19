import numpy as np,pandas as pd,glob,os
from scipy.stats import spearmanr
os.makedirs('results',exist_ok=True)
rows=[]
for region in ['Japan','Taiwan','Tenerife']:
 files=glob.glob('points-'+region+'-*/*_point.csv')
 if not files:continue
 d=pd.concat([pd.read_csv(f) for f in sorted(files)],ignore_index=True)
 print(region,len(d))
 for f in glob.glob('points-'+region+'-*/cross.csv'):print(pd.read_csv(f).to_string(index=False));pd.read_csv(f).to_csv('results/'+region+'_cross.csv',index=False)
 d['both']=(d.S+d.L)/2
 d.to_csv('results/'+region+'.csv',index=False)
 print(d[['id','z','low','Sn','Ln','both']].round(4).to_string(index=False))
 d=d[(d.Sn>=12)&(d.Ln>=12)&(d.months>=20)&(d.n>=300)].copy()
 h=pd.read_csv('humid-'+region+'/morning.csv')
 d=d.merge(h[['id','humid','n','months']],on='id',suffixes=('','_dry'),how='left')
 d.loc[(d.n_dry<300)|(d.months_dry<20),'humid']=np.nan
 d.to_csv('results/'+region+'.csv',index=False)
 for subset,raw in [('all',d),('mountain',d[d.z>=300])]:
  if len(raw)<8:print(subset,'insufficient',len(raw));continue
  for outcome in ['low','humid','fog']:
   a=raw.dropna(subset=[outcome]).reset_index(drop=True)
   if len(a)<8:continue
   if outcome=='fog' and (a.fog>0).sum()<4:continue
   y=a[outcome].values*100
   out=a[['id','z',outcome]].copy()
   for feature in ['z','both','S','L','z75','both75','S75','L75']:
    name=feature.removesuffix('75')
    X=a[['z'] if name=='z' else ['z',name]].values
    pred=[]
    for i in range(len(a)):
     train=np.arange(len(a))!=i
     if feature.endswith('75'):
      train &= np.hypot((a.x-a.x.iloc[i])*91,(a.y-a.y.iloc[i])*111).values>=75
      if train.sum()<5:break
     Z=(X-X[train].mean(0))/np.maximum(X[train].std(0),1e-8)
     M=Z[train]
     mu=y[train].mean()
     w=np.linalg.solve(M.T@M+np.eye(M.shape[1]),M.T@(y[train]-mu))
     pred.append(np.clip(mu+Z[i]@w,0,100))
    if len(pred)!=len(a):continue
    out['pred_'+feature]=pred
    rmse=np.mean((y-pred)**2)**.5
    mae=np.mean(abs(y-pred))
    row=[region,subset,outcome,feature,len(y),round(rmse,4),round(mae,4),round(spearmanr(y,pred).statistic,3)]
    rows.append(row);print(*row)
   e0=(y-out.pred_z.to_numpy())**2
   e1=(y-out.pred_both.to_numpy())**2
   out['delta_sq']=e1-e0
   if outcome!='fog':
    rng=np.random.default_rng(20261219)
    idx=rng.integers(len(y),size=(5000,len(y)))
    diff=np.sqrt(e1[idx].mean(1))-np.sqrt(e0[idx].mean(1))
    print('paired error resampling',region,subset,outcome,(e1<e0).sum(),np.quantile(diff,[.025,.975]))
    for base,extra in [('z','S'),('z75','S75')]:
     if 'pred_'+extra not in out:continue
     u=(y-out['pred_'+base].to_numpy())**2
     v=(y-out['pred_'+extra].to_numpy())**2
     delta=np.sqrt(v[idx].mean(1))-np.sqrt(u[idx].mean(1))
     print('S-check',region,subset,outcome,extra,(v<u).sum(),np.quantile(delta,[.025,.975]))
   out.to_csv('results/'+region+'_'+subset+'_'+outcome+'.csv',index=False)
pd.DataFrame(rows,columns=['region','subset','target','feature','n','RMSE_pp','MAE_pp','rho']).to_csv('results/metrics.csv',index=False)
assert rows
