import numpy as np,pandas as pd,glob,os
from scipy.stats import spearmanr
os.makedirs('results',exist_ok=True)
rows=[]
for region in ['Japan','Taiwan','Tenerife']:
 files=glob.glob('points-'+region+'-*/*_point.csv')
 if not files:continue
 d=pd.concat([pd.read_csv(f) for f in sorted(files)],ignore_index=True)
 print(region,len(d))
 for f in glob.glob('points-'+region+'-*/cross.csv'):print(pd.read_csv(f).to_string(index=False))
 d['both']=(d.S+d.L)/2
 d.to_csv('results/'+region+'.csv',index=False)
 print(d[['id','z','low','Sn','Ln','both']].round(4).to_string(index=False))
 d=d[(d.Sn>=12)&(d.Ln>=12)&(d.months>=20)&(d.n>=300)].copy()
 for subset,a in [('all',d),('mountain',d[d.z>=300])]:
  if len(a)<8:print(subset,'insufficient',len(a));continue
  for outcome in ['low','fog']:
   if outcome=='fog' and (a.fog>0).sum()<4:continue
   y=a[outcome].values*100
   out=a[['id','z',outcome]].copy()
   for feature in ['z','both','S','L']:
    X=a[['z'] if feature=='z' else ['z',feature]].values
    pred=[]
    for i in range(len(a)):
     train=np.arange(len(a))!=i
     Z=(X-X[train].mean(0))/np.maximum(X[train].std(0),1e-8)
     M=Z[train]
     mu=y[train].mean()
     w=np.linalg.solve(M.T@M+np.eye(M.shape[1]),M.T@(y[train]-mu))
     pred.append(np.clip(mu+Z[i]@w,0,100))
    out['pred_'+feature]=pred
    rmse=np.mean((y-pred)**2)**.5
    mae=np.mean(abs(y-pred))
    row=[region,subset,outcome,feature,len(y),round(rmse,4),round(mae,4),round(spearmanr(y,pred).statistic,3)]
    rows.append(row);print(*row)
   out.to_csv('results/'+region+'_'+subset+'_'+outcome+'.csv',index=False)
pd.DataFrame(rows,columns=['region','subset','target','feature','n','RMSE_pp','MAE_pp','rho']).to_csv('results/metrics.csv',index=False)
assert rows
