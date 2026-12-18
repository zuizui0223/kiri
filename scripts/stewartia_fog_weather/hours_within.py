import numpy as np,csv
from sklearn.metrics import roc_auc_score,average_precision_score
A=np.load('hours.npy')
with open('hours_within.csv','w') as file:
 w=csv.writer(file,lineterminator='\n')
 w.writerow('task model sites positives macro_auc macro_ap median_auc n_auc_up n_auc_down'.split())
 for task in ['presence','onset']:
    files=[np.load(f'hours_{task}{i}.npz') for i in range(5)]
    idx=np.concatenate([v['idx'] for v in files]);s,y,b,t,f=A[idx,:5].T
    masks=[(s==i)&(y>=2023) for i in np.unique(s)]
    masks=[m for m in masks if f[m].sum()>0]
    for key in ['terrain_weather','cloud','lcl','both','contact']:
        p=np.concatenate([v[key] for v in files])
        auc=np.array([roc_auc_score(f[m],p[m]) for m in masks])
        ap=np.array([average_precision_score(f[m],p[m]) for m in masks])
        if key=='terrain_weather':baseline=auc
        w.writerow([task,key,len(masks),int(f[y>=2023].sum()),auc.mean(),ap.mean(),np.median(auc),sum(auc>baseline),sum(auc<baseline)])
