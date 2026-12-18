import csv,numpy as np
from sklearn.metrics import average_precision_score as AP,roc_auc_score
from scipy.stats import spearmanr
A=np.load('hours.npy')
rows=[];diffs=[];counts=[]
def score(task,win,X,preds):
 s,y,b,t,f,r,prior=X[:,:7].T
 G,g=np.unique(b,return_inverse=True)
 K=len(G)
 W=np.random.default_rng(31).multinomial(K,np.ones(K)/K,2000)
 site,first,j=np.unique(s,return_index=True,return_inverse=True)
 n=np.bincount(j)
 block=g[first]
 count=np.bincount(block,minlength=K)
 multi=count[block]>=2
 def station(v):return np.bincount(j,weights=v)/n
 def center(v):return v-np.bincount(block,weights=v,minlength=K)[block]/count[block]
 obs=station(f)
 def avg(values,idx):
    return W@np.bincount(idx,weights=values,minlength=K)/(W@np.bincount(idx,minlength=K)).clip(1)
 def ap_boot(p):
    th=-np.unique(p[f==1])[::-1]
    k=np.searchsorted(th,-p)
    D=np.zeros((len(th)+1,K));H=D.copy()
    np.add.at(D,(k,g),1);np.add.at(H,(k,g),f)
    h=W@H[:-1].T;d=W@D[:-1].T
    return (h*h.cumsum(1)/d.cumsum(1).clip(1)).sum(1)/h.sum(1).clip(1)
 counts.append([task,win,len(f),int(f.sum()),len(site),K,multi.sum(),(count>=2).sum(),(obs>0).sum(),f.mean()*100])
 stats={}
 for name,p in preds.items():
    est=station(p)
    loss=(f-p)**2
    error=abs(est-obs)*100
    local=center(est-obs)[multi]**2*10000
    m=[AP(f,p),loss.mean(),error.mean(),local.mean()**.5]
    stats[name]=(np.array(m),np.stack([ap_boot(p),avg(loss,g),avg(error,block),avg(local,block[multi])**.5]))
    rho=lambda a,b: spearmanr(a,b).statistic if np.ptp(a)>1e-12 else np.nan
    rows.append([task,win,name,*m,roc_auc_score(f,p),rho(est,obs),rho(center(est)[multi],center(obs)[multi]),p.mean()*100])
 for new,old in [('both','terrain_weather'),('cloud','terrain_weather'),('lcl','terrain_weather'),('both','cloud'),('both','lcl'),('contact','both')]:
    for ix,metric in enumerate(['AP','Brier','site_MAE_pp','within_RMSE_pp']):
        delta=stats[new][0][ix]-stats[old][0][ix]
        ci=np.percentile(stats[new][1][ix]-stats[old][1][ix],[2.5,97.5])
        diffs.append([task,win,new,old,metric,delta,*ci])
for task in ['presence','onset']:
 files=[np.load(f'hours_{task}{i}.npz') for i in range(5)]
 idx=np.concatenate([v['idx'] for v in files])
 X=A[idx]
 assert len(np.unique(idx))==len(idx)
 y=X[:,1]
 for window,mask in [('primary',y>=2023),('previous',(y>=2020)&(y<=2022)),('earlier',y<2015),('2023',y==2023),('2024',y==2024)]:
    score(task,window,X[mask],{k:np.concatenate([v[k] for v in files])[mask] for k in files[0].files if k!='idx'})
for name,head,values in [('scores','task period model AP Brier site_MAE_pp within_RMSE_pp AUC site_rho within_rho predicted_pct',rows),('changes','task period model ref metric delta lo hi',diffs),('counts','task period hours positive sites blocks sites_multi blocks_multi positive_sites observed_pct',counts)]:
 with open('hours_'+name+'.csv','w') as file:
    w=csv.writer(file,lineterminator='\n');w.writerow(head.split())
    for row in values:w.writerow([round(v,10) if isinstance(v,float) else v for v in row])
