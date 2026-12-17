from multi_year import *
from era_inputs import sites,years
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from pathlib import Path
labels=['monthly_ET','height_calendar','cloud','temp_dew_wind','current','history','history_MLP']
def train_fold(g,S):
 tr=[s for s in S if fold(s)!=g];te=[s for s in S if fold(s)==g]
 if not te:return {}
 assert not set(map(region,tr))&set(map(region,te))
 data=[load(f'aligned_{s}_{y}') for s in tr for y in [2012,2016]]
 x=np.vstack([r[0] for r in data]);k=np.concatenate([r[2] for r in data])
 test=[load(f'aligned_{s}_2021') for s in te]
 a=np.vstack([r[0] for r in test])
 p=[np.concatenate([monthly[s][r[1],2] for s,r in zip(te,test)])]
 for j in [slice(4),[0,1,2,3,7],slice(7),slice(8),slice(16)]:
    model=HistGradientBoostingClassifier(max_iter=65,learning_rate=.07,max_leaf_nodes=9,min_samples_leaf=180,l2_regularization=5,early_stopping=False,random_state=16)
    model.fit(x[:,j],k)
    p.append(model.predict_proba(a[:,j])[:,1])
 # Inverse probability subsample of negatives only for the MLP.
 m=x.mean(0);sd=x.std(0).clip(.001)
 keep=(k==1)|(np.random.default_rng(371+g).random(len(k))<.04)
 w=np.where(k[keep],1,25)
 z=((x[keep]-m)/sd).clip(-5,5);u=((a-m)/sd).clip(-5,5)
 nets=[neural(z,w,k[keep],seed,[16,8,4]) for seed in [0,1]]
 p.append(np.mean([predict(net,u) for net in nets],axis=0))
 P=np.column_stack(p).clip(1e-5,1-1e-5)
 parts=np.split(P,np.cumsum([len(r[2]) for r in test])[:-1])
 print(g,len(tr),len(te),len(k),k.sum(),flush=True)
 return {s:(r[2],v) for s,r,v in zip(te,test,parts)}
def report(out):
 with open('hourly.csv','w') as f,open('annual.csv','w') as ff:
    w=csv.writer(f);q=csv.writer(ff)
    w.writerow('subset sites blocks reports fog model loss gain lo hi auc ap observed predicted rho annual_mae'.split())
    q.writerow(['name','altitude_m','n','fog','observed',*labels])
    for s,(k,p) in out.items():
        q.writerow([R[s][-1],R[s][2],len(k),k.sum(),*np.round([k.mean(),*p.mean(0)],8)])
    for label,S in [('all',list(out)),('high',[s for s in out if R[s][2]>=300]),('low',[s for s in out if R[s][2]<300])]:
        G=np.unique([region(s) for s in S],axis=0,return_inverse=True)[1].ravel()
        L=[];rates=[]
        for s in S:
            k,p=out[s]
            L.append(-np.where(k[:,None],np.log(p),np.log1p(-p)).sum(0))
            rates.append([k.mean(),*p.mean(0)])
        rates=np.array(rates);loss=np.array(L)
        gain,ci=score(loss,G)
        k=np.concatenate([out[s][0] for s in S]);p=np.vstack([out[s][1] for s in S])
        for j,name in enumerate(labels):
            r=rates[:,j+1];obs=rates[:,0]
            w.writerow([label,len(S),len(set(G)),len(k),k.sum(),name,*np.round([loss[:,j].sum()/len(k),gain[j],*ci[:,j],roc_auc_score(k,p[:,j]),average_precision_score(k,p[:,j]),k.mean(),p[:,j].mean(),spearmanr(obs,r).statistic,abs(obs-r).mean()],7)])
if __name__=='__main__':
 monthly=load('monthly')
 out={}
 for g in range(5):out.update(train_fold(g,sites))
 assert set(out)==set(sites)
 pickle.dump(out,open('hourly.pkl','wb'))
 report(out)
