from prepare import *
from sklearn.neural_network import MLPClassifier
from scipy.special import expit
assert len(d)==8166 and d.y.sum()==440 and d.STATION.nunique()==46
h=base+['rh','lcl','speed','nd2']
f=h+up[:-1]
allf=f+local+context
d['cloud']=d.mask3.ge(.5).astype(int)
for (year,box),test in d.groupby(['year','box']):
 train=d[(d.year!=year)&(d.box!=box)]
 assert not set(train.STATION)&set(test.STATION)
 y=train.y.to_numpy()
 for name,cols in [('base_p',base),('flow',f),('joint_p',allf)]:
    sc=StandardScaler().fit(train[cols])
    X,T=sc.transform(train[cols]),sc.transform(test[cols])
    d.loc[test.index,name]=LogisticRegression(C=.05,max_iter=2000).fit(X,y).predict_proba(T)[:,1]
 def neural(idx):
     pred=[]
     for seed in range(4):
         net=MLPClassifier(hidden_layer_sizes=(12,6),activation='tanh',solver='lbfgs',alpha=10,max_iter=2000,random_state=seed)
         pred.append(net.fit(X[idx],y[idx]).predict_proba(T)[:,1])
     return np.mean(pred,axis=0)
 d.loc[test.index,'single']=neural(np.ones(len(y),bool))
 p0,p1=[neural(train.cloud.values==k) for k in [0,1]]
 for name,w in [('hard',test.cloud.values),('soft',test.mask3.values),('equal',.5)]:
     d.loc[test.index,name]=(1-w)*p0+w*p1
models=['mci','base_p','flow','joint_p','single','equal','hard','soft']
assert np.isfinite(d[models]).all().all()
rows=[]
for name in models:
 p=d[name]
 rows.append([name,roc_auc_score(d.y,p),average_precision_score(d.y,p),np.mean((p-d.y)**2) if name!='mci' else np.nan,np.mean([roc_auc_score(g.y,g[name]) for _,g in d.groupby(['year','box'])])])
pd.DataFrame(rows,columns=['model','auc','ap','brier','mean_fold_auc']).to_csv('events.csv',index=False)
d.groupby(['STATION','year','box'])[['y']+models].mean().join(d.groupby(['STATION','year','box']).size().rename('n')).to_csv('sites.csv')
d.groupby('cloud').y.agg(['size','sum','mean']).to_csv('cloud.csv')
