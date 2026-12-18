import numpy as np,sys
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
models={'terrain_weather':list(range(8)),'cloud':list(range(9)),'lcl':list(range(8))+[9],'both':list(range(10)),'contact':list(range(11))}
if __name__=='__main__':
 fold=int(sys.argv[1])
 A=np.load('hours.npy',mmap_mode='r')
 s,y,b,t,f,r,prior=A[:,:7].T
 part=np.searchsorted(np.unique(b),b)%5
 for task,ok in [('presence',r>=0),('onset',r==1)]:
    train=np.flatnonzero(ok&(part!=fold)&np.isin(y,[2012,2015,2016,2017,2018,2019]))
    test=np.flatnonzero(ok&(part==fold)&~np.isin(y,[2012,2015,2016,2017,2018,2019]))
    assert not set(b[train])&set(b[test])
    res={'idx':test,'null':np.repeat(f[train].mean(),len(test))}
    X=A[train,7:];V=A[test,7:]
    for name,cols in models.items():
        m=HGB(max_iter=60,max_leaf_nodes=7,min_samples_leaf=500,l2_regularization=2,learning_rate=.08,max_bins=64,early_stopping=False,random_state=51)
        m.fit(X[:,cols],f[train])
        res[name]=m.predict_proba(V[:,cols])[:,1]
        print(fold,task,name,flush=True)
    np.savez(f'hours_{task}{fold}',**res)
