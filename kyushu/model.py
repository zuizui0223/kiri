import pandas as pd,numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
def predict(X,Y,train,test):
    # Fit separate training-only standardizations and L2 logistic regressions, C=1.
    denom=train.sum(1,keepdims=True)
    mean=train@X/denom
    z=X[None,:,:]-mean[:,None,:]
    sd=np.sqrt((train[:,:,None]*z**2).sum(1)/denom)
    z/=np.where(sd<1e-10,1,sd)[:,None,:]
    x=np.concatenate([np.ones((*z.shape[:2],1)),z],axis=2)
    w=np.zeros((len(train),x.shape[2]))
    penalty=np.eye(x.shape[2]);penalty[0,0]=0
    assert ((train@Y)>0).all() and ((train@(1-Y))>0).all()
    for _ in range(80):
        p=expit((x@w[:,:,None])[:,:,0])
        grad=((train*(p-Y))[:,:,None]*x).sum(1)+w@penalty
        if np.abs(grad).max()<1e-7:break
        H=x.transpose(0,2,1)@(x*(train*p*(1-p))[:,:,None])+penalty
        w-=np.linalg.solve(H,grad[:,:,None])[:,:,0]
    else:raise RuntimeError('convergence')
    return (p*test).sum(0)[test.any(0)],np.median(w[:,-1])
def evaluate(a,period,scope,labels,scenarios,additional=()):
    cols=['z','z2','source','share','x','y']+[k+'_'+v for k in labels for v in ['g','h']]+list(additional)
    b=a.groupby(['cohort','unit']).agg(dict(target='max',block='first',key='size',**{v:'mean' for v in cols})).reset_index()
    old=b.cohort.eq('old').values
    new=(~old)&~b.unit.isin(b.loc[old,'unit']).values
    assert not b[cols].isna().any().any()
    result=[];detail=[]
    y=b.target.values
    for mode in scenarios:
     for size in ([0] if mode=='fixed' else [1,2]):
      group=b.block.map(lambda x:'_'.join(str(int(v)//max(1,size)) for v in x.split('_')[-2:])).values
      target={'old':old,'new':~old,'transfer':new,'fixed':new}[mode]
      if len(np.unique(y[target]))<2:continue
      same=np.unique(group[target])[:,None]==group[None,:]
      test=same&target
      train=~same&(old if mode!='new' else ~old)
      if mode=='fixed':test=new[None,:];train=old[None,:]
      assert not (test&train).any()
      for sp in [0,1]:
       for ef in [0,1]:
        q=cols[:4]+list(additional)+['x','y']*sp+['key']*ef
        for label in labels:
         ref=q+[label+'_h']
         p0,_=predict(b[ref].values.astype(float),y,train,test)
         p1,beta=predict(b[ref+[label+'_g']].values.astype(float),y,train,test)
         yt=y[target]
         def loss(p):return -np.log(np.clip(np.where(yt,p,1-p),1e-15,1))
         l0,l1=loss(p0),loss(p1)
         info=dict(period=period,scope=scope,mode=mode,index=label,size=size,spatial=sp,effort=ef)
         result.append(dict(**info,n=len(yt),cases=sum(yt),base=l0.mean(),plus=l1.mean(),gain=100*(1-l1.mean()/l0.mean()),beta=beta,auc0=roc_auc_score(yt,p0),auc1=roc_auc_score(yt,p1)))
         if mode=='transfer' and label in ['cf','lw','scale']:
          detail.append(pd.DataFrame(dict(**info,block=b.block.values[target],target=yt,base=l0,plus=l1)))
    return result,detail
