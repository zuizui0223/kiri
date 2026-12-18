import pandas as pd,numpy as np,torch
from torch import nn
from scipy.optimize import minimize
from scipy.special import expit,logit
torch.set_num_threads(1)
df=pd.read_csv('external/contact/layers.csv.gz',dtype={'STATION':str})
assert len(df)==9537 and not df.duplicated(['STATION','slot']).any()
assert (df.rep-df.mci).abs().max()<1e-4
summit='72613014755'
def design(a,th):
 lo=a['base'+str(th)]-a.z;hi=a['top'+str(th)]-a.z
 present=lo.notna()
 near=(hi<0)&(hi>=-600)
 contact=(lo<=0)&(hi>=0)
 return np.c_[present,contact,near,lo.fillna(0).clip(-1500,1500),hi.fillna(0).clip(-1500,1500),
  (hi-lo).fillna(0).clip(0,4000),a.dz,a.extrap,a.rh,a.lcl.clip(0,3000),a.speed,a.slope,
  near*a.speed,contact*a.speed,a.speed*a.slope*a.rh,-a.v3*a.speed].astype('f')
def fit(train,test,th,variants):
 y=train.fog.to_numpy()
 def feature(a):return np.c_[np.ones(len(a)),logit(a.mci.clip(.001,.999))]
 X=feature(train)
 def fun(beta):
    h=X@beta
    return np.logaddexp(0,h).sum()-y@h+.5*beta[1]**2,X.T@(expit(h)-y)+np.r_[0.,beta[1]]
 coef=minimize(fun,[-2.,.5],jac=True,bounds=[(None,None),(.001,None)],method='L-BFGS-B').x
 pre=X@coef;new=feature(test)@coef
 tensor=lambda z:torch.tensor(z,dtype=torch.float32)
 out={'raw':test.mci.to_numpy(),'cal':expit(new)}
 Z=design(train,th);T=design(test,th)
 scale=lambda a:tensor(((a-Z.mean(0))/Z.std(0).clip(.00001)).clip(-4,4))
 U,V=scale(Z),scale(T)
 for name in variants:
    mask=torch.ones(U.shape[1])
    if name=='no_layer':mask[:8]=0;mask[12:14]=0
    if name=='no_flow':mask[10:]=0
    for seed in [31,71,103]:
        torch.manual_seed(seed)
        model=nn.Sequential(nn.Linear(16,12),nn.SiLU(),nn.Linear(12,6),nn.SiLU(),nn.Linear(6,1))
        nn.init.zeros_(model[-1].weight);nn.init.zeros_(model[-1].bias)
        opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.03)
        def correction(x):return np.log(2)*model(x*mask).flatten().tanh()
        for epoch in range(65):
            delta=correction(U)
            loss=nn.functional.binary_cross_entropy_with_logits(tensor(pre)+delta,tensor(y))+.003*delta.square().mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            out[name]=out.get(name,0)+expit(new+correction(V).numpy())/3
 return out
if __name__=='__main__':
 for flag,th in [('main',10),('all',10),('main',5),('main',20),('main',50)]:
    a=df[df.STATION!=summit] if flag=='main' else df
    res=[]
    for year in [2024,2023]:
        for region in sorted(a.region.unique()):
            tr=a[(a.region!=region)&(a.year!=year)]
            te=a[(a.region==region)&(a.year==year)]
            assert not set(tr.STATION)&set(te.STATION)
            pred=fit(tr,te,th,['net','no_layer','no_flow'] if th==10 else ['net'])
            res.append(te.assign(**pred))
    pd.concat(res).to_csv(f'offset_{flag}{th}.csv.gz',index=False)
    print(flag,th,flush=True)
