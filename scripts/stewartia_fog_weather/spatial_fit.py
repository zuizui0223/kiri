import numpy as np,torch,sys
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
A=np.load('hours.npy',mmap_mode='r')
wind=np.load('spatial_wind.npy',mmap_mode='r')
s,y,b,t,f=A[:,:5].T
trainyear=np.isin(y,[2012,2015,2016,2017,2018,2019])
def make(ix):
 return torch.tensor(np.column_stack([A[ix,7:],wind[ix]]),dtype=torch.float32)
def fit(fold):
 part=np.searchsorted(np.unique(b),b)%5
 tr=np.flatnonzero(trainyear&(part!=fold))
 te=np.flatnonzero(~trainyear&(part==fold))
 assert not set(b[tr])&set(b[te])
 ref=np.load(f'hours_presence{fold}.npz')
 assert np.array_equal(te,ref['idx'])
 res={'idx':te,'trees':ref['contact']}
 sites,first,j=np.unique(s[tr],return_index=True,return_inverse=True)
 block=b[tr[first]];z=A[tr[first],10]
 freq=torch.tensor(np.bincount(j,weights=f[tr])/np.bincount(j),dtype=torch.float32)
 group=(block[:,None]==block)
 multi=torch.tensor(group.sum(1)>1)
 G=torch.tensor(group/group.sum(1,keepdims=True),dtype=torch.float32)
 left,right=np.where(np.triu(group&(abs(z[:,None]-z)<=100),1))
 sign=torch.sign(freq[left]-freq[right])
 eligible=sign!=0
 assert eligible.any()
 x=make(tr);mu=x.mean(0);sd=x.std(0).clamp_min(.00001)
 x=((x-mu)/sd).clamp(-5,5)
 v=((make(te)-mu)/sd).clamp(-5,5)
 target=torch.tensor(f[tr],dtype=torch.float32)
 jj=torch.tensor(j)
 pos=np.flatnonzero(f[tr]>0)
 neg=[np.where((j==k)&(f[tr]==0))[0] for k in range(len(sites))]
 weight=torch.tensor(np.r_[np.ones(len(pos)),np.repeat([len(a)/384 for a in neg],384)],dtype=torch.float32)
 denom=torch.tensor(np.bincount(j),dtype=torch.float32)
 for seed in (31,71,103):
    for name in ['hour','wind','residual','rank','joint','joint_no_wind']:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
        nn.init.constant_(model[-1].bias,-5.5)
        opt=torch.optim.AdamW(model.parameters(),lr=.012)
        mask=torch.ones(14)
        if name in ['hour','joint_no_wind']:mask[11:]=0
        for epoch in range(85):
            idx=torch.tensor(np.concatenate([pos]+[rng.choice(a,384,replace=False) for a in neg]))
            logit=model(x[idx]*mask).flatten()
            loss=F.binary_cross_entropy_with_logits(logit,target[idx],weight=weight,reduction='sum')/len(tr)
            pred=torch.zeros_like(freq).scatter_add(0,jj[idx],weight*logit.sigmoid())/denom
            if name in ['residual','joint','joint_no_wind']:
                err=pred-freq
                loss=loss+.15*(err-G@err)[multi].abs().mean()
            if name in ['rank','joint','joint_no_wind']:
                d=torch.log(pred+.0001)
                loss=loss+.0006*F.softplus(-sign*(d[left]-d[right]))[eligible].mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            pred=model(v*mask).flatten().sigmoid().numpy()
            res[name]=res.get(name,0)+pred/3
    print(fold,seed,len(pos),eligible.sum().item(),flush=True)
 np.savez(f'spatial_pred{fold}',**res)
if __name__=='__main__':fit(int(sys.argv[1]))
