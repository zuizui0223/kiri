import numpy as np,torch,sys
from torch import nn
from torch.nn.functional import binary_cross_entropy as bce
torch.set_num_threads(1)
class Model(nn.Module):
 def __init__(self,mode):
    super().__init__()
    self.mode=mode
    self.conv=nn.Sequential(nn.Conv1d(35,12,3),nn.SiLU(),nn.Conv1d(12,8,3,dilation=2),nn.SiLU(),nn.Flatten())
    self.head=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Unflatten(1,(3,16)))
    self.w=nn.Parameter(torch.randn(3,16,6)*.12)
    self.bias=nn.Parameter(torch.zeros(3,6))
    self.router=nn.Linear(48,3)
 def forward(self,x,prior):
    h=self.conv(x.transpose(1,2))
    logits=torch.einsum('bki,kio->bko',self.head(h),self.w)+self.bias
    if self.mode in ('moe','no_sat'):
        weights=(prior+.75*self.router(h).tanh()).softmax(1)
    elif self.mode=='free':weights=self.router(h).softmax(1)
    elif self.mode=='fixed':weights=prior.softmax(1)
    else:weights=torch.ones_like(prior)/3
    if self.mode in ('single','surface','profile'):
        # Averaging logits is a single dense prediction layer on the 48 hidden units.
        return logits.mean(1).sigmoid(),weights
    probs=logits.sigmoid()
    onset=weights*probs[:,:,0]
    p=onset.sum(1,keepdim=True).clamp_min(1e-8)
    return torch.cat([p,(onset[:,:,None]*probs[:,:,1:]).sum(1)/p],1),weights
def run(fold):
 X=np.load('moe_x.npy',mmap_mode='r').reshape(-1,35)
 a=np.load('seq_land/seq_y.npy')
 s,y,b,t,f,d,prior,vis,vpd=a.T
 reg=np.searchsorted(np.unique(b),b)%5
 train=(y<2020)&(reg!=fold)
 hold=np.flatnonzero((y>=2020)&((reg==fold)|(fold<0)))
 if fold>=0:assert not set(b[train])&set(b[hold])
 pos=np.flatnonzero(train&(f>0));neg=np.flatnonzero(train&(f==0))
 def make(idx):return torch.from_numpy(X[t[idx,None].astype(int)+np.arange(-12,0)])
 tx=make(hold)
 old=np.load(f'seq_land/pred{fold}.npz')
 assert np.array_equal(hold,old['idx'])
 out={'idx':hold,'previous':old['full'],'null':old['null']}
 for seed in [31,71,103]:
    rng=np.random.default_rng(seed)
    idx=np.r_[pos,rng.choice(neg,15*len(pos),replace=False)]
    ratio=15*len(pos)/len(neg)
    x=make(idx);mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(1e-5)
    u=((x-mu)/sd).clamp(-5,5)
    target=torch.tensor(np.c_[f[idx],d[idx,None]>=np.arange(2,7)],dtype=torch.float)
    valid=torch.tensor(d[idx]>0)
    for mode in ['surface','profile','single','fixed','uniform','free','no_sat','moe']:
        torch.manual_seed(seed)
        mask=torch.ones(35)
        if mode=='surface':mask[20:]=0
        if mode in ('profile','no_sat'):mask[30:]=0
        net=Model(mode)
        opt=torch.optim.AdamW(net.parameters(),lr=.004)
        for epoch in range(12):
            for j in torch.randperm(len(idx)).split(512):
                pred,_=net(u[j]*mask,x[j,-1,27:30])
                loss=bce(pred[:,0],target[j,0])
                m=valid[j]
                if m.any():loss=loss+.18*bce(pred[m,1:],target[j[m],1:])
                opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            probs=[];gates=[]
            for xx in tx.split(4096):
                p,g=net(((xx-mu)/sd).clamp(-5,5)*mask,xx[:,-1,27:30])
                pred=p.numpy()
                r=pred[:,0].copy()
                pred[:,0]=r*ratio/(1-r+r*ratio)
                pred[:,1:]=np.sort(pred[:,1:],axis=1)[:,::-1]
                probs.append(pred);gates.append(g.numpy())
            out[mode]=out.get(mode,0)+np.vstack(probs)/3
            if mode=='moe':out['gate']=out.get('gate',0)+np.vstack(gates)/3
    print(fold,seed,len(hold),len(pos),flush=True)
 np.savez(f'moe{fold}',**out)
if __name__=='__main__':run(int(sys.argv[1]))
