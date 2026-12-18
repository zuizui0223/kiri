import numpy as np,torch,sys
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
torch.set_num_threads(1)
variants={'base':(8,20),'full':(0,0),'no_cooling':(8,12),'no_pool':(12,15),'no_soil':(15,17),'no_rain':(17,20)}
class Net(nn.Module):
 def __init__(self):
    super().__init__()
    self.conv=nn.Sequential(nn.Conv1d(20,12,3),nn.SiLU(),nn.Conv1d(12,8,3,dilation=2),nn.SiLU(),nn.Flatten())
    self.head=nn.Sequential(nn.Linear(48+2,16),nn.SiLU(),nn.Linear(16,6))
 def forward(self,x,v):
    return self.head(torch.cat([self.conv(x.transpose(1,2)),v],1))
def run(fold):
 X=np.load('seq_x.npy');X[:,12:15]=np.load(mode+'.npy')
 a=np.load('seq_land/seq_y.npy')
 s,y,b,t,f,d,prior,vis,vpd=a.T
 groups=np.unique(b)
 region=np.searchsorted(groups,b)%5
 train=(y<2020)&(region!=fold)
 test=(y>=2020)&((fold<0)|(region==fold))
 assert not train[test].any()
 if fold>=0:assert not set(b[train])&set(b[test])
 pos=np.flatnonzero(train&(f==1));neg=np.flatnonzero(train&(f==0))
 hold=np.flatnonzero(test)
 def make(idx):
    x=X[t[idx,None].astype(int)+np.arange(-12,0)]
    v=np.column_stack([vis[idx],vpd[idx]]).astype('f')
    return torch.from_numpy(x),torch.from_numpy(v)
 tx,tv=make(hold)
 out={}
 for seed in [31,71,103]:
    rng=np.random.default_rng(seed)
    idx=np.r_[pos,rng.choice(neg,15*len(pos),replace=False)]
    correction=np.log(15*len(pos)/len(neg))
    x,v=make(idx)
    mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(1e-5)
    u=((x-mu)/sd).clamp(-5,5)
    z=((v-v.mean(0))/v.std(0)).clamp(-5,5)
    zz=((tv-v.mean(0))/v.std(0)).clamp(-5,5)
    target=torch.tensor(np.c_[f[idx],d[idx,None]>=np.arange(2,7)],dtype=torch.float)
    valid=torch.tensor(d[idx]>0)
    for name,(l,r) in {mode:(0,0)}.items():
        observed=float(name.startswith('obs_'))
        torch.manual_seed(seed)
        mask=torch.ones(20);mask[l:r]=0
        net=Net()
        opt=torch.optim.AdamW(net.parameters(),lr=.004)
        for epoch in range(12):
            for j in torch.randperm(len(idx)).split(512):
                h=net(u[j]*mask,z[j]*observed)
                loss=bce(h[:,0],target[j,0])
                m=valid[j]
                if m.any():loss=loss+.18*bce(h[m,1:],target[j[m],1:])
                opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            pred=[]
            for xx,vv in zip(tx.split(4096),zz.split(4096)):
                logits=net(((xx-mu)/sd).clamp(-5,5)*mask,vv*observed)
                logits[:,0]+=correction
                pr=logits.sigmoid().numpy()
                pr[:,1:]=np.sort(pr[:,1:],axis=1)[:,::-1]
                pred.append(pr)
            out[name]=out.get(name,0)+np.vstack(pred)/3
    print(fold,seed,len(hold),len(pos),flush=True)
 out['null']=np.broadcast_to(np.r_[f[train].mean(),(d[train&(d>0),None]>=np.arange(2,7)).mean(0)],(len(hold),6))
 return out,hold

fold=int(sys.argv[1])
old=np.load(f'seq_land/pred{fold}.npz')
data={k:old[k] for k in ['idx','full','no_pool','base']}
for mode in ['routed','local','still','replay']:
 if mode=='replay':
    if fold!=0:continue
    # Exact replay of the reference.
    np.save('replay',np.load('seq_x.npy',mmap_mode='r')[:,12:15])
 out,idx=run(fold)
 assert np.array_equal(idx,data['idx'])
 if mode=='replay':np.testing.assert_allclose(out[mode],data['full'],atol=1e-6)
 else:data[mode]=out[mode]
np.savez(f'cold{fold}',**data)
