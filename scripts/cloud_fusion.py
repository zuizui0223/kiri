"""Out-of-box fusion CNN with held-out target year."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1)
box=int(sys.argv[1])
out=Path("out")
out.mkdir(exist_ok=True)
d=pd.read_csv("data/sites.csv.gz")
v=np.load("data/inputs.npz")
X,img,inv=v["X"],v["img"],v["inv"]
assert np.array_equal(v["pid"],d.pid.values)
def metrics(t,m):
    a=t[m].values
    b=t.obs.values
    ranks=[]
    for _,g in t.groupby("cell"):
        h=g.elev.values
        i,j=np.where(np.triu(abs(h[:,None]-h)<=50,1))
        x=g[m].values
        y=g.obs.values
        diff=np.round(y[i]-y[j],8)
        valid=diff!=0
        if valid.any():ranks.append(.5+.5*np.mean(np.sign((x[i]-x[j])[valid])*np.sign(diff[valid])))
    return [float(np.mean(abs(a-b))),float(np.sqrt(np.mean((a-b)**2))),float(spearmanr(a,b).statistic) if a.std()>0 else 0.,float(np.mean(ranks))]

def evaluate(t,coef,f,y,w,ids):
    s=pd.DataFrame(coef.astype(float))
    c=(s-s.groupby(t.cell).transform("mean")).values
    pred=np.empty_like(y)
    for ci in np.unique(ids):
        j=np.flatnonzero(ids==ci)
        pred[j]=c[j]@f[ci].T
    t["prediction"]=pred@w
    return metrics(t,"prediction")+[float(np.sqrt(((pred-y)**2@w).mean())),float(np.mean((2*pred*y-pred**2)@w))]

te=d.box.values==box
tr=~te
assert set(inv[te]).isdisjoint(inv[tr])
def tensor(x):return torch.tensor(x,dtype=torch.float32)
ax=(0,2,3)
image=tensor((img-img[tr].mean(axis=ax,keepdims=True))/img[tr].std(axis=ax,keepdims=True).clip(min=1e-6))
tab=tensor(StandardScaler().fit(X[tr]).transform(X))
assert torch.isfinite(image).all()
ids=torch.LongTensor(inv[tr])
class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        # Shared 3x3 kernels on all nine positions, implemented on pre-unfolded patches.
        self.conv=nn.Linear(8*9,8)
        self.top=nn.Sequential(nn.Linear(72+X.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,16))
    def forward(self,x,t):
        return self.top(torch.cat((torch.relu(self.conv(x)).flatten(1),t),dim=1))
def fit(x,t,G,H,mask,seed):
    torch.manual_seed(seed)
    model=Fusion()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    xx,tt=x[tr],t[tr]
    for epoch in range(20):
        for j in torch.randperm(len(xx)).split(768):
            p=model(xx[j],tt[j])*mask
            loss=(p*(torch.bmm(G[ids[j]],p.unsqueeze(-1)).squeeze(-1)-2*H[j])).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return (model(x[te],t[te])*mask).numpy()
res={}
for yr in [2024,2023]:
    a=np.load(f"data/{4047-yr}.npz")
    b=np.load(f"data/{yr}.npz")
    G,H=tensor(a["G"]),tensor(a["H"][tr])
    t=d.loc[te,["cell","elev","pid"]].reset_index(drop=True)
    t["obs"]=d.loc[te,str(yr)].values
    f,y,w=b["f"],b["y"][te],b["w"]
    key=f"{yr}_{box}"
    r={}
    for mode in ("full","no_sat","no_cloud","no_vertical","local","no_dem","simple"):
        q=image.clone()
        tt=tab
        mask=torch.ones(16)
        if mode in ("no_sat","simple"):q[:,4:]=0
        if mode in ("local","simple"):q[:,1:4]=0
        if mode=="no_dem":
            q[:,:4]=0
            tt=torch.zeros_like(tab)
        if mode=="no_cloud":mask[13:]=0
        if mode in ("no_vertical","simple"):mask[10:]=0
        xx=nn.functional.unfold(q,kernel_size=3).transpose(1,2).contiguous()
        co=np.stack([fit(xx,tt,G,H,mask,seed) for seed in (1,2,3)])
        r[mode]=evaluate(t,co.mean(axis=0),f,y,w,inv[te])
        t[mode]=t.prediction
        if mode=="full":
            np.savez_compressed(out/(key+"_coef.npz"),coef=co,pid=t.pid.values)
        print("FINISHED",key,mode,flush=True)
    t.drop(columns="prediction").to_csv(out/(key+".csv.gz"),index=False)
    res[key]=r
    print("RESULT",key,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
(out/f"metrics{box}.json").write_text(json.dumps(res,indent=2))
