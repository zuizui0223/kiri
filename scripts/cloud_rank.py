"""Train a terrain CNN with satellite labels on strict out-of-year, out-of-region folds."""
from pathlib import Path
import numpy as np,pandas as pd,json
from rasterio.io import MemoryFile
from scripts.global_visibility import session,get
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
import torch
from torch import nn

def terrain(d):
    s=session()
    axis=np.arange(-8,9)*120
    x,y=np.meshgrid(axis,-axis)
    lat=d.lat.to_numpy()[:,None]+y.ravel()/111200
    lon=d.lon.to_numpy()[:,None]+x.ravel()/(111200*np.cos(np.radians(d.lat.to_numpy()[:,None])))
    z=np.full(lat.shape,np.nan,np.float32)
    tiles=np.floor(lat).astype(int)*1000+np.floor(lon).astype(int)
    for code in np.unique(tiles):
        south=int(np.ceil(code/1000))
        west=int(code-1000*south)
        name=f"Copernicus_DSM_COG_30_N{south:02d}_00_W{-west:03d}_00_DEM"
        sel=tiles==code
        if sel.sum()<1:continue
        raw=get(s,f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif").content
        with MemoryFile(raw) as f,f.open() as src:
            a=src.read(1,masked=True).filled(np.nan)
            col,row=(~src.transform)*(lon[sel],lat[sel])
            z[sel]=a[row.astype(int).clip(0,src.height-1),col.astype(int).clip(0,src.width-1)]
    assert np.isfinite(z).all() and z.min()>-100 and z.max()<4000
    return z.reshape(-1,17,17)


torch.set_num_threads(2)
torch.manual_seed(73)
files=sorted(Path("data").glob("*.csv.gz"))
assert len(files)==36
d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
d=d[(d.dq==0)&d.mask_value.isin([0,1])].copy()
d=d[((d.slot<20240000)&(d.box<2))|((d.slot>=20240000)&(d.box>=2))]
assert not d.duplicated(["slot","row","col"]).any()
print("AUDIT",d.HTscan.str.split("/").str[0].unique(),d.delta_s.abs().max(),d.HTdistance.max(),flush=True)
planned=[set(d[d.box.lt(2)].slot),set(d[d.box.ge(2)].slot)]
assert list(map(len,planned))==[24,12]
counts=d.groupby("box").size().to_dict()
low=(d.mask_value==1)&(d.Phaseq==0)&d.Phase.isin([1,2])&(d.HTq==0)&d.HT.between(0,3000)
d=d[(d.mask_value==0)|low].reset_index(drop=True)
print("COUNTS",counts,d.groupby("box").mask_value.agg(["size","sum"]),flush=True)
loc=d.drop_duplicates(["row","col"]).reset_index(drop=True)
idx=pd.MultiIndex.from_frame(loc[["row","col"]]).get_indexer(pd.MultiIndex.from_frame(d[["row","col"]]))
assert (idx>=0).all()
np.testing.assert_allclose(loc.lat.to_numpy()[idx],d.lat,atol=1e-4)
z=terrain(loc)
print("DEM",z.shape,z.min(),z.max(),flush=True)
avg=z.mean(axis=(1,2))
geo=np.column_stack([avg,z.std(axis=(1,2)),z[:,8,8]-avg,z[:,8,-1]-z[:,8,0],z[:,0,8]-z[:,-1,8]])[idx]
met=d[["total_cloud_cover","low_cloud_cover","2m_temperature","2m_dewpoint_temperature","10m_u_component_of_wind","10m_v_component_of_wind"]].to_numpy(copy=True)
met[:,3]=met[:,2]-met[:,3]
tr=d.box.to_numpy()<2
y=d.mask_value.to_numpy()
print("EXCLUDED",sorted(planned[0]-set(d[tr].slot)),sorted(planned[1]-set(d[~tr].slot)),flush=True)
def scale(a):return StandardScaler().fit(a[tr]).transform(a).clip(-5,5)
X=scale(np.column_stack([met,geo]))
d["era"]=met[:,0]
d["linear"]=LogisticRegression(max_iter=500).fit(X[tr],y[tr]).predict_proba(X)[:,1]
d["tree"]=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=12,early_stopping=False,random_state=7).fit(X[tr],y[tr]).predict_proba(X)[:,1]
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.land=nn.Sequential(nn.Conv2d(1,6,3,stride=2),nn.ReLU(),nn.Conv2d(6,6,3,stride=2),nn.ReLU(),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(54+X.shape[1],32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,i):
        return self.head(torch.cat([self.land(patches[ids[i]]),tab[i]],1)).flatten()
patches=torch.tensor(np.arcsinh((z-avg[:,None,None])/100)[:,None],dtype=torch.float32)
ids=torch.tensor(idx)
tab=torch.tensor(X,dtype=torch.float32)
target=torch.tensor(y,dtype=torch.float32)
train=torch.tensor(np.where(tr)[0])

def pairs(g,limit):
    groups=[]
    for key,q in g.groupby(["slot","ilat","ilon"]):
        pos=q.index[q.mask_value.eq(1)].to_numpy()
        neg=q.index[q.mask_value.eq(0)].to_numpy()
        if min(len(pos),len(neg))<2:continue
        i,j=np.where(np.abs(geo[pos,None,0]-geo[neg,0])<=limit)
        if len(i):groups.append((key,pos[i],neg[j]))
    return groups

def linear(cols):
    h=X[:,cols]
    return h@LogisticRegression(max_iter=500).fit(h[tr],y[tr]).coef_[0]

d["height"]=linear(list(range(7)))
d["shape"]=linear([0,1,2,3,4,5,7,8,9,10])
d["linear"]=linear(list(range(11)))
keys=["slot","row","col"]
prior=pd.read_csv("prior/pixels.csv.gz",usecols=keys+["cnn","mask_value"]).set_index(keys,verify_integrity=True)
testkeys=pd.MultiIndex.from_frame(d.loc[~tr,keys])
np.testing.assert_array_equal(prior.loc[testkeys].mask_value,y[~tr])
d.loc[~tr,"ordinary"]=prior.loc[testkeys].cnn.to_numpy()
train_groups=pairs(d[tr],50)
pos=np.concatenate([i for k,i,j in train_groups])
neg=np.concatenate([j for k,i,j in train_groups])
assert tr[pos].all() and tr[neg].all()
weights=np.concatenate([np.full(len(i),1/len(i)) for k,i,j in train_groups])
weights/=weights.sum()
print("PAIRS",len(train_groups),len(pos),flush=True)
from scipy.optimize import minimize
def ranklinear(h):
    dif=h[pos]-h[neg]
    def f(b):
        sc=dif@b
        return weights@np.logaddexp(0,-sc)+.001*(b@b),-dif.T@(weights/(1+np.exp(sc)))+.002*b
    fit=minimize(f,np.zeros(h.shape[1]),jac=True)
    assert fit.success
    return h@fit.x
d["pairlinear"]=ranklinear(X[:,6:])
d["pairshape"]=ranklinear(X[:,7:])
out=[]
for seed in [17,39,71]:
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=CNN()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(6):
        draw=rng.choice(len(pos),len(train),p=weights)
        for j in range(0,len(draw),1024):
            ix=draw[j:j+1024]
            opt.zero_grad()
            loss=nn.functional.softplus(model(torch.tensor(neg[ix]))-model(torch.tensor(pos[ix]))).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        out.append(torch.cat([model(i) for i in torch.arange(len(d)).split(2048)]).numpy())
    print("FIT",seed,flush=True)
d["rank"]=np.mean(out,axis=0)
names=["height","linear","shape","tree","ordinary","pairlinear","pairshape","rank"]
scores=d[names].to_numpy()
Path("out").mkdir(exist_ok=True)
d["elev"]=geo[:,0]
d.loc[~tr,keys+["box","ilat","ilon","mask_value","elev"]+names].to_csv("out/test.csv.gz",index=False)
def evaluate(g,limit):
    groups=pairs(g,limit)
    dates=[]
    rows=[]
    npair=0
    for key,i,j in groups:
        delta=scores[i]-scores[j]
        assert np.isfinite(delta).all()
        npair+=len(i)
        rows.append(((delta>0)+.5*(delta==0)).mean(axis=0))
        dates.append(key[0])
    daily=pd.DataFrame(rows,index=dates).groupby(level=0).mean()
    n=len(daily)
    W=np.random.default_rng(992).multinomial(n,np.full(n,1/n),size=5000)/n
    boots=W@daily.to_numpy()
    contrasts={}
    for left,right in [("linear","height"),("rank","ordinary"),("rank","height"),("pairlinear","height"),("rank","pairlinear")]:
        delta=boots[:,names.index(left)]-boots[:,names.index(right)]
        contrasts[left+"-"+right]=np.quantile(delta,[.025,.975]).tolist()
    return dict(groups=len(groups),pairs=npair,dates=n,mean=daily.mean().tolist(),ci=np.quantile(boots,[.025,.975],axis=0).T.tolist(),contrast=contrasts,daily=daily.to_dict("index"))
r=dict(names=names,train=[len(train_groups),len(pos)])
for box,g in d[~tr].groupby("box"):
    for limit in [9999,100,50,25,10]:
        k=f"{box}_{limit}"
        v=evaluate(g,limit)
        r[k]=v
        print("RESULT",k,json.dumps({a:b for a,b in v.items() if a!="daily"},separators=(",",":"),allow_nan=False))
Path("out/metrics.json").write_text(json.dumps(r,indent=2))
