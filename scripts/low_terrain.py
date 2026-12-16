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


def evaluate(d,names):
    y=d.mask_value.to_numpy()
    a=d[names].to_numpy()
    out={"n":len(y),"cloud":float(y.mean()),"brier":np.mean((a-y[:,None])**2,axis=0).tolist()}
    groups=[]
    dates=[]
    errors=[]
    for key,ix in d.groupby(["slot","ilat","ilon"]).indices.items():
        t=y[ix].astype(bool)
        n=t.sum()
        if min(n,len(ix)-n)<2:continue
        ranks=rankdata(a[ix],axis=0)
        groups.append((ranks[t].sum(axis=0)-n*(n+1)/2)/(n*(len(ix)-n)))
        dates.append(key[0])
        errors.append(np.mean(((a[ix]-a[ix].mean(axis=0))-(t-t.mean())[:,None])**2,axis=0))
    auc=pd.DataFrame(groups,index=dates).groupby(level=0).mean()
    assert np.allclose(auc.iloc[:,0],.5)
    w=np.random.default_rng(992).multinomial(len(auc),np.ones(len(auc))/len(auc),size=3000)/len(auc)
    boots=w@auc.to_numpy()
    out.update(mixed=len(groups),dates=len(auc),auc=auc.mean().tolist(),centered=np.mean(errors,axis=0).tolist(),
               ci=np.quantile(boots,[.025,.975],axis=0).T.tolist(),
               cnn_minus_tree=np.quantile(boots[:,-1]-boots[:,-2],[.025,.975]).tolist(),
               cnn_minus_prior=np.quantile(boots[:,-1]-boots[:,1],[.025,.975]).tolist(),
               days=auc.index.tolist(),daily=auc.to_numpy().tolist())
    return out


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
out=[]
for seed in [17,39,71]:
    torch.manual_seed(seed)
    model=CNN()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(6):
        for i in train[torch.randperm(len(train))].split(1024):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(model(i),target[i])
            loss.backward()
            opt.step()
    with torch.no_grad():
        out.append(torch.cat([model(i).sigmoid() for i in torch.arange(len(d)).split(2048)]).numpy())
    print("FIT",seed,flush=True)
d["cnn"]=np.mean(out,axis=0)
names=["era","prior","linear","tree","cnn"]
test=d[~tr].copy()
keys=["slot","row","col"]
old=pd.read_csv("prior/pixels.csv.gz",usecols=keys+["cnn","mask_value"]).set_index(keys,verify_integrity=True)
q=old.loc[pd.MultiIndex.from_frame(test[keys])]
np.testing.assert_array_equal(q.mask_value,test.mask_value)
test["prior"]=q.cnn.to_numpy()
Path("out").mkdir(exist_ok=True)
test.to_csv("out/pixels.csv.gz",index=False)
r=dict(train=int(tr.sum()),models=names)
for box,g in test.groupby("box"):
    r[str(box)]=evaluate(g,names)
    r[str(box)]["all"]=int(counts[box])
    for label,keep in [("strict",g.HT.le(2000)),("shared",g.HTq.eq(0)&g.HT.between(0,3000))]:
        if label=="strict":keep=keep|g.mask_value.eq(0)
        a=g[keep]
        groups=a.groupby(["slot","ilat","ilon"]).mask_value.agg(["sum","size"])
        if ((groups["sum"]>=2)&((groups["size"]-groups["sum"])>=2)).sum()>=3:
            sub=evaluate(a,names)
            r[str(box)][label]={k:sub[k] for k in ["auc","ci","mixed","dates","n","cnn_minus_prior"]}
    print("SUMMARY",box,json.dumps(r[str(box)],separators=(",",":"),allow_nan=False))
Path("out/report.json").write_text(json.dumps(r,indent=2))
print("TRAIN",r["train"])
