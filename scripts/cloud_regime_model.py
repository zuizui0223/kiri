"""Weather-conditioned terrain responses for cell-centered low liquid detections."""
from pathlib import Path
import numpy as np,pandas as pd,json
from rasterio.io import MemoryFile
from scripts.global_visibility import session,get

s=session()

def terrain(d):
    axis=np.arange(-8,9)*120
    x,y=np.meshgrid(axis,-axis)
    lat=d.lat.to_numpy()[:,None]+y.ravel()/111200
    lon=d.lon.to_numpy()[:,None]+x.ravel()/(111200*np.cos(np.radians(d.lat.to_numpy()[:,None])))
    return sample(lat,lon).reshape(-1,17,17)

cache={}
def sample(lat,lon):
    z=np.full(lat.shape,np.nan,np.float32)
    tiles=np.floor(lat).astype(int)*1000+np.floor(lon).astype(int)
    for code in np.unique(tiles):
        south=int(np.ceil(code/1000))
        west=int(code-1000*south)
        name=f"Copernicus_DSM_COG_30_N{south:02d}_00_W{-west:03d}_00_DEM"
        sel=tiles==code
        if sel.sum()<1:continue
        if code not in cache:
            raw=get(s,f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif").content
            with MemoryFile(raw) as f,f.open() as src:
                cache[code]=(src.read(1,masked=True).filled(np.nan),~src.transform)
        a,inv=cache[code]
        col,row=inv*(lon[sel],lat[sel])
        z[sel]=a[row.astype(int).clip(0,a.shape[0]-1),col.astype(int).clip(0,a.shape[1]-1)]
    assert np.isfinite(z).all() and z.min()>-100 and z.max()<4000
    return z



from scipy.stats import rankdata
from scipy.spatial import cKDTree
shift=[]
from scipy.sparse import csr_matrix

from sklearn.linear_model import Ridge
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
out=Path("out")
out.mkdir(exist_ok=True)
d=pd.read_csv("data/sites.csv.gz")
z=terrain(d)
assert np.allclose(z.mean(axis=(1,2)),d.elev,atol=.02)
X=np.column_stack([d.elev,z.std(axis=(1,2)),np.percentile(z,90,axis=(1,2))-np.percentile(z,10,axis=(1,2)),
    z[:,::4,::4].reshape(len(d),-1)-d.elev.values[:,None]])
def center(a):
    f=pd.DataFrame(a)
    return (f-f.groupby(d.cell).transform("mean")).values
X=np.column_stack([X[:,:1],center(X)])
for yr in [2023,2024]:
    d[str(yr)]=center(d["year"+str(yr)].values).ravel()*100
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

torch.set_num_threads(1)
src=np.load("data/detections.npz")
assert np.array_equal(d.pid.values,src["pid"])
dates=pd.to_datetime(src["dates"].astype(str),format="%Y%m%d")
assert len(dates)==356 and dates.is_unique
cells,inv=np.unique(d.cell.values,return_inverse=True)
weather=[]
for dt in dates:
    with np.load("weather/"+dt.strftime("%Y%m%d")+".npz") as w:
        assert np.array_equal(cells,w["cell"])
        weather.append(w["x"])
u,v,temp,td=np.stack(weather,axis=1).transpose(2,0,1)
speed=np.hypot(u,v)
# Direction of motion: E, N, W, S, calm.
sector=np.where(speed<2,4,np.floor((np.degrees(np.arctan2(v,u))+45)/90).astype(int)%4)
humid=(temp-td<=3).astype(int)
regime=sector*2+humid
mapping={"static":np.zeros(10,int),"wind":np.arange(10)//2,"moisture":np.arange(10)%2,"joint":np.arange(10)}
def targets(yr):
    ix=dates.year==yr
    months=dates.month[ix]
    dtw=np.array([1/(12*np.sum(months==m)) for m in months])
    obs=100*center(src["y"][:,ix].astype(float))
    num=[]
    mass=[]
    for k in range(10):
        weight=(regime[:,ix]==k)*dtw
        mass.append(weight.sum(axis=1)[inv])
        num.append((weight[inv]*obs).sum(axis=1))
    W=np.stack(mass,axis=1)
    N=np.stack(num,axis=1)
    np.testing.assert_allclose(W.sum(1),1)
    np.testing.assert_allclose(N.sum(1),d[str(yr)].values,atol=.0001)
    print("MASS",yr,W.mean(0),flush=True)
    return np.divide(N,W,out=np.zeros_like(N),where=W>0),W
labels={yr:targets(yr) for yr in (2023,2024)}
def fit(a,b,y,w,mode,seed):
    torch.manual_seed(seed)
    ix=torch.tensor(mapping[mode],dtype=torch.long)
    net=nn.Sequential(nn.Linear(a.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,int(ix.max())+1))
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    A,B,Y,W=[torch.tensor(x,dtype=torch.float32) for x in (a,b,y,w)]
    for ep in range(24):
        for j in torch.randperm(len(A)).split(512):
            err=net(A[j])[:,ix]-Y[j]
            loss=((err.square()*W[j]).sum(1)+(err*W[j]).sum(1).square()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():return net(B)[:,ix].numpy()
def linear(a,b,y,w):
    # Ten independent slopes with ridge penalty and weighted seasonal occurrence.
    return np.column_stack([Ridge(alpha=100).fit(a,y[:,j],sample_weight=w[:,j]).predict(b) for j in range(10)])
results={}
for yr in [2024,2023]:
    for box in range(4):
        test=d.box.values==box
        train=~test
        scaler=StandardScaler().fit(X[train])
        a,b=scaler.transform(X[train]),scaler.transform(X[test])
        y,w=(x[train] for x in labels[4047-yr])
        truth,mass=(x[test] for x in labels[yr])
        t=d.loc[test,["cell","elev","pid"]].reset_index(drop=True)
        t["obs"]=d.loc[test,str(yr)].values
        preds={}
        direct=Ridge(alpha=100).fit(a,(y*w).sum(1)).predict(b)
        preds["ridge"]=np.repeat(direct[:,None],10,axis=1)
        preds["regime_ridge"]=linear(a,b,y,w)
        for mode in mapping:
            preds[mode]=np.mean([fit(a,b,y,w,mode,seed) for seed in [1,2,3]],axis=0)
        preds["reverse"]=preds["joint"][:,[4,5,6,7,0,1,2,3,8,9]]
        preds["swap"]=preds["joint"][:,np.arange(10)^1]
        key=f"{yr}_{box}"
        r={}
        for name,q in preds.items():
            f=pd.DataFrame(q.astype(float))
            p=(f-f.groupby(t.cell).transform("mean")).values
            t[name]=(p*mass).sum(axis=1)
            err=(p-truth)**2
            def rm(j):return np.sqrt((err[:,j]*mass[:,j]).sum()/mass[:,j].sum())
            r[name]=metrics(t,name)+[rm(slice(None)),rm(slice(1,None,2)),rm(slice(0,None,2))]
        results[key]=r
        print("RESULT",key,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
        t.to_csv(out/(key+".csv.gz"),index=False)
        np.savez_compressed(out/(key+".npz"),truth=truth,mass=mass,**preds)
(out/"results.json").write_text(json.dumps(results,indent=2))
