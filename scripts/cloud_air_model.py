"""Continuous weather-conditioned terrain responses for cell-centered low liquid detections."""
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

from kiri.profile_features import relative_humidity_water
air=[]
for dt in dates:
    with np.load("air/"+dt.strftime("%Y%m%d")+".npz") as file:
        assert np.array_equal(cells,file["cell"])
        air.append(file["x"])
        levels=file["levels"]*100.
        keys=file["keys"].tolist()
a=np.stack(air,axis=1)
assert a[:,:,-1].min()>50000 and a[:,:,-1].max()<110000
valid=levels<a[:,:,-1:]
rh=relative_humidity_water(levels,a[:,:,3:6],a[:,:,:3])
print('RAW_RH',np.nanmin(rh),np.nanmax(rh),np.sum(~np.isfinite(rh[valid])),flush=True)
assert np.isfinite(rh[valid]).all()
cloud=a[:,:,6:-1]
assert cloud.min()>-.01 and cloud.max()<1.01
if cloud.shape[2]==3:cloud=np.where(valid,cloud,0.)
# Linear interpolation between moist and dry terrain responses.
wet=np.exp(-np.maximum(temp-td,0)/4.)
direction=np.eye(5)[sector]
def surface(h):
    return np.concatenate([direction*(1-h[:,:,None]),direction*h[:,:,None]],axis=2)
cont=surface(wet)
profile=np.where(valid,rh-.65,0.)
features={"binary":surface(humid),"continuous":cont,
          "rh":np.dstack([cont,profile]),"cloud":np.dstack([cont,cloud]),
          "both":np.dstack([cont,profile,cloud])}
audit=dict(keys=keys,valid=valid.mean(axis=(0,1)).tolist(),dates=len(dates),cells=len(cells))
print("RESULT","audit",json.dumps(audit,separators=(",",":")),flush=True)
def target(year):
    ix=dates.year==year
    month=dates.month[ix]
    w=np.array([1/(12*np.sum(month==m)) for m in month])
    y=100*center(src["y"][:,ix].astype(float))
    np.testing.assert_allclose(y@w,d[str(year)].values,atol=.0001)
    return ix,w,y
# Sufficient statistics for exact month-balanced daily MSE + annual MSE.
# G and H omit the constant term independent of the parameters.
def stats(B,ix,w,y):
    f=B[:,ix,:]
    mean=w@f
    G=f.transpose(0,2,1)@(w[None,:,None]*f)+mean[:,:,None]*mean[:,None,:]
    H=np.empty((len(d),f.shape[2]))
    for ci in range(len(cells)):
        j=np.flatnonzero(inv==ci)
        H[j]=(y[j]*w)@f[ci]+(y[j]@w)[:,None]*mean[ci]
    # Check quadratic representation against direct squared error.
    trial=np.arange(f.shape[2])/10.
    for j in [0,len(d)//2,-1]:
        fit=f[inv[j]]@trial
        direct=((fit-y[j])**2-y[j]**2)@w+((fit-y[j])@w)**2-(y[j]@w)**2
        np.testing.assert_allclose(direct,trial@G[inv[j]]@trial-2*H[j]@trial,atol=1e-7)
    return G,H
def learn(A,B,G,H,groups,seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(A.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,H.shape[1]))
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    A,B,G,H=[torch.tensor(x,dtype=torch.float32) for x in (A,B,G,H)]
    groups=torch.LongTensor(groups)
    for epoch in range(24):
        for j in torch.randperm(len(A)).split(512):
            p=net(A[j])
            loss=(p*(torch.bmm(G[groups[j]],p.unsqueeze(-1)).squeeze(-1)-2*H[j])).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():return net(B).numpy()
def ridge(A,B,G,H,groups):
    A=np.column_stack([A,np.ones(len(A))])
    B=np.column_stack([B,np.ones(len(B))])
    dim=A.shape[1]*H.shape[1]
    M=100*np.eye(dim)
    for ci in np.unique(groups):
        x=A[groups==ci]
        M+=np.kron(x.T@x,G[ci])
    return B@np.linalg.solve(M,(A.T@H).ravel()).reshape(A.shape[1],-1)
def evaluate(t,coef,f,y,w,ids):
    s=pd.DataFrame(coef.astype(float))
    c=(s-s.groupby(t.cell).transform("mean")).values
    pred=np.empty_like(y)
    for ci in np.unique(ids):
        j=np.flatnonzero(ids==ci)
        pred[j]=c[j]@f[ci].T
    t["prediction"]=pred@w
    return metrics(t,"prediction")+[float(np.sqrt(((pred-y)**2@w).mean())),float(np.mean((2*pred*y-pred**2)@w))]
results={"audit":audit}
for yr in [2024,2023]:
    train_targets=target(4047-yr)
    ix,w,y=target(yr)
    st={k:stats(b,*train_targets) for k,b in features.items()}
    for box in range(4):
        te=d.box.values==box
        tr=~te
        sc=StandardScaler().fit(X[tr])
        A,B=sc.transform(X[tr]),sc.transform(X[te])
        t=d.loc[te,["cell","elev","pid"]].reset_index(drop=True)
        t["obs"]=d.loc[te,str(yr)].values
        key=f"{yr}_{box}"
        r={}
        for mode,f in features.items():
            G,H=st[mode]
            args=(A,B,G,H[tr],inv[tr])
            for method in ["ridge","mlp"]:
                coef=ridge(*args) if method=="ridge" else np.mean([learn(*args,seed) for seed in (1,2,3)],axis=0)
                name=method+"_"+mode
                r[name]=evaluate(t,coef,f[:,ix],y[te],w,inv[te])
                t[name]=t.prediction
                if mode=="both":
                    # Permute atmospheric profiles together within each month, leaving surface weather fixed.
                    shuffled=f[:,ix].copy()
                    months=dates.month[ix]
                    for month in range(1,13):
                        j=np.where(months==month)[0]
                        shuffled[:,j,10:]=shuffled[:,np.roll(j,len(j)//2),10:]
                    r[method+"_shift"]=evaluate(t,coef,shuffled,y[te],w,inv[te])
                    np.savez_compressed(out/(key+method+".npz"),coef=coef,pid=t.pid.values)
        results[key]=r
        print("RESULT",key,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
        for method in ["ridge","mlp"]:
            np.testing.assert_allclose(r[method+"_both"][:2],r[method+"_shift"][:2],atol=1e-6)
        t.drop(columns="prediction").to_csv(out/(key+".csv.gz"),index=False)
(out/"results.json").write_text(json.dumps(results,indent=2))
