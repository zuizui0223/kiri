"""Temporal repeatability of satellite detection frequencies."""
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
from sklearn.neural_network import MLPRegressor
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
res={}
for yr in [2024,2023]:
    for box in range(4):
        test=d.box.values==box
        train=~test
        scaler=StandardScaler().fit(X[train])
        a,b=scaler.transform(X[train]),scaler.transform(X[test])
        y=d[str(4047-yr)].values[train]
        t=d.loc[test,["cell","elev","pid"]].copy()
        t["obs"]=d.loc[test,str(yr)]
        t["zero"]=0.
        for name,k in [("height",2),("terrain",a.shape[1])]:
            t[name]=Ridge(alpha=100).fit(a[:,:k],y).predict(b[:,:k])
            t[name+"_mlp"]=np.mean([MLPRegressor(hidden_layer_sizes=(32,16),random_state=seed,
                batch_size=256,max_iter=25,tol=0,n_iter_no_change=30,alpha=.1).fit(a[:,:k],y).predict(b[:,:k]) for seed in [1,2,3]],axis=0)
        models=["zero","height","height_mlp","terrain","terrain_mlp"]
        t[models]=t[models]-t.groupby("cell")[models].transform("mean")
        key=f"{yr}_{box}"
        r={m:metrics(t,m) for m in models}
        res[key]=r
        print("RESULT",key,json.dumps(r,separators=(",",":"),allow_nan=False))
        t.to_csv(out/(key+".csv.gz"),index=False)
(out/"metrics.json").write_text(json.dumps(res,indent=2))
