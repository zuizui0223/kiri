"""Prepare multiscale and independent satellite history inputs for cell-centered low liquid detections."""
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

# Align a prior year by geographic center, excluding any mismatch over 350 m.
history=[]
stamps=[]
manifest={}
ref=d[["lat","lon"]].values*[111.2,86.]
for path in sorted(Path("history").glob("*.npz")):
    dt=pd.Timestamp(path.stem)
    assert dt.year==2022 and dt not in dates
    with np.load(path) as h:
        dist,idx=cKDTree(h["meta"][:,3:]*[111.2,86.]).query(ref)
        good=(dist<.35)&(h["meta"][idx,0]==d.box.values)
        if good.mean()<.99:continue
        assert len(np.unique(idx[good]))==good.sum()
        history.append(np.where(good,h["y"][idx],-1))
        stamps.append(dt)
        manifest[path.stem]=h["scans"].tolist()
assert len(stamps)==len(set(stamps))>=120
month=pd.DatetimeIndex(stamps).month
Y=np.stack(history,axis=1).astype(float)
Y[Y<0]=np.nan
annual=np.mean([np.nanmean(Y[:,month==i],axis=1) for i in range(1,13)],axis=0)
assert np.isfinite(annual).all()
(out/"history.json").write_text(json.dumps(manifest,indent=2))
# Construct native grid neighbor image, aligned north up. Replace missing edge
# values and the masked center with the mean of available neighbors only.
pid=d.pid.values.astype(int)
neighbors=pd.Index(pid)
images=[]
for step in (1,2):
    offsets=np.array([step*(i*10000+j) for i in range(-2,3) for j in range(-2,3)])
    ind=neighbors.get_indexer((pid[:,None]+offsets).ravel()).reshape(-1,25)
    ind[:,12]=-1
    assert not np.any(ind==np.arange(len(d))[:,None])
    patch=np.where(ind>=0,annual[ind],np.nan)
    mean=np.nanmean(patch,axis=1,keepdims=True)
    images.append((np.where(np.isfinite(patch),patch,mean)-mean).reshape(-1,5,5))
    images.append(np.broadcast_to(mean,(len(d),25)).reshape(-1,5,5))
assert np.isfinite(images).all()
# DEM grids of 2, 5, 10, 20 km total width; sample a cross at each outer node.
patches=[z[:,::4,::4]-d.elev.values[:,None,None]]
for km in (5,10,20):
    xg,yg=np.meshgrid(np.linspace(-500*km,500*km,5),np.linspace(500*km,-500*km,5))
    lat,lon=d.lat.values[:,None,None],d.lon.values[:,None,None]
    h=np.mean([sample(lat+(yg+j)/111200,lon+(xg+i)/(111200*np.cos(np.radians(lat))))
               for i,j in [(0,0),(350,0),(-350,0),(0,350),(0,-350)]],axis=0)
    patches.append(h-d.elev.values[:,None,None])
img=np.stack(patches+images,axis=1).astype(np.float32)
F=np.dstack([cont,profile,cloud])
assert F.shape[-1]==16
np.savez(out/"inputs.npz",X=X,img=img,inv=inv,F=F,pid=pid)
for yr in [2023,2024]:
    ix,w,y=target(yr)
    G,H=stats(F,ix,w,y)
    np.savez(out/f"{yr}.npz",G=G,H=H,w=w,y=y,f=F[:,ix])
d.to_csv(out/"sites.csv.gz",index=False)
audit.update(hist=len(stamps),monthly=np.bincount(month)[1:].tolist(),min_days=int(np.isfinite(Y).sum(axis=1).min()),pixels=len(d))
print("RESULT","inputs",json.dumps(audit,separators=(",",":")),flush=True)
