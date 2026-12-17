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
files=sorted(Path("data").glob("*.npz"))
out=Path("out")
out.mkdir(exist_ok=True)
dates=pd.DatetimeIndex([pd.Timestamp(p.stem) for p in files])
assert dates.is_unique
ys=[]
scans={}
for i,f in enumerate(files):
    with np.load(f) as z:
        if not i:
            pid=z["pid"]
            meta=z["meta"]
        cur=z["meta"]
        if np.array_equal(pid,z["pid"]) and np.allclose(meta,cur,rtol=0,atol=1e-5):
            ys.append(z["y"])
        else:
            dist,idx=cKDTree(cur[:,3:]*[111.2,86.]).query(meta[:,3:]*[111.2,86.])
            keep=(dist<.35)&(cur[idx,0]==meta[:,0])
            print("GRID",f.stem,len(cur),keep.sum(),np.quantile(dist,[0,.5,1]),flush=True)
            if keep.mean()<.99:continue
            assert np.unique(idx[keep]).size==keep.sum()
            shift.append([f.stem,int(keep.sum()),float(dist[keep].max())])
            ys.append(np.where(keep,z["y"][idx],-1))
        scans[f.stem]=z["scans"].tolist()
(out/"scans.json").write_text(json.dumps(scans,indent=2))
dates=pd.DatetimeIndex([pd.Timestamp(k) for k in scans])
y=np.stack(ys,axis=1)
valid=(y>=0).all(axis=1)
print("CALENDAR",len(files),len(y),valid.sum(),flush=True)
assert valid.sum()>15000
y=y[valid]
d=pd.DataFrame(meta[valid],columns=["box","ilat","ilon","lat","lon"])
d["pid"]=pid[valid]
d["cell"]=d.ilat*10000+d.ilon
d["elev"]=terrain(d).mean(axis=(1,2))
np.savez_compressed(out/"detections.npz",y=y,pid=d.pid.values,dates=dates.strftime("%Y%m%d").to_numpy(dtype=str))
months=[[np.flatnonzero((dates.year==yr)&(dates.month==m)) for m in range(1,13)] for yr in (2023,2024)]
n=min(len(t) for yr in months for t in yr)
assert n>=10
rng=np.random.default_rng(226)
reps=40
order=np.array([[[rng.permutation(t)[:n] for t in yr] for yr in months] for _ in range(reps)])
def weights(arr):
    return np.eye(len(files))[arr].mean(axis=(2,3)).reshape(-1,len(files)).T
def corr(x):
    v=rankdata(np.round(x,10),axis=0)
    v-=v.mean(axis=0)
    v/=np.maximum(1e-10,np.linalg.norm(v,axis=0))
    return (v[:,::2]*v[:,1::2]).sum(axis=0)
def groups(g):
    code=pd.factorize(g)[0]
    counts=np.bincount(code)
    return csr_matrix((1/counts[code],(code,np.arange(len(g))))),code
def assess(b,v):
    b=b.reset_index(drop=True)
    mat,cell=groups(b.cell)
    r={"pixel":corr(v),"local":corr(v-(mat@v)[cell]),"era_cell":corr(mat@v)}
    for km in [5,10,25,50]:
        gx=np.floor((b.lon-b.lon.min())*111.2*np.cos(np.deg2rad(b.lat.mean()))/km)
        gy=np.floor((b.lat-b.lat.min())*111.2/km)
        agg,_=groups(gx*1000+gy)
        r[str(km)]=corr(agg@v)
    rates=[]
    pairs=[]
    for _,g in b.groupby("cell"):
        h=g.elev.values
        i,j=np.where(np.triu(abs(h[:,None]-h)<=50,1))
        if not len(i):continue
        a=v[g.index]
        dx=np.sign(np.round(a[i]-a[j],8))
        z=dx[:,::2]*dx[:,1::2]
        count=(z!=0).sum(axis=0)
        rates.append(np.divide((z>0).sum(axis=0),count,out=np.full(len(count),np.nan),where=count>0))
        pairs.append(count)
    r["rank"]=np.nanmean(rates,axis=0)
    r["pairs"]=np.sum(pairs,axis=0)
    r["mae"]=np.abs(v[:,::2]-v[:,1::2]).mean(axis=0)
    return r
results={}
audit=dict(n=len(dates),pixels=len(d),shift=shift,excluded=[p.stem for p in files if p.stem not in scans])
print("RESULT","audit",json.dumps(audit,separators=(",",":")))
def run(name,w):
    v=y@w
    if name=="full":
        d["year2023"]=v[:,0]
        d["year2024"]=v[:,1]
        d.to_csv(out/"sites.csv.gz",index=False)
    boxes=[assess(b,v[b.index]) for _,b in d.groupby("box")]
    r={}
    for k in boxes[0]:
        a=np.stack([b[k] for b in boxes])
        avg=a.sum(axis=0) if k=="pairs" else a.mean(axis=0)
        r[k]=[float(avg.mean()),*np.quantile(avg,[.025,.975]).tolist(),*a.mean(axis=1).tolist()]
    results[name]=r
    print("RESULT",name,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
for k in sorted(set([1,3,6,10,n])):
    run(str(12*k),weights(order[:1 if k==15 else reps,:,:,:k]))
# Full available month-balanced calendars, including dates beyond the shortest month.
w=np.zeros((len(files),2))
for i,yr in enumerate(months):
    for t in yr:w[t,i]=1/(12*len(t))
run("full",w)
# Split both years together to separate between-year changes from date sampling.
for m in [1,3,n//2]:
    a=order[:,:,:,:m].reshape(reps,24,m)
    b=order[:,:,:,m:2*m].reshape(reps,24,m)
    run("mixed"+str(24*m),weights(np.stack([a,b],axis=1)))
results["calendar"]=[[len(t) for t in yr] for yr in months]
print("RESULT","calendar",json.dumps(results["calendar"],separators=(",",":")))
(out/"results.json").write_text(json.dumps(results,indent=2))
