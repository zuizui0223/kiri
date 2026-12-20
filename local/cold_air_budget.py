from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd
from scipy.ndimage import gaussian_filter
out=Path("out");out.mkdir(exist_ok=True)
@lru_cache(None)
def tile(i,j):
    p=Path(f"frozen/tile{i}_{j}.npz")
    if not p.exists():return None
    with np.load(p) as f:return f["data"],f["inv"].ravel()
def elev(x,y):
    a=np.full(x.shape,np.nan)
    for key in np.unique(np.floor(y).astype(int)*1000+np.floor(x).astype(int)):
        i,j=divmod(int(key),1000)
        sel=(np.floor(y)==i)&(np.floor(x)==j)
        t=tile(i,j)
        if t is None:continue
        data,inv=t
        col=inv[0]*x[sel]+inv[1]*y[sel]+inv[2]
        row=inv[3]*x[sel]+inv[4]*y[sel]+inv[5]
        a[sel]=data[np.clip(np.floor(row).astype(int),0,data.shape[0]-1),np.clip(np.floor(col).astype(int),0,data.shape[1]-1)]
    return a
dirs=[(dy,dx) for dy in [-1,0,1] for dx in [-1,0,1] if dy or dx]
def route(raw,core,speed):
    # Open boundaries and <=0-m DEM cells are drains, not cold-air sources.
    land=(raw>0)&np.isfinite(raw)
    land[[0,-1],:]=False;land[:,[0,-1]]=False
    h=gaussian_filter(np.where(np.isfinite(raw),raw,0),1)
    slopes=np.stack([np.maximum(0,(h-np.roll(h,(-dy,-dx),axis=(0,1)))/(90*np.hypot(dy,dx))) for dy,dx in dirs])
    maxs=slopes.max(axis=0)
    weight=slopes**1.5
    weight/=np.maximum(weight.sum(axis=0),1e-30)
    # Prescribed effective speed at 5% gradient (not fitted); 5-min finite-volume transfer.
    v=np.minimum(1.,speed*np.sqrt(maxs/.05))
    transfer=(1-np.exp(-300*v/90))*land
    fraction=weight*transfer
    assert fraction.sum(axis=0).max()<=1+1e-12
    m=np.zeros_like(h); inflow=outflow=0.; source_total=0.
    N=core.sum(); L=(land&core).sum()
    records=[[0,0.,0.,0.,0.,0.]]
    inc=[~core&np.roll(core,(-dy,-dx),axis=(0,1)) for dy,dx in dirs]
    exc=[core&~np.roll(core,(-dy,-dx),axis=(0,1)) for dy,dx in dirs]
    for step in range(1,193):
        src=land/12
        m+=src
        flux=fraction*m
        new=m-flux.sum(axis=0)
        for k,(dy,dx) in enumerate(dirs):
            inflow+=flux[k][inc[k]].sum()
            outflow+=flux[k][exc[k]].sum()
            new+=np.roll(flux[k],(dy,dx),axis=(0,1))
        # Remove air reaching an open drain; track the sink inside the control area as export.
        outflow+=new[core&~land].sum()
        new[~land]=0
        assert new.min()>-1e-10
        m=new
        source_total+=L/12
        if step%12==0:
            storage=m[core].sum()
            assert abs(storage-(source_total+inflow-outflow))<1e-6*max(1,source_total+inflow)
            records.append([step//12,inflow/N,outflow/N,(inflow-outflow)/N,storage/N,source_total/N])
    return records
def synthetic_test():
    x,y=np.meshgrid(np.arange(-12,13),np.arange(-12,13));core=(x*x+y*y)<=9
    # Flat no lateral flow and bowl positive inflow.
    a=np.array(route(np.full(x.shape,100.),core,.3))
    b=np.array(route(100.+x*x+y*y,core,.3))
    assert abs(a[-1,3])<1e-8 and b[-1,3]>0
    assert np.allclose(b[:,4],b[:,3]+b[:,5])
synthetic_test()
s=pd.read_csv("frozen/sites.csv")
v=np.arange(-56,57)*90
X,Y=np.meshgrid(v,v)
core=np.hypot(X,Y)<=270
rows=[]
for r in s.itertuples():
    a=elev(r.LONGITUDE+X/(111320*np.cos(np.radians(r.LATITUDE))),r.LATITUDE+Y/111320)
    valid=np.isfinite(a)&(a>-500)
    assert valid.mean()>=.95 and valid[core].all(),(r.station,valid.mean())
    a[~valid]=np.nan
    for speed in [.15,.3,.6]:
        for record in route(a,core,speed):
            rows.append([r.station,speed,*record,valid.mean(),((a>0)&core).sum()/core.sum()])
    print(r.station,flush=True)
pd.DataFrame(rows,columns="station speed hours inflow outflow net storage local_source coverage land_fraction".split()).to_csv(out/"routing.csv",index=False)
