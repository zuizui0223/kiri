from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import io,time,heapq
from scipy.ndimage import label
import numpy as np,pandas as pd,requests,rasterio
from rasterio.io import MemoryFile
out=Path("out");out.mkdir(exist_ok=True)
s=pd.read_csv("stations/new_sites.csv")
assert len(s)>=8
def name(i,j):
    return f"Copernicus_DSM_COG_30_{'N' if i>=0 else 'S'}{abs(i):02d}_00_{'E' if j>=0 else 'W'}{abs(j):03d}_00_DEM"
def fetch(ij):
    i,j=ij;n=name(i,j);url=f"https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif"
    for k in range(3):
        try:
            r=requests.get(url,timeout=90)
            if r.status_code==404:return i,j,None
            r.raise_for_status()
            with MemoryFile(r.content) as f:
                with f.open() as a:
                    arr=a.read(1);inv=~a.transform
                    if a.nodata is not None:arr=np.where(arr==a.nodata,np.nan,arr)
            return i,j,(arr,inv)
        except Exception:
            if k==2:raise
            time.sleep(1)
def positions(r,radius,step):
    xy=np.arange(-radius,radius+1,step);X,Y=np.meshgrid(xy,xy);dist=np.hypot(X,Y);mask=dist<=radius
    x=r.LONGITUDE+X[mask]/(111320*np.cos(np.radians(r.LATITUDE)));y=r.LATITUDE+Y[mask]/111320
    angle=np.mod(np.degrees(np.arctan2(X[mask],Y[mask])),360)
    return x,y,dist[mask],angle
keys=set()
for r in s.itertuples():
    for rad,step in [(1980,90),(15120,270)]:
        x,y,_,_=positions(r,rad,step)
        keys.update(zip(np.floor(y).astype(int),np.floor(x).astype(int)))
print("tiles",len(keys),flush=True)
tiles={}
with ThreadPoolExecutor(8) as pool:
    for i,j,a in pool.map(fetch,sorted(keys)):tiles[i,j]=a
pd.DataFrame([(i,j,a is not None) for (i,j),a in tiles.items()],columns=["lat","lon","present"]).to_csv(out/"tiles.csv",index=False)
def sample(x,y):
    x=np.asarray(x);y=np.asarray(y);z=np.full(x.shape,np.nan)
    for i,j in set(zip(np.floor(y).astype(int),np.floor(x).astype(int))):
        a=tiles[i,j]
        if a is None:continue
        v,inv=a;mask=(np.floor(y)==i)&(np.floor(x)==j)
        c,r=inv*(x[mask],y[mask]);c=np.clip(np.floor(c).astype(int),0,v.shape[1]-1);r=np.clip(np.floor(r).astype(int),0,v.shape[0]-1)
        z[mask]=v[r,c]
    return z
# A square 5.4 km search domain (90 m grid). Missing cells are open boundaries.
# Priority flood from a floor within 450 m of site; lowest escape saddle.
def geom(z):
    n,m=z.shape; cy,cx=n//2,m//2
    finite=np.isfinite(z); zz=np.where(finite,z,-1e4)
    yy,xx=np.indices(z.shape);rad=np.hypot(yy-cy,xx-cx)
    candidates=finite&(rad<=5)
    if not candidates.any() or not finite[cy,cx]:return [0.]*9
    start=np.unravel_index(np.argmin(np.where(candidates,z,np.inf)),z.shape)
    best=np.full(z.shape,np.inf);best[start]=zz[start];pq=[(best[start],*start)]
    parent={};end=None
    neighbors=[(a,b) for a in (-1,0,1) for b in (-1,0,1) if a or b]
    while pq:
        cost,y,x=heapq.heappop(pq)
        if cost!=best[y,x]:continue
        if y in (0,n-1) or x in (0,m-1) or not finite[y,x]:
            end=(y,x);break
        for a,b in neighbors:
            u,v=y+a,x+b
            if 0<=u<n and 0<=v<m:
                new=max(cost,zz[u,v])
                if new<best[u,v]:
                    best[u,v]=new;parent[u,v]=(y,x);heapq.heappush(pq,(new,u,v))
    if end is None:return [0.]*9
    spill=best[end];base=z[start]
    depth=spill-base
    # Open valleys support a shallow, continuously drained 30 m layer even when the sill is lower.
    top=base+30.;site_depth=top-z[cy,cx]
    if np.nanquantile(z,.9)-base<50:return [0.]*9
    if site_depth<=2:return [0.,0.,0.,max(0,depth),max(0,site_depth),0.,0.,0.,0.]
    ids,k=label(finite&(z<top),structure=np.ones((3,3)))
    basin=ids==ids[start]
    if ids[start]==0 or not basin[cy,cx]:return [0.,0.,0.,depth,site_depth,0.,0.,0.,0.]
    area=basin.sum()*8100.;volume=np.sum(top-z[basin])*8100.
    # D8 downhill paths to the enclosed floor; sinks outside basin are excluded.
    receiver=np.full(n*m,-1,dtype=int);slope=np.zeros(n*m)
    for y in range(1,n-1):
        for x in range(1,m-1):
            if not finite[y,x] or basin[y,x]:continue
            k=y*m+x
            for a,b in neighbors:
                u,v=y+a,x+b
                if not finite[u,v]:continue
                vgrad=(z[y,x]-z[u,v])/(90*np.hypot(a,b))
                if vgrad>slope[k]:slope[k]=vgrad;receiver[k]=u*m+v
    drains=basin.ravel().copy()
    for k in np.argsort(zz.ravel()):
        if receiver[k]>=0 and drains[receiver[k]]:drains[k]=True
    slopes=drains&~basin.ravel()
    source=slopes.sum()*8100.
    mean_slope=np.mean(slope[slopes]) if slopes.any() else 0.
    # Gap width proxy from cross section normal to escape path, at +10 m above sill.
    route=[end]
    while route[-1]!=start:route.append(parent[route[-1]])
    si=int(np.argmax([zz[q] for q in route]));sy,sx=route[si]
    p=route[max(0,si-2)];q=route[min(len(route)-1,si+2)]
    dy,dx=q[0]-p[0],q[1]-p[1];norm=max(np.hypot(dy,dx),1)
    normal=np.array([-dx,dy])/norm
    width=0
    for j in range(-10,11):
        iy,ix=np.rint(np.array([sy,sx])+j*normal).astype(int)
        if 0<=iy<n and 0<=ix<m and finite[iy,ix] and z[iy,ix]<=top:width+=90
    az=np.arctan2(end[1]-start[1],end[0]-start[0])
    return [area,volume,source,max(0,depth),site_depth,max(90.,width) if spill<top else 0.,mean_slope,np.sin(az),np.cos(az)]
if __name__=="__main__":
    # Synthetic enclosed bowl and monotonic open slope: no labels involved.
    yy,xx=np.indices((21,21));test=100+((yy-10)**2+(xx-10)**2)*.5
    assert geom(test)[0]>0
    assert geom(np.zeros_like(xx,dtype=float))[0]==0
    rows=[]
    for r in s.itertuples():
        xy=np.arange(-5400,5401,90);X,Y=np.meshgrid(xy,xy)
        z=sample(r.LONGITUDE+X.ravel()/(111320*np.cos(np.radians(r.LATITUDE))),r.LATITUDE+Y.ravel()/111320).reshape(X.shape)
        rows.append([r.station,*geom(z)])
    cols=["station","area","volume","source_area","depth","site_depth","outlet_width","slope","outlet_e","outlet_n"]
    df=pd.DataFrame(rows,columns=cols)
    assert np.isfinite(df.select_dtypes("number")).all().all() and len(df)==len(s)
    df.to_csv(out/"cv_geometry.csv",index=False);print(df.describe().to_string(),flush=True)

rows=[]
for r in s.itertuples():
    x,y,_,_=positions(r,1980,90);h=sample(x,y)
    center=sample([r.LONGITUDE],[r.LATITUDE])[0]
    assert np.isfinite(center) and np.isfinite(h).mean()>=.75
    floor=np.nanquantile(h,.10);med=np.nanmedian(h);height=max(0,center-floor)
    x,y,dist,ang=positions(r,15120,270);b=sample(x,y)
    row=[r.station,center,med,center-med,floor,height,np.exp(-height/75)]
    for rad in [5000,15000]:
        ok=(dist>1980)&(dist<=rad)
        cov=np.isfinite(b[ok]).mean()
        # Missing ocean-edge tiles are not counted as mountain walls; sectors with <50% coverage get zero relief.
        ann=b[ok];depression=max(0,np.nanmedian(ann)-center)
        sector=[]
        for k in range(16):
            q=ok&(ang>=k*22.5)&(ang<(k+1)*22.5);v=b[q]
            sector.append(max(0,np.nanquantile(v,.9)-center) if len(v) and np.isfinite(v).mean()>=.5 else 0)
        wall=np.quantile(sector,.25);enclosed=np.mean(np.array(sector)>50)
        score=np.clip(wall/200,0,1)*np.clip(depression/150,0,1)
        row += [cov,depression,wall,enclosed,score]
    rows.append(row)
cols=["station","dem90","med2","tpi","floor2","above_floor","local_gate"]+[f"{x}{rad}" for rad in [5,15] for x in ["coverage","depression","wall","enclosure","basin"]]
df=pd.DataFrame(rows,columns=cols)
assert len(df)==len(s) and np.isfinite(df.select_dtypes("number")).all().all()
df.to_csv(out/"terrain.csv",index=False);print(df.describe().to_string(),flush=True)
Path("tiles").mkdir(exist_ok=True)
for (i,j),a in tiles.items():
    if a is not None:np.savez_compressed(f"tiles/tile{i}_{j}.npz",data=a[0],inv=list(a[1]))
