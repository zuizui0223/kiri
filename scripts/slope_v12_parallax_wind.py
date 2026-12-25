"""V1.2 factorial spatial audit: matched dates, low-cloud-top parallax, directional terrain, held-out spatial blocks."""
import sys,glob,re,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import numpy as np,pandas as pd
import slope_japan as sj
import sat_contact as sc
import hima500 as hm
from scipy.ndimage import map_coordinates,shift,uniform_filter
def paired_one(t, R, C, lat, lon, z, tmp):
    """Codes 0-250 = reflectance / 0.005, 253 = snow surface, 255 = missing; and a flag for high cloud."""
    import fsspec, h5py
    from satpy import Scene
    from scipy.ndimage import map_coordinates as mc, uniform_filter
    ks = [k for k in sc.s3_keys(f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/") if re.search(r"_B0(3_FLDK_R05|5_FLDK_R20)_S0(2|3)10\.DAT", k)]
    if len(ks) != 4: raise IOError(f"L1b files {len(ks)}")
    def dl(k):
        r = sc.get(f"{sc.H9}/{k}")
        if r is None: raise IOError(k)
        p = tmp / Path(k).name; p.write_bytes(r.content); return str(p)
    with ThreadPoolExecutor(4) as ex: fs = list(ex.map(dl, ks))
    s = Scene(reader="ahi_hsd", filenames=fs); s.load(["B03", "B05"]); r0, r1, c0, c1 = int(R.min()) - 15, int(R.max()) + 15, int(C.min()) - 15, int(C.max()) + 15; o = {}
    for b, f in (("B03", 4), ("B05", 1)): q = s[b]; y0 = 0 if q.shape[0] == 5500 * f else 550 * f; o[b] = np.asarray(q[r0 * f - y0:r1 * f - y0, c0 * f:c1 * f].values, np.float32)
    for p in fs: Path(p).unlink()
    if not np.isfinite(o["B03"]).any(): raise IOError("empty window")
    mu = sj.cosz(t, lat, lon); a = np.nan_to_num(o["B03"], nan=-999); b3coarse=uniform_filter(a,4,origin=-2)[::4,::4]
    def sample(rr,cc):
        v = mc(a, [(rr+.5)*4-.5-r0*4,(cc+.5)*4-.5-c0*4],order=1)
        w3=mc(b3coarse,[rr-r0,cc-c0],order=1); w5=mc(np.nan_to_num(o["B05"],nan=-999),[rr-r0,cc-c0],order=1)
        ok=(v>=0)&(mu>.15)&(w3>0)&(w5>=0); m=np.maximum(mu,.15)
        ref,b3,b5=v/m*2,w3/m/100,w5/m/100; nd=(b3-b5)/np.maximum(b3+b5,1e-3)
        snow=(b3>.15)&((nd>.4)|((nd>.2)&(b3<.45)))
        return np.where(ok,np.where(snow,253,np.clip(ref,0,250)),255).astype(np.uint8)
    k=[x for x in sc.s3_keys(f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/") if "AHI-CHGT_" in x or "CLOUD_HEIGHT" in x]
    if not k: raise IOError("no CHGT")
    with fsspec.filesystem("http",block_size=2**20).open(f"{sc.H9}/{k[0]}") as fh,h5py.File(fh) as f:
        hh=np.asarray(f["CldTopHght" if "CldTopHght" in f else next(v for v in f if "hght" in v.lower() or "height" in v.lower())][r0:r1,c0:c1],np.float32)
    def h_at(rr,cc):
        return hh[np.round(rr).astype(int)-r0,np.round(cc).astype(int)-c0]
    h=h_at(R,C); lim=np.maximum(4000,z+2000); high=np.where(h>=0,h,0)>lim
    # Ground-registered clear/high pixels unchanged; only low cloud-top displacement.
    valid=np.isfinite(h)&(h>z)&(h<=lim)
    rr,cc=sj.nav(lat,lon,np.where(valid,h,z))
    h2=h_at(rr,cc); valid2=valid&np.isfinite(h2)&(h2>z)&(h2<=lim)
    rr,cc=sj.nav(lat,lon,np.where(valid2,h2,np.where(valid,h,z)))
    base=sample(R,C); par=sample(rr,cc)
    print("SHIFT",float(valid.mean()),float(np.mean(np.hypot(rr-R,cc-C)[valid])) if valid.any() else 0,flush=True)
    return base,par,high


def extract(month):
    q=np.load("p/px.npz"); z=q["z"]; la,lo=sj.latc(q["i"]),sj.lonc(q["j"]); R,C=sj.nav(la,lo,z)
    tmp=Path("tmp");tmp.mkdir(exist_ok=True); Path("o").mkdir(exist_ok=True)
    sc.H9="https://noaa-himawari9.s3.amazonaws.com"; ds=sj.zarr()
    ts=[x for x in sj.times(month) if x.hour==1]; A=[]; B=[]; H=[]; T=[]; V=[]
    for t in ts:
        try:
            with ThreadPoolExecutor(2) as ex:
                f=ex.submit(sj.wind,ds,t); a,b,h=paired_one(t,R,C,la,lo,z,tmp); v=f.result()
        except Exception as e:
            print("FAIL",t,type(e).__name__,str(e)[:120],flush=True);continue
        A.append(a); B.append(b); H.append(np.packbits(h)); V.append(v); T.append(t.isoformat())
    assert len(T)>=20,(month,len(T))
    A=np.array(A);B=np.array(B);H=np.unpackbits(np.array(H),axis=1)[:,:len(z)]
    for k,ix in enumerate(np.array_split(np.arange(len(z)),sj.NCH)):
        np.savez_compressed(f"o/c{k}_{month}.npz",a=A[:,ix],b=B[:,ix],h=np.packbits(H[:,ix],axis=1))
    np.savez_compressed(f"o/m_{month}.npz",t=np.array(T),v=np.array(V))
    print("OUT",month,len(T),len(ts),flush=True)

def stats(k):
    q=np.load("p/px.npz"); ix=np.array_split(np.arange(len(q["z"])),sj.NCH)[k]; P=len(ix)
    files=sorted(glob.glob(f"o/**/c{k}_*.npz",recursive=True)); assert len(files)==12
    M=[np.load(re.sub(r"c\d+_","m_",x)) for x in files]
    t=pd.to_datetime(np.concatenate([m["t"] for m in M]),format="ISO8601"); month=np.asarray(t.month); hours=np.asarray(t.hour)
    V=np.concatenate([m["v"] for m in M]); a=np.concatenate([np.load(x)["a"] for x in files]); b=np.concatenate([np.load(x)["b"] for x in files])
    h=np.concatenate([np.unpackbits(np.load(x)["h"],axis=1)[:,:P] for x in files]).astype(bool)
    y0=sj.classify(a,h,hours,month,np.ones(len(t),bool)); del a
    y1=sj.classify(b,h,hours,month,np.ones(len(t),bool)); del b,h
    common=(y0<255)&(y1<255); f=[]
    for y in (y0,y1):
        monthly=[]
        for m in range(6,12):
            sel=month==m; n=common[sel].sum(0); monthly.append(np.where(n>=20,((y[sel]==1)&common[sel]).sum(0)/np.maximum(n,1),np.nan))
        f.append(np.mean(monthly,axis=0).astype(np.float32))
    la,lo=sj.latc(q["i"][ix]),sj.lonc(q["j"][ix]); co=[(sj.WLA[0]-la)/.25,(lo-sj.WLO[0])/.25]
    wind=np.zeros((4,P),np.float32); n=np.zeros(P,np.float32)
    for i in range(len(t)):
        if not np.isfinite(V[i]).all(): continue
        u,v=(map_coordinates(V[i,c],co,order=1) for c in (0,1))
        d=np.where(abs(v)>=abs(u),np.where(v<0,0,2),np.where(u<0,1,3))
        ok=common[i]&(np.hypot(u,v)>=3); n+=ok
        for k0 in range(4): wind[k0]+=ok&(d==k0)
    wind=wind/np.maximum(n,1); wind[:,n<30]=np.nan
    Path("st").mkdir(exist_ok=True);np.savez_compressed(f"st/s_{k}.npz",ix=ix,base=f[0],par=f[1],wind=wind,n=common.sum(0),nt=len(t))

def score():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold
    q=np.load("p/px.npz"); shape=(sj.NR,sj.NC); z=np.zeros(shape,np.float32); z[q["i"],q["j"]]=q["z"]
    vals={k:np.full(shape,np.nan,np.float32) for k in ("base","par","n","w0","w1","w2","w3")}
    files=glob.glob("st/**/s_*.npz",recursive=True);assert len(files)==sj.NCH
    for path in files:
        with np.load(path) as x:
            i,j=q["i"][x["ix"]],q["j"][x["ix"]]
            for k in ("base","par","n"): vals[k][i,j]=x[k]
            for k in range(4): vals[f"w{k}"][i,j]=x["wind"][k]
    S=np.zeros(shape,np.float32);C=np.zeros_like(S)
    for path in glob.glob("s2o/**/s2_*.npz",recursive=True):
        with np.load(path) as p:S+=p["s"];C+=p["c"]
    assert C.max()>0
    S=np.where(C>0,S/np.maximum(C,1),np.nan)
    # Windward relief at 1, 2.5 and 5 km (approx grid distances); from N,E,S,W.
    terrain=[]
    for dist in (2,5,10):
        for k,(di,dj) in enumerate(((dist,0),(0,-dist),(-dist,0),(0,dist))):
            up=shift(z,(di,dj),order=0,mode="nearest");terrain.append(vals[f"w{k}"]*(z-up)/1000)
    blocks=[]
    for i in range(0,sj.NR,200):
        for j in range(0,sj.NC,200):
            s=np.s_[i:i+200,j:j+200];zz=z[s]; arrays=[vals["base"][s],vals["par"][s],S[s]]+[v[s] for v in terrain]
            m=(zz>=200)&np.logical_and.reduce([np.isfinite(a) for a in arrays])
            if m.sum()<400 or len(np.unique(np.floor(zz[m]/100)))<3: continue
            R=[hm.resid(a,zz,m)[0] for a in arrays]; m &= np.logical_and.reduce([np.isfinite(a) for a in R])
            lat=int(sj.N-1-i/200);lon=int(sj.W+j/200)
            blocks.append(dict(lat=lat,lon=lon,group=f"{lat//2}_{lon//2}",m=m,base=R[0],par=R[1],truth=R[2],X=np.stack(R[3:],axis=-1)))
    assert len(blocks)>=40
    rng=np.random.default_rng(117);groups=np.array([x["group"] for x in blocks]); rows=[]
    def corr(a,b):return float(np.corrcoef(a,b)[0,1])
    def fine(a,m):
        w=uniform_filter(m.astype(float),5);return np.where(m&(w>.5),a-uniform_filter(np.where(m,a,0),5)/np.maximum(w,1e-8),np.nan)
    for tr,te in GroupKFold(n_splits=5).split(blocks,groups=groups):
        samples=[]
        for k in tr:
            g=blocks[k];ix=np.flatnonzero(g["m"]);samples.append((k,rng.choice(ix,min(2000,len(ix)),replace=False)))
        X=np.concatenate([blocks[k]["X"].reshape(-1,12)[ix] for k,ix in samples])
        mods={}
        for arm in ("base","par"):
            y=np.concatenate([(blocks[k]["truth"]-blocks[k][arm]).ravel()[ix] for k,ix in samples])
            mods[arm]=make_pipeline(StandardScaler(),Ridge(alpha=100.)).fit(X,y)
        for k in te:
            g=blocks[k];m=g["m"]; pred={}
            for arm in ("base","par"):
                p=g[arm].copy();p[m]+=mods[arm].predict(g["X"][m]);pred[arm+"_wind"]=p
            variants={"baseline":g["base"],"parallax":g["par"],"wind":pred["base_wind"],"both":pred["par_wind"]}
            for metric in ("elevation_residual","local_2.5km"):
                y=g["truth"] if metric=="elevation_residual" else fine(g["truth"],m)
                v={a:b if metric=="elevation_residual" else fine(b,m) for a,b in variants.items()}
                mm=m&np.isfinite(y)&np.logical_and.reduce([np.isfinite(a) for a in v.values()])
                if mm.sum()<300:continue
                rows.append(dict(lat=g["lat"],lon=g["lon"],block=g["group"],metric=metric,n=int(mm.sum()),**{a:corr(b[mm],y[mm]) for a,b in v.items()}))
    d=pd.DataFrame(rows);Path("res").mkdir(exist_ok=True);d.to_csv("res/cells.csv",index=False);summary={}
    for metric,x in d.groupby("metric"):
        x=x.dropna(); summary[metric]={"cells":len(x),"mean":x[["baseline","parallax","wind","both"]].mean().to_dict()}
        for arm in ("parallax","wind","both"):
            delta=x[arm]-x.baseline;g=x.assign(delta=delta).groupby("block").delta.agg(["sum","count"])
            idx=rng.integers(0,len(g),(10000,len(g)));bs=g["sum"].to_numpy()[idx].sum(1)/g["count"].to_numpy()[idx].sum(1)
            summary[metric][arm]={"delta":float(delta.mean()),"lo":float(np.quantile(bs,.025)),"hi":float(np.quantile(bs,.975)),"wins":int((delta>0).sum())}
    Path("res/summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="extract":extract(sys.argv[2])
    elif cmd=="stats":stats(int(sys.argv[2]))
    else:score()
