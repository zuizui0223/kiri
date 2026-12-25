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
    assert len(T)>=(10 if month=="2025-10" else 20),(month,len(T))   # no Himawari-9 images from 2025-10-12 (docs/SLOPE_V12_CONTROLS_PLAN.md)
    A=np.array(A);B=np.array(B);H=np.unpackbits(np.array(H),axis=1)[:,:len(z)]
    for k,ix in enumerate(np.array_split(np.arange(len(z)),sj.NCH)):
        np.savez_compressed(f"o/c{k}_{month}.npz",a=A[:,ix],b=B[:,ix],h=np.packbits(H[:,ix],axis=1))
    np.savez_compressed(f"o/m_{month}.npz",t=np.array(T),v=np.array(V))
    print("OUT",month,len(T),len(ts),flush=True)

def stats(k):
    q=np.load("p/px.npz"); ix=np.array_split(np.arange(len(q["z"])),sj.NCH)[k]; P=len(ix)
    files=sorted(x for x in glob.glob(f"o/**/c{k}_*.npz",recursive=True) if Path(x).stem.split("_")[-1] in MONTHS); assert len(files)==12,files
    M=[np.load(re.sub(r"c\d+_","m_",x)) for x in files]
    t=pd.to_datetime(np.concatenate([m["t"] for m in M]),format="ISO8601"); month=np.asarray(t.month); hours=np.asarray(t.hour)
    V=np.concatenate([m["v"] for m in M]); a=np.concatenate([np.load(x)["a"] for x in files]); b=np.concatenate([np.load(x)["b"] for x in files])
    h=np.concatenate([np.unpackbits(np.load(x)["h"],axis=1)[:,:P] for x in files]).astype(bool)
    y0=sj.classify(a,h,hours,month,np.ones(len(t),bool)); del a
    y1=sj.classify(b,h,hours,month,np.ones(len(t),bool)); del b,h
    common=(y0<255)&(y1<255); f=[]
    for y in (y0,y1):
        monthly=[]
        for m in range(5,11):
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


MONTHS={f"{y}-{m:02d}" for y in (2024,2025) for m in range(5,11)}
if __name__=="__main__":
    if sys.argv[1]=="extract":extract(sys.argv[2])
    else:stats(int(sys.argv[2]))
