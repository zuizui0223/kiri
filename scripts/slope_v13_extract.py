"""V1.3 diagnostic: exactly reproduce P2, then perturb only the cloud-height mapping.
Run extract YYYY-MM | stats K. Nominal 10:30 JST, 2024–25 May–Oct."""
import glob,re,sys
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from scipy.ndimage import map_coordinates as mc,distance_transform_edt
import slope_v12_full as full
import slope_japan as sj
import slope_v1 as sv
import sat_contact as sc
ARMS=("p2","hplus","hminus","interp","fill","l2north","l2south")

def variants(D,G,mu):
    B3,B3c,B5,hh,r0,c0=D
    z,R,C,dR,dC=(G[k] for k in ("z","R","C","dR","dC"))
    lim=np.maximum(4000,z+2000)
    def pos(h):return R+dR*(h-z),C+dC*(h-z)
    def sample(r,c):
        v=mc(B3,[(r+.5)*4-.5-r0*4,(c+.5)*4-.5-c0*4],order=1)
        w3=mc(B3c,[r-r0,c-c0],order=1);w5=mc(B5,[r-r0,c-c0],order=1)
        ok=(v>=0)&(mu>.15)&(w3>0)&(w5>=0);m=np.maximum(mu,.15)
        b3,b5=w3/m/100,w5/m/100;nd=(b3-b5)/np.maximum(b3+b5,1e-3)
        snow=(b3>.15)&((nd>.4)|((nd>.2)&(b3<.45)))
        return np.where(ok,np.where(snow,253,np.clip(v/m*2,0,250)),255).astype(np.uint8)
    def low(x,zz=z,ll=lim):return np.isfinite(x)&(x>zz)&(x<=ll)
    valid=np.isfinite(hh)&(hh>0)&(hh<25000)
    hh0=np.where(valid,hh,0).astype(np.float32); mask=valid.astype(np.float32)
    def getter(kind):
        def at(r,c):
            rr=r-r0;cc=c-c0
            if kind=="interp":
                w=mc(mask,[rr,cc],order=1,mode="constant",cval=0)
                return np.where(w>=.75,mc(hh0,[rr,cc],order=1,mode="constant",cval=0)/np.maximum(w,1e-6),np.nan)
            dy={"l2north":-.25,"l2south":.25}.get(kind,0)
            return hh[np.clip(np.round(r+dy).astype(np.int32)-r0,0,hh.shape[0]-1),np.clip(np.round(c).astype(np.int32)-c0,0,hh.shape[1]-1)]
        return at
    def retrieve(at):
        h=at(R,C);v1=low(h);h1=np.where(v1,h,z)
        h2=at(*pos(h1));h1=np.where(v1&low(h2),h2,h1)
        hp=np.full(len(z),np.nan,np.float32)
        for H in np.arange(np.ceil(float(lim.max())/250)*250,0,-250):
            w=np.flatnonzero(np.isnan(hp)&(H>z)&(H-250<=lim))
            if not len(w):continue
            dh=H-z[w];x=at(R[w]+dR[w]*dh,C[w]+dC[w]*dh)
            k=np.isfinite(x)&(abs(x-H)<=250)&(x>z[w])&(x<=lim[w]);hp[w[k]]=x[k]
        f=np.isfinite(hp)
        return np.where(f,hp,h1),f,v1,h
    h,f,v1,h0=retrieve(getter("p2"))
    high=np.where(h0>=0,h0,0)>lim
    base=sample(*pos(h)); ground=sample(R,C)
    out={"p2":base}
    has=h>z
    for name,dh in (("hplus",500),("hminus",-500)):
        hh1=np.where(has,np.maximum(z,np.minimum(lim+500,h+dh)),z)
        out[name]=sample(*pos(hh1))
    for name in ("interp","l2north","l2south"):
        a,_,_,_=retrieve(getter(name));out[name]=sample(*pos(a))
    # Missing-height arm: only unresolved bright non-snow, non-high-cloud terrain sightlines.
    # Borrow nearest native cloud-height retrieval within one L2 cell, then map to ground.
    # This is a diagnostic candidate, not a validated cloud-height observation.
    dist,inds=distance_transform_edt(~valid,return_indices=True)
    near=hh[tuple(inds)]
    rr=np.clip(np.round(R).astype(int)-r0,0,hh.shape[0]-1);cc=np.clip(np.round(C).astype(int)-c0,0,hh.shape[1]-1)
    missing=(~has)&(~high)&(ground>45)&(ground<251)
    hnear=near[rr,cc];use=missing&(dist[rr,cc]<=1.01)&low(hnear)
    out["fill"]=sample(*pos(np.where(use,hnear,h)))
    # Keep original P2 high-cloud mask across arms. Diagnostics are not labels.
    br=(ground>45)&(ground<251)&~high
    diag=np.stack([br,missing,use,has,np.where(has,h-z,0),np.where(has,-dR*(h-z),0)]).astype(np.float32)
    return out,high,diag

def extract(month):
    G=full.geo();off=full.offsets();ds=sj.zarr();tmp=Path("tmp");tmp.mkdir(exist_ok=True)
    ts=[t for t in sj.times(month) if t.hour==1]
    A={k:[] for k in ARMS};H=[];T=[];V=[];Dsum=np.zeros((6,len(G["z"])),np.float32)
    checked=False
    for t in ts:
        try:
            order=(8,9) if t<datetime(2022,12,13,tzinfo=timezone.utc) else (9,8);err=None
            for sat in order:
                sc.H9=sv.B[sat]
                a,b=off[(f"{t:%Y-%m}",sat,t.hour)]
                g={**G,"R":G["R"]+a,"C":G["C"]+b}
                try:
                    with ThreadPoolExecutor(2) as ex:
                        fut=ex.submit(sj.wind,ds,t);data=full.load(t,g,tmp);v=fut.result()
                    break
                except IOError as e:err=e
            else:raise err
            mu=sj.cosz(t,G["la"],G["lo"])
            out,hi,d=variants(data,g,mu)
            if not checked:
                _,_,p2,h0,_=full.place(data,g,mu)
                assert np.array_equal(out["p2"],p2) and np.array_equal(hi,h0),"P2 reproduction failed"
                checked=True
        except AssertionError:raise
        except Exception as e:
            print("FAIL",t,type(e).__name__,str(e)[:150],flush=True);continue
        for k in ARMS:A[k].append(out[k])
        H.append(np.packbits(hi));T.append(t.isoformat());V.append(v);Dsum+=d
    assert len(T)>=20,(month,len(T))
    A={k:np.array(v) for k,v in A.items()};H=np.unpackbits(np.array(H),axis=1)[:,:len(G["z"])]
    Path("o").mkdir(exist_ok=True)
    for k,ix in enumerate(np.array_split(np.arange(len(G["z"])),sj.NCH)):
        np.savez_compressed(f"o/c{k}_{month}.npz",**{a:v[:,ix] for a,v in A.items()},h=np.packbits(H[:,ix],axis=1),diag=Dsum[:,ix])
    np.savez_compressed(f"o/m_{month}.npz",t=np.array(T),v=np.array(V))
    print("OUT",month,len(T),len(ts),"diagnostics",Dsum.sum(1).tolist(),flush=True)

def stats(k):
    q=np.load("p/px.npz");ix=np.array_split(np.arange(len(q["z"])),sj.NCH)[k];P=len(ix)
    files=sorted(glob.glob(f"o/**/c{k}_*.npz",recursive=True));assert len(files)==12
    M=[np.load(re.sub(r"c\d+_","m_",x)) for x in files]
    t=pd.to_datetime(np.concatenate([m["t"] for m in M]),format="ISO8601");mon=np.asarray(t.month);hour=np.asarray(t.hour)
    V=np.concatenate([m["v"] for m in M])
    H=np.concatenate([np.unpackbits(np.load(x)["h"],axis=1)[:,:P] for x in files]).astype(bool)
    common=np.ones(H.shape,bool);Y={}
    for arm in ARMS:
        a=np.concatenate([np.load(x)[arm] for x in files])
        y=sj.classify(a,H,hour,mon,np.ones(len(t),bool));Y[arm]=y;common&=(y<255)
    f={}
    for arm,y in Y.items():
        mf=[]
        for m in range(5,11):
            sel=mon==m;n=common[sel].sum(0);mf.append(np.where(n>=20,((y[sel]==1)&common[sel]).sum(0)/np.maximum(n,1),np.nan))
        f[arm]=np.mean(mf,axis=0).astype(np.float32)
    la,lo=sj.latc(q["i"][ix]),sj.lonc(q["j"][ix]);co=[(sj.WLA[0]-la)/.25,(lo-sj.WLO[0])/.25]
    wind=np.zeros((4,P),np.float32);n=np.zeros(P,np.float32)
    for i in range(len(t)):
        if not np.isfinite(V[i]).all():continue
        u,v=(mc(V[i,c],co,order=1) for c in (0,1))
        d=np.where(abs(v)>=abs(u),np.where(v<0,0,2),np.where(u<0,1,3))
        ok=common[i]&(np.hypot(u,v)>=3);n+=ok
        for k0 in range(4):wind[k0]+=ok&(d==k0)
    wind/=np.maximum(n,1);wind[:,n<30]=np.nan
    dg=sum(np.load(x)["diag"] for x in files)
    Path("st").mkdir(exist_ok=True)
    np.savez_compressed(f"st/s_{k}.npz",ix=ix,**f,wind=wind,diag=dg,n=common.sum(0),nt=len(t))
    print("OUT stats",k,len(t),int(np.isfinite(f["p2"]).sum()),flush=True)
if __name__=="__main__":
    extract(sys.argv[2]) if sys.argv[1]=="extract" else stats(int(sys.argv[2]))
