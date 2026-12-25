"""V1.2 controls: terrain without wind, and the published 100 m map (docs/SLOPE_V12_CONTROLS_PLAN.md). Same mask, samples and hold-out as slope_v12_landsat.py."""
import sys,glob,re,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import numpy as np,pandas as pd
import slope_japan as sj
import sat_contact as sc
import hima500 as hm
from scipy.ndimage import map_coordinates,shift,uniform_filter
def score():
    import fine_japan as fj
    import fine100 as ff
    import rasterio as rio
    import rasterio.windows
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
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
    static=[]
    for dist in (2,5,10):
        for di,dj in ((dist,0),(0,-dist),(-dist,0),(0,dist)): static.append((z-shift(z,(di,dj),order=0,mode="nearest"))/1000)
    # One-grid-cell relief in addition to the original 1/2.5/5 km features.
    local_terrain=[]
    for k,(di,dj) in enumerate(((1,0),(0,-1),(-1,0),(0,1))):
        up=shift(z,(di,dj),order=0,mode="nearest")
        local_terrain.append(vals[f"w{k}"]*(z-up)/1000)
    blocks=[]
    for i in range(0,sj.NR,200):
        for j in range(0,sj.NC,200):
            s=np.s_[i:i+200,j:j+200];zz=z[s]; arrays=[vals["base"][s],vals["par"][s],S[s]]+[v[s] for v in terrain+local_terrain]
            m=(zz>=200)&np.logical_and.reduce([np.isfinite(a) for a in arrays])
            if m.sum()<400 or len(np.unique(np.floor(zz[m]/100)))<3: continue
            R=[hm.resid(a,zz,m)[0] for a in arrays]; m &= np.logical_and.reduce([np.isfinite(a) for a in R])
            lat=int(sj.N-1-i/200);lon=int(sj.W+j/200)
            blocks.append(dict(i=i,j=j,lat=lat,lon=lon,group=f"{lat//2}_{lon//2}",m=m,base=R[0],par=R[1],truth=R[2],X=np.stack(R[3:15],axis=-1),G=np.stack([hm.resid(v[s],zz,m)[0] for v in static],axis=-1)))
    assert len(blocks)>=40
    rng=np.random.default_rng(117);groups=np.array([x["group"] for x in blocks]); rows=[]
    def corr(a,b):return float(np.corrcoef(a,b)[0,1])
    def fine(a,m):
        w=uniform_filter(m.astype(float),5);return np.where(m&(w>.5),a-uniform_filter(np.where(m,a,0),5)/np.maximum(w,1e-8),np.nan)
    # Each model has the identical geographic holdout. Landsat is never used for fitting.
    names=["baseline","parallax","both","static"]
    maps={n:np.full(shape,np.nan,np.float32) for n in names}
    for tr,te in GroupKFold(n_splits=5).split(blocks,groups=groups):
        samples=[]
        for k in tr:
            g=blocks[k];ix=np.flatnonzero(g["m"]);samples.append((k,rng.choice(ix,min(2000,len(ix)),replace=False)))
        y=np.concatenate([(blocks[k]["truth"]-blocks[k]["par"]).ravel()[ix] for k,ix in samples]); mods={}
        for arm,f in (("both","X"),("static","G")):
            F=np.concatenate([blocks[k][f].reshape(-1,12)[ix] for k,ix in samples]); assert np.isfinite(F).all(),arm
            mods[arm]=make_pipeline(StandardScaler(),Ridge(alpha=100.)).fit(F,y)
        for k in te:
            g=blocks[k];m=g["m"];v={"baseline":g["base"],"parallax":g["par"]}
            for arm,f in (("both","X"),("static","G")): p=g["par"].copy();p[m]+=mods[arm].predict(g[f][m]);v[arm]=p
            for a,x in v.items(): maps[a][g["i"]:g["i"]+200,g["j"]:g["j"]+200]=x

    # Independent sensor: the 13 prior regions and four original holdout mountains.
    # Aggregate the forest-only Landsat 100 m observations to the exact 500 m grid.
    # Keep the same mask for every arm, no Landsat tuning and no reliability correction.
    # Landsat uses its existing May-Oct multiyear climatology, not matched dates. This is cross-sensor spatial validation, not a temporal test.
    rows=[]
    hpath=glob.glob("v11/**/kiri_slope_cloud_100m.tif",recursive=True);assert len(hpath)==1,hpath
    v1path=glob.glob("v11/**/kiri_slope_cloud_500m.tif",recursive=True)
    assert len(v1path)==1,v1path
    with rio.open(v1path[0]) as v1:
        band=list(v1.descriptions).index("warm_1030")+1
        for key,(_,w,south,e,north) in ff.RG.items():
            fs=glob.glob(f"f/**/f_{key}.npz",recursive=True);assert len(fs)==1,(key,fs)
            with np.load(fs[0]) as q:
                ls=q["ls"];H,W=ls.shape
                assert H%5==0 and W%5==0,(key,ls.shape)
                m=(q["tree"]>=.8)&(q["ls_clr"]<.08)&(q["s2_clr"]<.08)&np.isfinite(ls)&(q["t_z"]>=200)
                agg=lambda x:x.reshape(H//5,5,W//5,5).sum((1,3))
                count=agg(m.astype(float)); y=np.where(count>=13,agg(np.where(m,ls,0))/np.maximum(count,1),np.nan)
            i,j=int(round((sj.N-north)/.005)),int(round((w-sj.W)/.005))
            sl=np.s_[i:i+H//5,j:j+W//5];zz=z[sl];vs={a:maps[a][sl] for a in names}
            v=np.full(y.shape,np.nan,np.float32)
            reproject(rio.band(v1,band),v,dst_transform=from_origin(w,north,.005,.005),dst_crs="EPSG:4326",src_nodata=65535,dst_nodata=np.nan,resampling=Resampling.nearest)
            vs["published_v11"]=v*1e-4
            with rio.open(hpath[0]) as h100:
                assert abs(h100.transform.c-sj.W)<1e-6 and abs(h100.transform.f-sj.N)<1e-6 and abs(h100.transform.a-.001)<1e-9
                x=h100.read(1,window=rio.windows.Window(j*5,i*5,W,H)).astype(np.float32); assert x.shape==(H,W)
            ok=x!=65535; cn=agg(ok.astype(float)); vs["published_100m"]=np.where(cn>=13,agg(np.where(ok,x,0))/np.maximum(cn,1)*1e-4,np.nan)
            m=(zz>=200)&np.isfinite(y)&np.logical_and.reduce([np.isfinite(x) for x in vs.values()])
            if m.sum()<150 or len([b for b in np.unique(np.floor(zz[m]/100)) if ((np.floor(zz/100)==b)&m).sum()>=15])<2:
                print("INSUFFICIENT",key,int(m.sum()));continue
            yr=hm.resid(y,zz,m)[0];pr={a:hm.resid(x,zz,m)[0] for a,x in vs.items()}
            for metric in ("elevation_residual","local_2.5km","local_5km"):
                def high(x,k):
                    ww=uniform_filter(m.astype(float),k)
                    return np.where(m&(ww>.5),x-uniform_filter(np.where(m,x,0),k)/np.maximum(ww,1e-8),np.nan)
                yy=yr if metric=="elevation_residual" else high(yr,5 if metric=="local_2.5km" else 10)
                pp={a:x if metric=="elevation_residual" else high(x,5 if metric=="local_2.5km" else 10) for a,x in pr.items()}
                mm=m&np.isfinite(yy)&np.logical_and.reduce([np.isfinite(x) for x in pp.values()])
                if mm.sum()<100:continue
                rows.append(dict(region=key,lockbox=key in fj.NEW,block=f"{int(south)//2}_{int(w)//2}",metric=metric,n=int(mm.sum()),**{a:corr(x[mm],yy[mm]) for a,x in pp.items()}))
    d=pd.DataFrame(rows);assert len(d)>0
    Path("res").mkdir(exist_ok=True);d.to_csv("res/controls_regions.csv",index=False);cols=names+["published_v11","published_100m"];out={}
    for subset,g0 in (("all17",d),("untrained4",d[d.lockbox]),("trained13_100m_favoured",d[~d.lockbox])):
        for metric,g in g0.groupby("metric"):
            g=g.dropna();h={"regions":len(g),"mean":{c:round(float(g[c].mean()),4) for c in cols}}
            for a,b in (("both","static"),("both","parallax"),("static","parallax"),("both","published_100m"),("static","published_100m"),("both","published_v11"),("static","published_v11"),("parallax","published_v11"),("parallax","baseline")):
                de=g[a]-g[b];u=g.assign(delta=de).groupby("block").delta.agg(["sum","count"]);ix=rng.integers(0,len(u),(10000,len(u)));bs=u["sum"].to_numpy()[ix].sum(1)/u["count"].to_numpy()[ix].sum(1)
                h[f"{a}-{b}"]=[round(float(x),4) for x in (de.mean(),*np.quantile(bs,[.025,.975]))]+[int((de>0).sum())]
            out[f"{subset}|{metric}"]=h;print("OUT",subset,metric,json.dumps(h))
    for _,r in d[d.lockbox].iterrows(): print("OUT mountain",r.region,r.metric,r.n,{c:round(float(r[c]),3) for c in cols})
    Path("res/controls_summary.json").write_text(json.dumps(out,indent=1))
if __name__=="__main__":score()
