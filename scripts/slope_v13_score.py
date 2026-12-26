"""V1.3 pre-specified geographic cross-fit, cause diagnostics and independent Landsat.
No Landsat target enters geometry selection or terrain fitting."""
import sys,glob,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.ndimage import shift,uniform_filter
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import slope_japan as sj
import hima500 as hm
import fine_japan as fj
import fine100 as ff
from slope_v13_extract import ARMS

def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and np.std(x)>0 and np.std(y)>0 else np.nan
def hp(x,m,k):
    w=uniform_filter(m.astype(float),k)
    return np.where(m&(w>.5),x-uniform_filter(np.where(m,x,0),k)/np.maximum(w,1e-8),np.nan)
def resid(x,z,m):
    return hm.resid(x,z,m)[0].astype(np.float32)
def score():
    import rasterio as rio
    from rasterio.warp import reproject,Resampling
    from rasterio.transform import from_origin
    rng=np.random.default_rng(826);q=np.load("p/px.npz");shape=(sj.NR,sj.NC)
    z=np.zeros(shape,np.float32);z[q["i"],q["j"]]=q["z"]
    A={a:np.full(shape,np.nan,np.float32) for a in ARMS}
    wind=np.full((4,*shape),np.nan,np.float32);diag=np.zeros((6,*shape),np.float32)
    files=glob.glob("st/**/s_*.npz",recursive=True);assert len(files)==sj.NCH
    for f in files:
        with np.load(f) as p:
            i,j=q["i"][p["ix"]],q["j"][p["ix"]]
            for a in ARMS:A[a][i,j]=p[a]
            wind[:,i,j]=p["wind"];diag[:,i,j]=p["diag"]
    S=np.zeros(shape,np.float32);C=np.zeros_like(S)
    for f in glob.glob("s2o/**/s2_*.npz",recursive=True):
        with np.load(f) as p:S+=p["s"];C+=p["c"]
    S=np.where(C>0,S/np.maximum(C,1),np.nan);del C
    # Static terrain control and wind-dependent interactions, same scales and directions.
    X=[];W=[]
    for dist in (2,5,10):
        for k,(di,dj) in enumerate(((dist,0),(0,-dist),(-dist,0),(0,dist))):
            rel=(z-shift(z,(di,dj),order=0,mode="nearest"))/1000
            X.append(rel);W.append(rel*wind[k])
    del wind
    blocks=[];lags=[]
    for i in range(0,sj.NR,200):
        for j in range(0,sj.NC,200):
            sl=np.s_[i:i+200,j:j+200];zz=z[sl];a={k:v[sl] for k,v in A.items()};truth=S[sl]
            xs=[x[sl] for x in X];ws=[x[sl] for x in W]
            m=(zz>=200)&np.isfinite(truth)&np.logical_and.reduce([np.isfinite(x) for x in list(a.values())+xs+ws])
            if m.sum()<400:continue
            b=np.floor(zz/100).astype(int)
            if sum((m&(b==k)).sum()>=15 for k in np.unique(b[m]))<3:continue
            a={k:resid(v,zz,m) for k,v in a.items()};y=resid(truth,zz,m)
            x=np.stack([resid(v,zz,m) for v in xs],-1);w=np.stack([resid(v,zz,m) for v in ws],-1)
            lat=int(sj.N-1-i/200);lon=int(sj.W+j/200);group=f"{lat//2}_{lon//2}"
            d=diag[:,i:i+200,j:j+200][:,m].sum(1)
            dg=dict(missing=float(d[1]/max(d[0],1)),filled=float(d[2]/max(d[1],1)),height=float(d[4]/max(d[3],1)),shift_native=float(d[5]/max(d[3],1)))
            blocks.append(dict(i=i,j=j,lat=lat,lon=lon,group=group,m=m,a=a,y=y,x=x,w=w,**dg))
            # Positive dy moves the predicted cloud map south. All lags/arms use exactly identical interior support.
            zzs={k:{dy:shift(v,(dy,0),order=0,mode="constant",cval=np.nan) for dy in range(-2,3)} for k,v in a.items()}
            mm=m&np.isfinite(y)&np.logical_and.reduce([np.isfinite(v) for zzv in zzs.values() for v in zzv.values()])
            mm[:2]=False;mm[-2:]=False
            if mm.sum()>=250:
                for arm,rs in zzs.items():
                    v=[corr(rs[dy][mm],y[mm]) for dy in range(-2,3)]
                    if np.isfinite(v).all():
                        k=int(np.argmax(v));best=float(k-2)
                        if 0<k<4:
                            den=v[k-1]-2*v[k]+v[k+1]
                            if den<0:best+=float(np.clip(.5*(v[k-1]-v[k+1])/den,-.5,.5))
                        lags.append(dict(lat=lat,lon=lon,group=group,arm=arm,n=int(mm.sum()),best_south_grid=best,zero_r=v[2],best_r=max(v),r_m2=v[0],r_m1=v[1],r_0=v[2],r_p1=v[3],r_p2=v[4],**dg))
    del A,X,W,S,diag
    assert len(blocks)>=40
    Path("res").mkdir(exist_ok=True)
    lag=pd.DataFrame(lags);lag.to_csv("res/lag_by_cell.csv",index=False)
    diag_summary={}
    for arm,g in lag.groupby("arm"):
        diag_summary[arm]={"cells":len(g),"mean_best_south_grid":float(g.best_south_grid.mean()),"median_abs_shift":float(g.best_south_grid.abs().median()),"mean_zero_r":float(g.zero_r.mean()),"mean_lag_gain":float((g.best_r-g.zero_r).mean())}
    g=lag[lag.arm=="p2"]
    diag_summary["p2_lag_associations"]={v:float(spearmanr(g.best_south_grid,g[v],nan_policy="omit").statistic) for v in ("lat","lon","missing","height","shift_native")} if len(g)>3 else {}
    print("LAG_DIAGNOSTICS",json.dumps(diag_summary),flush=True)
    groups=np.array([b["group"] for b in blocks])
    names=("p2","geometry","p2_static","p2_wind","geometry_static","combined")
    maps={a:np.full(shape,np.nan,np.float32) for a in names};rows=[];choices=[]
    for fold,(tr,te) in enumerate(GroupKFold(n_splits=5).split(blocks,groups=groups)):
        # Select a geometry on training S2 only, by equal-weight elevation residual and 10-grid (~5 km) local r.
        merit={}
        for a in ARMS:
            pairs=[]
            for k in tr:
                g=blocks[k];m=g["m"];p=g["a"][a];y=g["y"]
                ph,yh=hp(p,m,10),hp(y,m,10);mh=m&np.isfinite(ph)&np.isfinite(yh)
                if mh.sum()>=100:pairs.append(.5*corr(p[m],y[m])+.5*corr(ph[mh],yh[mh]))
            merit[a]=float(np.nanmean(pairs))
        best=max(ARMS,key=lambda a:merit[a]);choices.append(dict(fold=fold,chosen=best,**merit))
        ids=[(k,rng.choice(np.flatnonzero(blocks[k]["m"]),min(2000,blocks[k]["m"].sum()),replace=False)) for k in tr]
        def features(g,wind):
            return np.concatenate([g["x"],g["w"]],-1) if wind else g["x"]
        mods={}
        for arm in ("p2",best):
            for wi in (False,True):
                xx=np.concatenate([features(blocks[k],wi).reshape(-1,24 if wi else 12)[ix] for k,ix in ids])
                yy=np.concatenate([(blocks[k]["y"]-blocks[k]["a"][arm]).ravel()[ix] for k,ix in ids])
                mods[arm,wi]=make_pipeline(StandardScaler(),Ridge(alpha=100.)).fit(xx,yy)
        for k in te:
            g=blocks[k];m=g["m"];y=g["y"]
            def pred(a,wi):
                p=g["a"][a].copy();p[m]+=mods[a,wi].predict(features(g,wi)[m]);return p
            P={"p2":g["a"]["p2"],"geometry":g["a"][best],"p2_static":pred("p2",False),"p2_wind":pred("p2",True),"geometry_static":pred(best,False),"combined":pred(best,True)}
            for a,p in P.items():maps[a][g["i"]:g["i"]+200,g["j"]:g["j"]+200]=p
            for metric,scale in (("elev",0),("local2.5",5),("local5",10)):
                yy=hp(y,m,scale) if scale else y;pp={a:hp(v,m,scale) if scale else v for a,v in P.items()}
                mm=m&np.isfinite(yy)&np.logical_and.reduce([np.isfinite(v) for v in pp.values()])
                if mm.sum()>=100:rows.append(dict(lat=g["lat"],lon=g["lon"],group=g["group"],metric=metric,n=int(mm.sum()),fold=fold,**{a:corr(v[mm],yy[mm]) for a,v in pp.items()}))
    pd.DataFrame(choices).to_csv("res/geometry_choices.csv",index=False)
    df=pd.DataFrame(rows);df.to_csv("res/s2_scores.csv",index=False)
    def summary(d,base,extras):
        out={}
        for metric,g0 in d.groupby("metric"):
            cols=list(names)+extras;g=g0.dropna(subset=cols)
            if len(g)<2:continue
            h={"n":len(g),"mean":g[cols].mean().to_dict()}
            for a,b in [(a,base) for a in cols if a!=base]+[("p2_wind","p2_static"),("combined","geometry_static"),("combined","p2_wind")]:
                de=g[a]-g[b];u=g.assign(delta=de).groupby("group").delta.agg(["sum","count"])
                ix=rng.integers(0,len(u),(10000,len(u)));bs=u["sum"].to_numpy()[ix].sum(1)/u["count"].to_numpy()[ix].sum(1)
                h[a+"_vs_"+b]={"delta":float(de.mean()),"lo":float(np.quantile(bs,.025)),"hi":float(np.quantile(bs,.975)),"wins":int((de>0).sum())}
            out[metric]=h
        return out
    out={"lag":diag_summary,"s2":summary(df,"p2",[]),"geometry_choices":choices}
    # Landsat is independent of all tuning. Same 2024–25 seasonal reference primary, long term secondary.
    v12path=next(Path("v12").rglob("kiri_slope_cloud_500m.tif"))
    with rio.open(v12path) as pub:
        band=list(pub.descriptions).index("warm_1030")+1
        for root in ("fs","f"):
            rows=[]
            for key,(_,w,so,e,north) in ff.RG.items():
                paths=glob.glob(f"{root}/**/f_{key}.npz",recursive=True)
                if len(paths)!=1:print("MISSING REF",root,key,paths);continue
                with np.load(paths[0]) as p:
                    ls=p["ls"];H,W=ls.shape
                    m=(p["tree"]>=.8)&(p["ls_clr"]<.08)&(p["s2_clr"]<.08)&np.isfinite(ls)&(p["t_z"]>=200)
                    ag=lambda a:a.reshape(H//5,5,W//5,5).sum((1,3))
                    count=ag(m.astype(float));y=np.where(count>=13,ag(np.where(m,ls,0))/np.maximum(count,1),np.nan)
                i,j=int(round((sj.N-north)/sj.D)),int(round((w-sj.W)/sj.D));sl=np.s_[i:i+H//5,j:j+W//5]
                zz=z[sl];P={a:maps[a][sl] for a in names}
                v=np.full(y.shape,np.nan,np.float32)
                reproject(rio.band(pub,band),v,dst_transform=from_origin(w,north,sj.D,sj.D),dst_crs="EPSG:4326",src_nodata=65535,dst_nodata=np.nan,resampling=Resampling.nearest)
                P["published_v12"]=v*1e-4
                m=(zz>=200)&np.isfinite(y)&np.logical_and.reduce([np.isfinite(v) for v in P.values()])
                b=np.floor(zz/100).astype(int)
                if m.sum()<150 or sum((m&(b==k)).sum()>=15 for k in np.unique(b[m]))<2:print("INSUFFICIENT",root,key,int(m.sum()));continue
                yr=resid(y,zz,m);pr={a:resid(v,zz,m) for a,v in P.items()}
                for metric,scale in (("elev",0),("local2.5",5),("local5",10)):
                    yy=hp(yr,m,scale) if scale else yr;pp={a:hp(v,m,scale) if scale else v for a,v in pr.items()}
                    mm=m&np.isfinite(yy)&np.logical_and.reduce([np.isfinite(v) for v in pp.values()])
                    if mm.sum()>=100:rows.append(dict(region=key,lockbox=key in fj.NEW,group=f"{int(so)//2}_{int(w)//2}",metric=metric,n=int(mm.sum()),**{a:corr(v[mm],yy[mm]) for a,v in pp.items()}))
            d=pd.DataFrame(rows);d.to_csv(f"res/landsat_{root}.csv",index=False)
            assert len(d)>0,root
            out[root]={"matched_p2":summary(d,"p2",["published_v12"]),"vs_release":summary(d,"published_v12",["published_v12"]),"holdouts":summary(d[d.lockbox],"p2",["published_v12"])}
    Path("res/summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":score()
