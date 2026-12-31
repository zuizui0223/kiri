"""RF37: regional, morphology-conditioned inverse habitat selection.
No plant record is a fog label; no fog raster is changed. Static choice model,
not trajectory IRL or measured carbon balance. The source grids are 20 km.
"""
from pathlib import Path
import sys, json, hashlib, glob
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import GroupKFold
from pyproj import Transformer
import geopandas as gp
import rasterio as rio
from sklearn.preprocessing import StandardScaler
O=Path("rf37"); O.mkdir(exist_ok=True)
SRC=Path("rf37-source")
SHA="6bff476cf0d16eff5d2312497b961084c8ffe6738164bc3e07bd660fa804a5e9"
BASE=["z","zsd","mountain_fraction","north1","east1","north5","east5","tpi2","tpi5","tpi10","relief","sea","tas_jja","tas_djf","pr_jja","pr_djf","d_warm","d_modis","survey_log"]
A=["annual"]
S=["warm_minus_cold"]
H=["warm_night_minus_day","cold_night_minus_day"]
D=["dry_annual","dry_warm_minus_cold","dry_warm_night_minus_day","dry_cold_night_minus_day"]
TRAITS=["filmy","coriaceous","evergreen","long_creeping","high_dissection"]
# All arms include morphology x conventional climate/terrain. T0 tests shared
# timing without trait interaction; T1 allows timing-specific associations.
ARMS={"base":(BASE,BASE),"annual":(BASE+A,BASE+A),"season":(BASE+A+S,BASE+A+S),
      "diel":(BASE+A+S+H,BASE+A+S+H),"dry":(BASE+A+D,BASE+A+D),
      "all_shared_timing":(BASE+A+S+H+D,BASE+A),
      "all_trait_timing":(BASE+A+S+H+D,BASE+A+S+H+D)}
def one(p):
    q=glob.glob(p,recursive=True);assert len(q)==1,(p,q);return q[0]
def sample(path, r,c,bands):
    with rio.open(one(path)) as f:
        assert f.crs.to_epsg()==4326 and np.allclose([f.transform.a,f.transform.e,f.transform.c,f.transform.f],[.005,-.005,122,46])
        a=np.stack([f.read(i)[r,c] for i in bands],axis=1).astype(float)
        a[a>10000]=np.nan
        return a/10000.
def grid_key(x,y,x0,y0):
    return np.floor((x-x0)/20000).astype(np.int64)*10000+np.floor((y-y0)/20000).astype(np.int64)
def prepare():
    with open("zip/realfog-japan-v1.2.zip","rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==SHA
    shape=gp.read_file(SRC/"japan_ferns_shape_full.gpkg")
    b=shape.geometry.bounds
    x0,y0=b.minx.min(),b.miny.min()
    assert np.allclose(b.maxx-b.minx,20000) and np.allclose(b.maxy-b.miny,20000)
    shape["x"]=(b.minx+b.maxx)/2;shape["y"]=(b.miny+b.maxy)/2
    shape["k"]=grid_key(shape.x,shape.y,x0,y0)
    assert shape.k.is_unique
    tf=Transformer.from_crs("EPSG:4326",shape.crs,always_xy=True)
    # All-land denominator, not just the product domain >=600m.
    land=pd.read_pickle(one("land/**/jp.pkl"))
    x,y=tf.transform(land.lo.to_numpy(),land.la.to_numpy())
    den=pd.DataFrame({"k":grid_key(x,y,x0,y0),"w":np.cos(np.deg2rad(land.la))}).groupby("k").w.sum()
    L=np.load("rf36-input/p2-layers/layers.npz")
    good=L["z"]>=600
    i=L["i"][good].astype(int);j=L["j"][good].astype(int)
    assert len(i)==344609,(len(i),L["z"].min())
    d=pd.DataFrame({k:L[k][good] for k in BASE if k in L.files})
    lat=46-(i+.5)*.005;lon=122+(j+.5)*.005
    x,y=tf.transform(lon,lat)
    d["k"]=grid_key(x,y,x0,y0)
    d["w"]=np.cos(np.deg2rad(lat))
    f=sample("v12/**/*_fog.tif",i,j,[1,2,3]);dry=sample("v12/**/*_fog_without_rain.tif",i,j,[1,2,3])
    d["annual"]=f[:,2];d["warm_minus_cold"]=f[:,0]-f[:,1]
    d["dry_annual"]=dry[:,2];d["dry_warm_minus_cold"]=dry[:,0]-dry[:,1]
    for season,suffix in [("warm","may-oct"),("cold","nov-apr")]:
        for pre,filename in [("","fog"),("dry_","fog_without_rain")]:
            v=sample(f"v12/**/*_{filename}_by_hour_{suffix}.tif",i,j,range(1,9))
            # 0,3,6,21 JST versus 9,12,15; exclude twilight 18.
            d[pre+season+"_night_minus_day"]=v[:,[0,1,2,7]].mean(1)-v[:,[3,4,5]].mean(1)
    vcols=list(d.columns.difference(["k","w"]))
    d=d.dropna(subset=vcols);assert len(d)>340000
    # all eligible grid cells are averaged, weighted by their area.
    zsd=d.groupby("k").z.std()
    num=d.groupby("k").w.sum()
    g=d[vcols].multiply(d.w,axis=0).assign(k=d.k).groupby("k").sum().div(num,axis=0)
    g["mountain_fraction"]=num/den;g["zsd"]=zsd
    assert g.mountain_fraction.dropna().max()<1.01
    g["mountain_pixels"]=d.groupby("k").size()
    g=g.reset_index().merge(shape.drop(columns="geometry"),on="k")
    g["survey_log"]=np.log1p(g.abundance)
    g["block"]=(np.floor(g.x/100000).astype(int).astype(str)+":"+np.floor(g.y/100000).astype(int).astype(str))
    comm=pd.read_csv(SRC/"japan_ferns_comm_full.csv").set_index("grids")
    assert set(np.unique(comm.values))=={0,1}
    t=pd.read_csv(SRC/"japan_ferns_traits_lucid.csv").set_index("taxon")
    tc=pd.DataFrame(index=t.index)
    def binset(cols):
        a=t[cols];return (a==1).any(axis=1).astype(float).where(a.isin([0,1]).all(axis=1))
    tc["filmy"]=binset(["leaf_lamina_texture_filmy"])
    tc["coriaceous"]=binset([c for c in t if c.startswith("leaf_lamina_texture_") and c.endswith("coriaceous")])
    tc["evergreen"]=binset(["evergreen_deciduous_evergreen"])
    tc["long_creeping"]=binset(["rhizome_erect_crreping_long_creeping"])
    tc["high_dissection"]=binset([c for c in t if c.startswith("leaf_lamina_dissection_fertile_frond_") and c.split("frond_")[1][0] in "234"])
    tc=tc.dropna().loc[lambda d:d.index.isin(comm.columns)]
    print("source",len(shape),comm.shape,len(t),"complete matched traits",len(tc),"filmy",int(tc.filmy.sum()),flush=True)
    return g,comm,tc
def choices(g,comm,tc,fraction):
    # 20 km specimen incidence, not field-confirmed absence. Restricted to
    # well-collected, mountain-rich regions, controls within same 100 km block
    # and approximately similar recorded effort. No species range extrapolation.
    g=g[(g.mountain_fraction>=fraction)&(g.mountain_pixels>=30)&(g.abundance>=50)].dropna(subset=BASE+A+S+H+D).reset_index(drop=True)
    C=comm.loc[g.grids,tc.index].to_numpy().astype(bool)
    rng=np.random.default_rng(37)
    I=[];J=[]
    blocks=g.block.to_numpy();eff=g.survey_log.to_numpy()
    for k in range(C.shape[1]):
        if C[:,k].sum()<5 or len(set(blocks[C[:,k]]))<3:continue
        for i in np.flatnonzero(C[:,k]):
            pool=np.flatnonzero((blocks==blocks[i])&~C[:,k]&(np.abs(eff-eff[i])<=np.log(4)))
            if len(pool)<3:continue
            j=rng.choice(pool,3,replace=False)
            I.append([i,*j]);J.append(k)
    I=np.array(I,int);J=np.array(J,int)
    assert len(I)>100 and (blocks[I]==blocks[I[:,[0]]]).all()
    assert np.all(C[I[:,0],J]) and not np.any(C[I[:,1:],J[:,None]])
    return g,I,J
def design(g,tc,I,J,tr,cols,inter):
    # Train-only scaling. Species-level trait values are known covariates.
    c=list(dict.fromkeys(cols+inter));sc=StandardScaler().fit(g.iloc[np.unique(I[tr])][c])
    z=sc.transform(g[c]);z=z[I];z=z-z[:,[0]]
    zd=z[:,:,[c.index(k) for k in cols]]
    zz=z[:,:,[c.index(k) for k in inter]]
    T=tc[TRAITS].to_numpy()[J]
    # Keep binary trait scale to regularize sparse filmy estimates.
    cross=(zz[:,:,:,None]*T[:,None,None,:]).reshape(len(J),4,-1)
    return np.concatenate([zd,cross],axis=2).astype(np.float32), cols+[a+"__"+b for a in inter for b in TRAITS]
def weights(J):
    _,inv,n=np.unique(J,return_inverse=True,return_counts=True);w=1/n[inv];return w/w.sum()
def fit(B,w):
    size=B.shape[-1];flat=B.reshape(-1,size)
    def obj(co):
        u=(flat@co).reshape(-1,4);lz=logsumexp(u,axis=1)
        p=np.exp(u-lz[:,None])*w[:,None]
        return float(w@lz+.04*(co@co)),flat.T@p.ravel()+.08*co
    r=minimize(obj,np.zeros(size),jac=True,method="L-BFGS-B",options={"maxiter":150,"ftol":1e-8})
    if not r.success:raise RuntimeError(r.message)
    return r.x
def folds(group):
    return list(GroupKFold(5).split(np.zeros(len(group)),groups=group))
def bootstrap(a,groups,wt):
    z=pd.DataFrame({"g":groups,"d":a*wt,"w":wt}).groupby("g").sum().to_numpy()
    rng=np.random.default_rng(37);ii=rng.integers(0,len(z),(1000,len(z)))
    v=z[ii].sum(1);return np.quantile(v[:,0]/v[:,1],[.025,.975])
def evaluate(g,I,J,tc,frac,mode):
    b=g.block.to_numpy()[I[:,0]];gen=np.array([x.split("_")[0] for x in tc.index])[J]
    fs=folds(b if mode=="region" else gen)
    if mode=="joint":
        fg=folds(gen);fb=folds(b);fs=[]
        for (_,gtest),(_,btest) in zip(fg,fb):
            gt=np.isin(gen,gen[gtest]);bt=np.isin(b,b[btest])
            fs.append((np.flatnonzero(~gt&~bt),np.flatnonzero(gt&bt)))
    pred={a:np.full(len(I),np.nan) for a in ARMS};rank={a:np.full(len(I),np.nan) for a in ARMS};coef=[]
    for k,(tr,te) in enumerate(fs):
        if mode in ("region","joint"):assert not set(b[tr])&set(b[te])
        if mode in ("genus","joint"):assert not set(gen[tr])&set(gen[te])
        if len(te)==0:continue
        for name,(cols,inter) in ARMS.items():
            X,keys=design(g,tc,I,J,tr,cols,inter);co=fit(X[tr],weights(J[tr]))
            u=X[te]@co;pred[name][te]=logsumexp(u,axis=1)
            rank[name][te]=((u[:,1:]<0)+.5*(u[:,1:]==0)).mean(1)
            coef.extend(dict(fraction=frac,mode=mode,fold=k,arm=name,feature=n,coef=v) for n,v in zip(keys,co))
        print("fold",frac,mode,k,len(tr),len(te),flush=True)
    ok=np.isfinite(pred["base"]);out=[];sp=[]
    for subset,mask in [("all",ok),("filmy",ok&(tc.filmy.to_numpy()[J]==1)),("nonfilmy",ok&(tc.filmy.to_numpy()[J]==0))]:
        if mask.sum()<10:continue
        jj=J[mask];w=weights(jj)
        for name in ARMS:
            nll=pred[name][mask];r=rank[name][mask];d=nll-pred["base"][mask];da=nll-pred["annual"][mask]
            lo,hi=bootstrap(da,b[mask] if mode!="genus" else gen[mask],w)
            out.append(dict(fraction=frac,mode=mode,subset=subset,arm=name,n=int(mask.sum()),species=len(set(jj)),blocks=len(set(b[mask])),genera=len(set(gen[mask])),nll=w@nll,rank=w@r,delta_base=w@d,delta_annual=w@da,annual_lo=lo,annual_hi=hi))
    for j in set(J[ok]):
        q=ok&(J==j)
        for name in ARMS:sp.append(dict(fraction=frac,mode=mode,taxon=tc.index[j],filmy=int(tc.filmy.iloc[j]),n=q.sum(),arm=name,nll=pred[name][q].mean(),rank=rank[name][q].mean()))
    return out,coef,sp
def main():
    g,c,t=prepare();res=[];co=[];sp=[];cover=[]
    for frac in [.30,.50]:
        h,I,J=choices(g,c,t,frac)
        cover.append(dict(fraction=frac,regions=len(h),blocks=h.block.nunique(),sets=len(I),species=len(set(J)),filmy_species=int(t.iloc[np.unique(J)].filmy.sum()),filmy_sets=int(t.filmy.to_numpy()[J].sum())))
        for mode in (["region","genus","joint"] if frac==.30 else ["region"]):
            a,b,d=evaluate(h,I,J,t,frac,mode);res+=a;co+=b;sp+=d
    for name,rows in [("coverage",cover),("scores",res),("coefficients_by_fold",co),("species_scores",sp)]:
        pd.DataFrame(rows).to_csv(O/(name+".csv"),index=False)
    print(pd.DataFrame(cover).to_string(index=False));print(pd.DataFrame(res).round(4).to_string(index=False))
    (O/"decision.json").write_text(json.dumps({"release_sha256":SHA,"product_modified":False,"source":"10.6084/m9.figshare.16655263","model":"morphology-conditioned maxent habitat choice; one step, not trajectory IRL","target":"recorded 20km cell vs three local collection-background cells; no true absence","physiology":"morphological traits, not directly measured desiccation tolerance, leaf wetness, water uptake or carbon flux","timing":"climatological marginals, not event duration or wetness persistence","independence":"external specimen compilation; overlap with earlier GBIF is unknown; region, genus and joint holdouts; no meteorological validation","thresholds":"30% land above 600m primary, 50% sensitivity, >=50 specimens, >=30 mountain pixels; no site-level inference"},indent=2))
if __name__=="__main__":main()
