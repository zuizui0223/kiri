"""Kyushu patch audit using archived mountain-excluded predictions."""
import math
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from rasterio.transform import from_origin
from rasterio.warp import reproject,Resampling
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
import cloudline as c, realfog11 as m
from cloudline import POSE,POS
out=Path('audit')
out.mkdir(exist_ok=True)
report=Path('report')
report.mkdir(exist_ok=True)
proj=Transformer.from_crs(4326,32652,always_xy=True)
# Kyushu main island and Yakushima, UTM zone 52N
T=from_origin(440000,3780000,100,100)
shape=(4700,3900)
src=next(Path('v11').rglob('*_fog_by_hour_may-oct.tif'))
base=np.full((3,*shape),65535,np.uint16)
with rio.open(src) as f:
    print('DATA',f.descriptions,f.scales)
    assert np.allclose(f.scales,1e-4)
    for i in range(3):
        reproject(rio.band(f,4+i),base[i],src_nodata=65535,dst_transform=T,dst_crs='EPSG:32652',dst_nodata=65535,resampling=Resampling.nearest)
valid=base[0]!=65535
assert np.all((base!=65535)==valid[None]) and base[:,valid].max()<=10000
def geometry(n):
    # Invert the cloudline camera projection. Distances already include curvature.
    W,H=960,(720 if n in (101,1058) else 540)
    L,z=c.patches(n,W,H)
    d=c.elevation(n,W,H)[1]
    y,x=np.nonzero(L>0)
    de,dn,yaw,pit,rol,f=POSE[n]
    u,v=(x+.5-W/2)/W,-(y+.5-H/2)/W
    co,si=np.cos(np.radians(rol)),np.sin(np.radians(rol))
    u,v=co*u-si*v,si*u+co*v
    az=np.radians(yaw+np.degrees(np.arctan2(u,f*np.cos(np.radians(pit))-v*np.sin(np.radians(pit)))))
    la,lo=POS[58 if n==1058 else n]
    east,north=proj.transform(lo+(de+d[y,x]*np.sin(az))/(111320*np.cos(np.radians(la))),la+(dn+d[y,x]*np.cos(az))/111200)
    i=((T.f-north)/100).astype(int)
    j=((east-T.c)/100).astype(int)
    assert i.min()>10 and j.min()>10 and i.max()<shape[0]-10 and j.max()<shape[1]-10
    take=valid[i,j]&(z[y,x]>=600)
    return pd.DataFrame(dict(i=i[take],j=j[take],pid=L[y,x][take],z=z[y,x][take]))


import glob
import rasterio
from sklearn.isotonic import IsotonicRegression
from scipy.spatial import cKDTree
G1=lambda p: sorted(glob.glob(p,recursive=True))[0]
BOX=(29.3,34.,129.3,132.2)
def maps():
    lo_ = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))); si = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    K = np.load(G1("k21/**/loo.npz")); la, lo, z = K["la"], K["lo"], K["z"]; N = K["f"]; mod = K["model"].tolist(); G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[(G.la > BOX[0]) & (G.la < BOX[1]) & (G.lo > BOX[2]) & (G.lo < BOX[3]) & (G.z >= 600)].reset_index(drop=True); L = [np.load(f) for f in sorted(glob.glob("nm/**/nm_*.npz", recursive=True))]; nh = sum(x["nh"] for x in L); assert len(L)==14; hi=[0,1,2]; U = (sum(x["U_fog"].astype(np.float64) for x in L)[:, hi] / nh[:, hi][..., None]); print("OUT v1.1 of 2026: hours by half-year and hour", nh[:, hi].tolist()); d, i = cKDTree(np.c_[G.la, G.lo]).query(np.c_[la, lo]); print("OUT pixels matched", int((d < 1e-4).sum()), "of", len(la), "elevation difference", round(float(abs(G.z.to_numpy()[i] - z).max()), 1)); ok = d < 1e-4; V = np.where(ok, U[:, :, i], np.nan)
    C = np.full((2, 3, len(la)), np.nan)
    for a, f in ((1, "may-oct"), (0, "nov-apr")):
        with rasterio.open(G1(f"v11/**/*_fog_by_hour_{f}.tif")) as src: r, c = rasterio.transform.rowcol(src.transform, lo, la); q = src.read([4, 5, 6])[:, r, c].astype(float); q[q == src.nodata] = np.nan; C[a] = q * 1e-4
    ok &= np.isfinite(C).all((0, 1)) & np.isfinite(V).all((0, 1)); print("OUT usable pixels", int(ok.sum()), "| means %: climatology v1.1", (100 * C[:, :, ok].mean(2)).round(1).tolist(), "v1.1 of 2026", (100 * V[:, :, ok].mean(2)).round(1).tolist(), "new 2026", (100 * N[0][:, :, ok].mean(2)).round(1).tolist())
    xy = np.c_[la * 111.2, lo * 111.32 * np.cos(np.radians(32))]; T = cKDTree(xy[ok]); zi = z[ok]; nb = T.query_ball_point(xy, 7.5); D = lo_(N) - lo_(V)[None]; Do = D[:, :, :, ok]; S = np.full_like(D, np.nan)
    for p, k in enumerate(nb):
        if len(k): k = np.array(k); w = np.exp(-.5 * (((xy[ok][k] - xy[p]) ** 2).sum(1) / 2.5 ** 2 + ((zi[k] - z[p]) / 100) ** 2)); S[:, :, :, p] = Do[:, :, :, k] @ w / max(w.sum(), 1e-9)
    I = si(lo_(C)[None] + S)
    assert ok.mean()>.95 and np.isfinite(I[:,:,:,ok]).all()
    return mod,N[:,1][:,:,ok],I[:,1][:,:,ok],lo[ok],la[ok],C[1][:,ok]

mod,N,I,lo,la,C=maps()
with rio.open(next(Path("rc12").rglob("*_fog_by_hour_may-oct.tif"))) as f:
    r,col=rio.transform.rowcol(f.transform,lo,la)
    RC=f.read([4,5,6])[:,r,col]*1e-4
    assert RC.max()<=1
    idx=np.full(f.shape,-1,dtype=int)
    idx[r,col]=np.arange(len(lo))
    assert (idx>=0).sum()==len(lo)
    trans=f.transform
inv=Transformer.from_crs(32652,4326,always_xy=True)
X=pd.read_csv("docs/kyushu02/patch.csv").query("cam!=1058").copy()
M=pd.read_pickle(G1("r14/**/ten.pkl"))
M=M[M.t0.dt.month.between(5,10)&M.t0.dt.hour.isin([9,12,15])]
names={60:"Yakushima",58:"Aso",59:"Kirishima",101:"Kuju"}
models=["height","v11","rc1","stage19","shift21"]
pairs=[]
for n,name in names.items():
    b=mod.index(n if n!=101 else 0)
    G=geometry(n)
    lon,lat=inv.transform(T.c+100*G.j.values+50,T.f-100*G.i.values-50)
    G["pixel"]=idx[tuple(rio.transform.rowcol(trans,lon,lat))]
    print("DATA",name,len(G),(G.pixel<0).sum())
    G=G[G.pixel>=0]
    for hr in [9,12,15]:
        sel=(X.cam==n)&(X.hour==hr)
        train=X[(X.cam!=n)&(X.hour==hr)]
        w=1/train.groupby("cam").cam.transform("size")
        fit=IsotonicRegression(out_of_bounds="clip").fit(train.h,train.seen,sample_weight=w)
        X.loc[sel,"height"]=fit.predict(X.loc[sel,"h"])
        for label,v in zip(models[1:],[C,RC,N[b],I[b]]):
            means=G.assign(p=v[hr//3-3,G.pixel.values]).groupby("pid").p.mean()
            X.loc[sel,label]=X.loc[sel,"pid"].map(means)
    raw=M[M.cam==n].pivot_table(index="t0",columns="pid",values="seen")
    P=pd.read_csv("docs/kyushu02/pairs.csv")
    for p in P[P.site==name].itertuples():
        y=raw[[p.a,p.b]].dropna()
        days=y.index.normalize().nunique()
        diff=(y[p.a]-y[p.b]).mean()
        if days<30 or abs(diff)<1e-10:continue
        t=X[(X.cam==n)&(X.h==p.h)].pivot(index="hour",columns="pid",values=models)
        rec=dict(site=name,h=p.h,a=p.a,b=p.b,days=days,purity=p.purity,obs=diff)
        for model in models:
            z=(t[model][p.a]-t[model][p.b]).reindex(y.index.hour).to_numpy().mean()
            assert np.isfinite(z)
            rec[model+"_diff"]=z
            rec[model]=.5 if abs(z)<1e-10 else float(z*diff>0)
        pairs.append(rec)
assert np.isfinite(X[models].to_numpy()).all()
X["site"]=X.cam.map(names)
P=pd.DataFrame(pairs)
X.to_csv(out/"patches.csv",index=False)
P.to_csv(out/"rank.csv",index=False)
rows=[]
for limit in (0,.5):
    for site,g in X[X.purity>=limit].groupby("site"):
        p=P[(P.site==site)&(P.purity>=limit)]
        for model in models:
            rows.append(dict(site=site,purity=limit,model=model,patches=g.pid.nunique(),pairs=len(p),
                mae=100*abs(g.seen-g[model]).mean(),rank=p[model].mean()))
R=pd.DataFrame(rows)
print("RESULT",R.to_string(index=False))
R.to_csv(out/"scores.csv",index=False)
