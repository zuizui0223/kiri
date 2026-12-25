"""Paired V1 vs expanded-duration audit. No publication or parameter search."""
import glob, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window
import slope_japan as sj
import slope_v1 as sv
import hima500 as hm
import fine_japan as fj
import fine100 as f

OUT = Path("audit"); OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261225)

def corr(a, b):
    if len(a) < 300 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])

def compare500():
    q = np.load("p/px.npz")
    z = np.zeros((sj.NR, sj.NC), np.float32)
    z[q["i"], q["j"]] = q["z"]
    old, n0 = sv.load("st0/**/s_*.npz", q)
    new, n1 = sv.load("st/**/s_*.npz", q)
    assert n1 > n0 > 0
    assert len(glob.glob("st/**/s_*.npz", recursive=True)) == sj.NCH
    S = np.zeros_like(z); C = np.zeros_like(z)
    files = glob.glob("s2o/**/s2_*.npz", recursive=True)
    assert files
    for path in files:
        with np.load(path) as a:
            S += a["s"]; C += a["c"]
    S = np.where(C > 0, S / np.maximum(C, 1), np.nan)
    rows = []
    for i in range(0, sj.NR, 200):
        for j in range(0, sj.NC, 200):
            s = np.s_[i:i+200, j:j+200]; zz = z[s]
            for metric, vals in (
                ("sentinel2", [old["t1030_son"][s], new["t1030_son"][s], S[s]]),
                ("split_half", [old["halfA"][s], old["halfB"][s], new["halfA"][s], new["halfB"][s]]),
                ("sat8_sat9", [new["h8"][s], new["h9"][s]]),
            ):
                m = (zz >= 200) & np.logical_and.reduce([np.isfinite(a) for a in vals])
                if m.sum() < 400: continue
                if sum((m & (np.floor(zz/100) == b)).sum() >= 15 for b in np.unique(np.floor(zz[m]/100))) < 2: continue
                r = [hm.resid(a, zz, m)[0][m] for a in vals]
                if metric == "sentinel2": a, b = corr(r[0], r[2]), corr(r[1], r[2])
                elif metric == "split_half": a, b = corr(r[0], r[1]), corr(r[2], r[3])
                else: a, b = np.nan, corr(*r)
                rows.append(dict(metric=metric, lat=int(sj.N-1-i/200), lon=int(sj.W+j/200), n=int(m.sum()), old=a, new=b))
    d = pd.DataFrame(rows)
    d.to_csv(OUT/"paired_500m_cells.csv", index=False)
    summary = {}
    for k in ("sentinel2", "split_half"):
        x = d[d.metric==k].dropna(subset=["old","new"])
        assert len(x) >= 60, (k,len(x))
        delta = (x.new-x.old).to_numpy()
        bs = delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
        lo,hi = np.quantile(bs,[.025,.975])
        # sensitivity: coarse 2-degree spatial blocks, each block resampled as a unit
        groups = x.assign(di=delta, bi=x.lat//2, bj=x.lon//2).groupby(["bi","bj"]).di.agg(["sum","count"])
        idx = rng.integers(0,len(groups),(10000,len(groups)))
        bblock = groups["sum"].to_numpy()[idx].sum(1)/groups["count"].to_numpy()[idx].sum(1)
        summary[k] = dict(cells=len(x), old=x.old.mean(), new=x.new.mean(), delta=delta.mean(), lo=lo, hi=hi,
                          block_lo=np.quantile(bblock,.025), block_hi=np.quantile(bblock,.975), improved=int((delta>0).sum()))
    a = d[d.metric=="sat8_sat9"].new.dropna()
    summary["sat8_sat9"] = dict(cells=len(a), median=a.median())
    summary["observations"] = dict(old=n0,new=n1)
    summary["adopt_500m"] = bool(summary["sentinel2"]["delta"]>0 and summary["sentinel2"]["lo"]>=-.005)
    (OUT/"summary500.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

def read_to(path, band, key, scale=1e-4):
    H,W,tr=f.grid(key); a=np.full((H,W),np.nan,np.float32)
    with rio.open(path) as src:
        b=list(src.descriptions).index(band)+1 if isinstance(band,str) else band
        reproject(rio.band(src,b),a,dst_transform=tr,dst_crs="EPSG:4326",src_nodata=src.nodata,dst_nodata=np.nan,resampling=Resampling.nearest if scale==1 else Resampling.bilinear)
    return a*scale

def tiles100():
    # Same trained 100-m model, same terrain and Sentinel-2; only change 500-m input.
    # Recompute just the 0.5-degree tiles intersecting the four fully held-out mountains.
    with np.load("p/px.npz") as q:
        data={k:q[k] for k in q.files}
    la=np.floor(sj.latc(data["i"])*2)/2
    lo=np.floor(sj.lonc(data["j"])*2)/2
    m=np.zeros(len(la),bool)
    for _,w,s,e,n in fj.NEW.values():
        m |= (la<n)&(la+.5>s)&(lo<e)&(lo+.5>w)
    np.savez_compressed("p/px.npz",**{k:v[m] for k,v in data.items()})
    fj.HMF=lambda: str(next(Path("newmap").rglob("kiri_slope_cloud_v0_japan_500m.tif")))
    fj.tiles(0,1)

def compare100():
    old500=next(Path("oldmap").rglob("kiri_slope_cloud_v0_japan_500m.tif"))
    new500=next(Path("newmap").rglob("kiri_slope_cloud_v0_japan_500m.tif"))
    old100=next(Path("oldfine").rglob("kiri_slope_cloud_v1_japan_100m.tif"))
    qual=next(Path("oldfine").rglob("kiri_slope_cloud_v1_quality_100m.tif"))
    tiles=sorted(Path("t").glob("t_*.npz")); assert tiles
    rows=[]
    for key,(nm,w,s,e,n) in fj.NEW.items():
        H,W,tr=f.grid(key); pred=np.full((H,W),np.nan,np.float32); qnew=np.zeros((H,W),np.float32); z=np.zeros((H,W),np.float32)
        for path in tiles:
            with np.load(path) as t:
                a,o=float(t["a"]),float(t["lo"]); gt=from_origin(o,a+.5,.001,.001)
                for data,dest in [(t["o"][0],pred),(t["o"][3],qnew),(t["z"],z)]:
                    tmp=np.full((H,W),np.nan,np.float32)
                    reproject(data.astype(np.float32),tmp,src_transform=gt,src_crs="EPSG:4326",dst_transform=tr,dst_crs="EPSG:4326",src_nodata=np.nan,dst_nodata=np.nan,resampling=Resampling.nearest)
                    dest[np.isfinite(tmp)]=tmp[np.isfinite(tmp)]
        q=np.load(glob.glob(f"f/**/f_{key}.npz",recursive=True)[0])
        p0=read_to(old500,"warm_1030",key); p1=read_to(new500,"warm_1030",key)
        a0=read_to(old100,"warm_1030",key); q0=read_to(qual,1,key,1)
        m=(q0==1)&(qnew==1)&(q["ls_clr"]<.08)&(q["s2_clr"]<.08)&(z>100)&np.isfinite(a0+pred+p0+p1+q["ls"]+q["ls_a"]+q["ls_b"])
        for metric,func in [("local_2.5km",f.box),("within_500m",f.cell)]:
            a=[x-func(x,m) for x in (p0,p1,a0,pred,q["ls"])]
            k=m&np.logical_and.reduce([np.isfinite(x) for x in a])
            r=[corr(x[k],a[-1][k]) for x in a[:-1]]
            rows.append(dict(mountain=key,metric=metric,n=int(k.sum()),v1_500=r[0],v11_500=r[1],v1_100=r[2],v11_100=r[3]))
    d=pd.DataFrame(rows); assert len(d)==8 and d.v11_100.notna().all()
    d.to_csv(OUT/"paired_landsat_mountains.csv",index=False)
    result={}
    for metric,x in d.groupby("metric"):
        v=(x.v11_100-x.v1_100).to_numpy(); b=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
        result[metric]=dict(n_mountains=len(x),v1_500=x.v1_500.mean(),v11_500=x.v11_500.mean(),v1_100=x.v1_100.mean(),v11_100=x.v11_100.mean(),delta_100=v.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),improved_mountains=int((v>0).sum()))
    result["adopt_100m_candidate"]=bool(result["local_2.5km"]["delta_100"]>=0)
    (OUT/"summary100.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    import sys
    {"500":compare500,"tiles":tiles100,"100":compare100}[sys.argv[1]]()
