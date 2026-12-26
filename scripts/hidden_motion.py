import numpy as np,pandas as pd,glob
from pathlib import Path
from scipy.fft import rfft2,irfft2
def classify(a, hi, hod, mon, sel):
    """0 no low cloud, 1 low cloud, 2 hidden by high cloud, 3 snow surface, 255 unknown; clear-sky reference from the selected times only."""
    y = np.full(a.shape, 255, np.uint8); ar = np.arange(a.shape[1])
    for h in np.unique(hod):
        for m in range(1, 13):
            w = sel & (hod == h) & np.isin(mon, [(m - 2) % 12 + 1, m, m % 12 + 1]); u = np.flatnonzero(sel & (hod == h) & (mon == m))
            if w.sum() < 25 or not len(u): continue
            b = a[w]; b[b == 253] = 255; b.sort(0); n = (b < 255).sum(0); clr = b[np.floor(.12 * np.maximum(n - 1, 0)).astype(int), ar].astype(np.int16); bad = (n < 25) | (clr > 50)
            for i in u: x = a[i]; y[i] = np.where((x == 255) | bad, 255, np.where(hi[i], 2, np.where(x == 253, 3, (x > clr + 16) & (x > 30))))
    return y



loc=pd.read_csv("input/grid.csv")
b=[];h=[];dates=[]
files=sorted(glob.glob("input/sat_*.npz"))
assert len(files)==12
for f in files:
    with np.load(f) as x:
        assert np.array_equal(x["station"],loc.station.to_numpy(str))
        b.append(x["a"]);h.append(x["h"]);dates.extend(x["t"])
times=pd.to_datetime(dates,utc=True)
y=classify(np.vstack(b),np.vstack(h).astype(bool),np.asarray(times.hour),np.asarray((times+pd.Timedelta(hours=9)).month),np.ones(len(times),bool))

idx={t.tz_localize(None):k for k,t in enumerate(times)}
assert len(idx)==len(times)
pos=loc.set_index("station")
ev=pd.read_csv("weather/events.csv.gz",dtype={"panel":str},parse_dates=["utc"])
ev=ev.join(pos[["i","j"]],on="station")
assert not ev.i.isna().any()
ev["static"]=np.nan
ev["flow"]=np.nan
ev["moving"]=False
ev["truth"]=np.nan
# Masked Pearson correlation of binary low-cloud fields at candidate translations.
def match(a,b,coslat):
    def encode(x):
        return rfft2(np.stack([x>=0,x==1]).astype(float),s=(144,144))
    A,B=encode(a),encode(b)
    z=irfft2(A[[0,1,0,1]].conj()*B[[0,0,1,1]])
    shift=np.arange(-30,31)
    n,u,v,uv=np.rint(z[:,shift[:,None],shift])
    r=(n*uv-u*v)/np.sqrt(np.maximum(1,u*v*(n-u)*(n-v)))
    km=3.33*np.hypot(shift[:,None],shift*coslat)
    valid=(n>=max(150,n.max()*.4))&(np.minimum.reduce([u,v,n-u,n-v])>=25)&(km<=90)
    s=np.where(valid,r,-2)
    i,j=np.unravel_index(s.argmax(),s.shape)
    if s[i,j]<.3 or s[i,j]<s[30,30]+.05:return None
    return int(i-30),int(j-30),s[i,j],km[i,j]
rng=np.random.default_rng(42)
sample=rng.integers(2,size=(69,69))
assert match(sample,np.roll(sample,(4,-3),axis=(0,1)),.8)[:2]==(4,-3)
tracks=[]
for area,d in ev.groupby("area"):
    cy,cx=int(d.i.mean()),int(d.j.mean())
    mask=loc.i.between(cy-34,cy+34)&loc.j.between(cx-34,cx+34)
    take=np.flatnonzero(mask)
    yi=loc.i.values[take]-cy+34
    xj=loc.j.values[take]-cx+34
    coslat=np.cos(np.deg2rad(46-cy*.03))
    def image(t,art):
        if t not in idx:return None
        codes=y[idx[t],take]
        ok=codes<2
        if art:
            twin=t.replace(year=4049-t.year)
            if twin not in idx:return None
            ok &= y[idx[twin],take]<2
        a=np.full((69,69),-1,np.int8)
        a[yi[ok],xj[ok]]=codes[ok]
        return a
    for (t,panel),g in d.groupby(["utc","panel"]):
        art=panel!="landsat"
        if art:
            target=y[idx[t],pos.index.get_indexer(g.station)]
            assert (target<2).all()
            ev.loc[g.index,"truth"]=target
        if t.hour not in (1,3):continue
        before,after=(150,90) if t.hour==1 else (90,180)
        a=image(t-pd.Timedelta(minutes=before),art)
        b=image(t+pd.Timedelta(minutes=after),art)
        if a is None or b is None:continue
        f=before/(before+after)
        i,j=g.i.to_numpy()-cy+34,g.j.to_numpy()-cx+34
        def interpolate(di,dj):
            ai,aj=i-round(di*f),j-round(dj*f)
            bi,bj=ai+di,aj+dj
            inside=(np.minimum.reduce([ai,aj,bi,bj])>=0)&(np.maximum.reduce([ai,aj,bi,bj])<69)
            l=a[ai.clip(0,68),aj.clip(0,68)]
            r=b[bi.clip(0,68),bj.clip(0,68)]
            return np.where(inside&(l>=0)&(r>=0),l*(1-f)+r*f,np.nan)
        still=interpolate(0,0)
        ev.loc[g.index,"static"]=still
        m=match(a,b,coslat)
        if m is None:continue
        di,dj,r,km=m
        flow=interpolate(di,dj)
        ev.loc[g.index,"flow"]=flow
        ev.loc[g.index,"moving"]=np.isfinite(flow)
        tracks.append([area,t,panel,di,dj,r,km,km*1000/((before+after)*60),np.isfinite(flow).sum()])
    print(area,len(tracks),flush=True)
ev["hybrid"]=ev.flow.fillna(ev.static)
ev["common_flow"]=ev.flow.where(ev.static.notna())
ev["common_static"]=ev.static.where(ev.flow.notna())
out=Path("tracking");out.mkdir(exist_ok=True)
pd.DataFrame(tracks,columns="area utc panel dy dx r km speed_m_s supported".split()).to_csv(out/"tracks.csv",index=False)
ev.to_csv(out/"events.csv.gz",index=False)
print(ev.groupby("panel")[["flow","static","hybrid","common_flow"]].count())
