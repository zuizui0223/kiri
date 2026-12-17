"""Fixed-pixel wind reversal test with date-pair and site-pair controls."""
from pathlib import Path
import numpy as np,pandas as pd,json
from rasterio.io import MemoryFile
from scripts.global_visibility import session,get
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata


def terrain(d):
    s=session()
    axis=np.arange(-8,9)*120
    x,y=np.meshgrid(axis,-axis)
    lat=d.lat.to_numpy()[:,None]+y.ravel()/111200
    lon=d.lon.to_numpy()[:,None]+x.ravel()/(111200*np.cos(np.radians(d.lat.to_numpy()[:,None])))
    z=np.full(lat.shape,np.nan,np.float32)
    tiles=np.floor(lat).astype(int)*1000+np.floor(lon).astype(int)
    for code in np.unique(tiles):
        south=int(np.ceil(code/1000))
        west=int(code-1000*south)
        name=f"Copernicus_DSM_COG_30_N{south:02d}_00_W{-west:03d}_00_DEM"
        sel=tiles==code
        if sel.sum()<1:continue
        raw=get(s,f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif").content
        with MemoryFile(raw) as f,f.open() as src:
            a=src.read(1,masked=True).filled(np.nan)
            col,row=(~src.transform)*(lon[sel],lat[sel])
            z[sel]=a[row.astype(int).clip(0,src.height-1),col.astype(int).clip(0,src.width-1)]
    assert np.isfinite(z).all() and z.min()>-100 and z.max()<4000
    return z.reshape(-1,17,17)


files=sorted(Path("data").glob("*.csv.gz"))
assert len(files)==36
d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
d=d[(d.dq==0)&d.mask_value.isin([0,1])].copy()

assert not d.duplicated(["slot","row","col"]).any()
d["pid"]=d.row*10000+d.col
loc=d.drop_duplicates("pid")
z=terrain(loc)
d["elev"]=d.pid.map(pd.Series(z.mean(axis=(1,2)),index=loc.pid))
d["east"]=d.pid.map(pd.Series((z[:,:,16]-z[:,:,0]).mean(axis=1)/1920,index=loc.pid))
d["north"]=d.pid.map(pd.Series((z[:,0,:]-z[:,16,:]).mean(axis=1)/1920,index=loc.pid))
d["u"]=d["10m_u_component_of_wind"]
d["v"]=d["10m_v_component_of_wind"]
d["speed"]=np.hypot(d.u,d.v)
d["rise"]=d.u*d.east+d.v*d.north
d["angle"]=np.degrees(np.arctan2(d.v,d.u))
d["cell"]=d.ilat*10000+d.ilon
low=(d.mask_value==1)&(d.Phaseq==0)&d.Phase.isin([1,2])&(d.HTq==0)&d.HT.between(0,3000)
d["visible"]=low|d.mask_value.eq(0)
d["lowcontext"]=(d.HTq==0)&d.HT.between(0,3000)
Path("out").mkdir(exist_ok=True)


def records(g):
    ans=[]
    for (cell,day),q in g.groupby(["cell","slot"]):
        if q.mask_value.nunique()!=2:continue
        assert q.angle.nunique()==1
        pos=q[q.mask_value==1]
        neg=q[q.mask_value==0]
        i,j=np.where(np.abs(pos.elev.to_numpy()[:,None]-neg.elev.to_numpy())<=100)
        if not len(i):continue
        x,y=pos.iloc[i],neg.iloc[j]
        a,b=x.pid.to_numpy(),y.pid.to_numpy()
        ans.append(pd.DataFrame(dict(pair=np.minimum(a,b)*100000000+np.maximum(a,b),cell=cell,slot=day,
            box=int(q.box.iloc[0]),side=a<b,angle=q.angle.iloc[0],speed=q.speed.iloc[0],
            gap=np.abs(x.elev.to_numpy()-y.elev.to_numpy()),adv=x.rise.to_numpy()-y.rise.to_numpy(),
            low=x.visible.to_numpy(),shared=y.lowcontext.to_numpy())))
    f=pd.concat(ans,ignore_index=True)
    assert not f.duplicated(["pair","slot"]).any()
    f=f[f.pair.duplicated(keep=False)]
    t=f.merge(f[["pair","slot","side","angle","speed","adv","low","shared"]],on="pair",suffixes=("","2"))
    t=t[t.slot<t.slot2].copy()
    t["turn"]=abs((t.angle-t.angle2+180)%360-180)
    t["flip"]=t.side!=t.side2
    t["days"]=t.slot*100000000+t.slot2
    t["minspeed"]=np.minimum(t.speed,t.speed2)
    return t

def summ(t,cut=135):
    t=t[(t.turn>=cut)|(t.turn<=180-cut)].copy()
    t["rev"]=t.turn>=cut
    t["predflip"]=(t.adv*t.adv2>0)==t.flip
    t["bothup"]=(t.adv>0)&(t.adv2>0)
    daily=t.groupby(["rev","days","slot","slot2","cell"]).flip.mean().groupby(level=[0,1,2,3]).mean().reset_index()
    r={}
    for k,g in t.groupby("rev"):
        a=daily[daily.rev==k]
        u=g[g.predflip&(g.adv.abs()>1e-6)&(g.adv2.abs()>1e-6)]
        r["reverse" if k else "same"]=[len(g),g.pair.nunique(),g.cell.nunique(),len(a),float(g.flip.mean()),float(a.flip.mean()),len(u),float(u.bothup.mean()) if len(u) else None]
    if len(r)<2:return r
    def delta(g):
        return g.loc[g.rev,"flip"].mean()-g.loc[~g.rev,"flip"].mean()
    dates=np.union1d(daily.slot,daily.slot2)
    jack=np.array([delta(daily[(daily.slot!=i)&(daily.slot2!=i)]) for i in dates])
    if np.isfinite(jack).all():
        se=jack.std()*np.sqrt(len(jack)-1)
        r["date"]=[len(dates),float(delta(daily)),float(delta(daily)-1.96*se),float(delta(daily)+1.96*se)]
    common=t.groupby(["pair","rev"]).flip.mean().unstack().dropna()
    if len(common):r["common"]=[len(common),*common.mean().tolist()]
    return r

t=records(d[d.speed>=1])
t.to_csv("out/repeats.csv.gz",index=False)
a=t[t.low&t.low2]
b=a[(a.gap<=50)&(a.minspeed>=2)]
results={}
for key,g,cut in [("main",b,135),("near",b[b.gap<=10],135),("wide",a[a.minspeed>=2],135),
                  ("strict",b,150),("light",a[a.gap<=50],135),("shared",b[b.shared&b.shared2],135),
                  ("all",t[(t.gap<=50)&(t.minspeed>=2)],135),
                  ("south",b[b.box<2],135),("north",b[b.box>=2],135)]:
    r=summ(g,cut)
    results[key]=r
    print("RESULT",key,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
Path("out/results.json").write_text(json.dumps(results,indent=2))
