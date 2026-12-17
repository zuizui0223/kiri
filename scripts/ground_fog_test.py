"""Prepare multiscale and independent satellite history inputs for cell-centered low liquid detections."""
from pathlib import Path
import numpy as np,pandas as pd,json
from rasterio.io import MemoryFile
from scripts.global_visibility import session,get

s=session()

def terrain(d):
    axis=np.arange(-8,9)*120
    x,y=np.meshgrid(axis,-axis)
    lat=d.lat.to_numpy()[:,None]+y.ravel()/111200
    lon=d.lon.to_numpy()[:,None]+x.ravel()/(111200*np.cos(np.radians(d.lat.to_numpy()[:,None])))
    return sample(lat,lon).reshape(-1,17,17)

cache={}
def sample(lat,lon):
    z=np.full(lat.shape,np.nan,np.float32)
    tiles=np.floor(lat).astype(int)*1000+np.floor(lon).astype(int)
    for code in np.unique(tiles):
        south=int(np.ceil(code/1000))
        west=int(code-1000*south)
        name=f"Copernicus_DSM_COG_30_N{south:02d}_00_W{-west:03d}_00_DEM"
        sel=tiles==code
        if sel.sum()<1:continue
        if code not in cache:
            raw=get(s,f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif").content
            with MemoryFile(raw) as f,f.open() as src:
                cache[code]=(src.read(1,masked=True).filled(np.nan),~src.transform)
        a,inv=cache[code]
        col,row=inv*(lon[sel],lat[sel])
        z[sel]=a[row.astype(int).clip(0,a.shape[0]-1),col.astype(int).clip(0,a.shape[1]-1)]
    assert np.isfinite(z).all() and z.min()>-100 and z.max()<4000
    return z




from scripts import ground_core as mci
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.preprocessing import StandardScaler
out=Path("out")
out.mkdir(exist_ok=True)
read=lambda p:pd.read_csv(p,dtype={"STATION":str},parse_dates=["slot"])
obs=pd.concat([read(f"obs/{y}.csv.gz") for y in (2023,2024)],ignore_index=True)
obs["year"]=obs.slot.dt.year
obs["hour"]=obs.slot.dt.hour
obs=obs[obs.hour.isin([9,12,18])].copy()
obs["lowvis"]=np.where(obs.visibility_m.notna(),(obs.visibility_m<1000).astype(float),np.nan)
d=obs.groupby(["STATION","year"],as_index=False).agg(lat=("LATITUDE","median"),lon=("LONGITUDE","median"),z=("ELEVATION","median"),box=("sampling_stratum","first"))
d=d[d.z.between(0,3500)].reset_index(drop=True)
d["dem"]=sample(d.lat.values,d.lon.values)
sites=pd.read_csv("features/sites.csv.gz")
features=np.load("features/inputs.npz")
assert np.array_equal(features["pid"],sites.pid)
im=features["img"]
dist,i=cKDTree(sites[["lat","lon"]].values*[111.2,86]).query(d[["lat","lon"]].values*[111.2,86])
d["dist"]=dist
d["pid"]=sites.pid.values[i]
d["sat"]=im[i,5,0,0]
d["satdiff"]=im[i,5,0,0]-im[i,7,0,0]
d["local"]=d.dem-sites.elev.values[i]
for k in range(4):
    d[f"rel{k}"]=d.dem-sites.elev.values[i]-im[i,k].mean(axis=(1,2))
    d[f"sd{k}"]=im[i,k].std(axis=(1,2))
d=d[(d.dist<=4)&(sites.box.values[i]==d.box.values)].reset_index(drop=True)
pred=[]
for year in [2023,2024]:
    for box in range(4):
        file=f"{year}_{box}.csv.gz"
        q=pd.read_csv("cnn/"+file)[["pid","full","no_sat","local"]].rename(columns={"local":"cnn_local"})
        q=q.merge(pd.read_csv("linear/"+file)[["pid","linear","linear_no_sat"]],on="pid")
        q["year"]=year
        pred.append(q)
d=d.merge(pd.concat(pred),on=["pid","year"],validate="many_to_one")
print("SITES",len(d),d.STATION.nunique(),d.dist.max(),abs(d.z-d.dem).median(),flush=True)
ids,w=mci.bilinear_corners(d.lon.values,d.lat.values)
with np.load(sorted(Path("profiles").glob("*.npz"))[0]) as ref:
    inside=np.isin(ids,ref["ids"])
    ok=np.all(inside|(w<1e-10),axis=0)
    print("EXCLUDED",d.loc[~ok,["STATION","year","lat","lon"]].to_dict("records"),flush=True)
    d=d[ok].reset_index(drop=True)
    ids=np.where(inside[:,ok],ids[:,ok],ref["ids"][0])
    w=w[:,ok]
def score(f,z):
    rows=np.searchsorted(f["ids"],ids)
    assert np.array_equal(f["ids"][rows],ids)
    h=f["h"][:,rows.ravel()]
    c=f["c"][:,rows.ravel()]
    lo=np.floor(z/50)*50
    low,below,_=mci.profile_at(h,c,np.tile(lo,4))
    high=mci.profile_at(h,c,np.tile(lo+50,4))[0]
    v=low.reshape(ids.shape)+(high-low).reshape(ids.shape)*(z-lo)/50
    return (v*w).sum(axis=0),(below.reshape(ids.shape)*w).sum(axis=0)
rows=[]
paths=sorted(Path("profiles").glob("*.npz"))
assert len(paths)==192,len(paths)
for path in paths:
    t=pd.to_datetime(path.stem,format="%Y%m%d%H",utc=True)
    with np.load(path) as f:
        part=d.copy()
        part["mci"],part["below"]=score(f,d.dem.values)
        part["height"]=score(f,d.z.values)[0]
    part["slot"]=t
    rows.append(part[part.year==t.year])
raw=pd.concat(rows).merge(obs[["STATION","slot","hour","fog","lowvis"]],on=["STATION","slot"],validate="one_to_one").dropna(subset=["mci","height"])
assert raw.mci.between(-.001,1.001).all()
raw["season"]=np.cos((raw.slot.dt.month-7)*np.pi/6)
raw["h9"]=(raw.hour==9).astype(int)
raw["h18"]=(raw.hour==18).astype(int)
raw["root"]=np.sqrt(raw.mci.clip(lower=0))
raw["cnnscore"]=(raw.mci+raw.full/100).clip(0,1)
raw["linscore"]=(raw.mci+raw.linear/100).clip(0,1)
raw.to_csv(out/"aligned.csv.gz",index=False)

terrain_cols=["rel0","rel1","rel2","rel3","sd0","sd1","sd2","sd3"]
sat=["sat","satdiff"]
base=["mci","root","season","h9","h18"]
models={"mci_only":[],"base":[],"terrain":terrain_cols,"satellite":sat,"joint":terrain_cols+sat,"cnn":["full"],"ridge":["linear"],"joint_no_MCI":terrain_cols+sat}
def train(label):
    q=raw.dropna(subset=[label]).copy()
    q["y"]=q[label]
    for year in [2023,2024]:
        for box in range(4):
            tr=q[(q.year!=year)&(q.box!=box)]
            te=q[(q.year==year)&(q.box==box)]
            assert not set(tr.STATION)&set(te.STATION)
            for m,extra in models.items():
                cols=(base[:2] if m=="mci_only" else base[2:] if m=="joint_no_MCI" else base)+extra
                sc=StandardScaler().fit(tr[cols])
                fit=LogisticRegression(C=.05,max_iter=500).fit(sc.transform(tr[cols]),tr.y)
                q.loc[te.index,m]=fit.predict_proba(sc.transform(te[cols]))[:,1]
    return q
def summarize(q):
    r={"counts":[len(q),int(q.y.sum()),q.STATION.nunique(),int(q.groupby("STATION").y.sum().gt(0).sum()),float(q.below.mean())]}
    t=q.groupby(["STATION","year","box"])[["y","mci","height","cnnscore","linscore"]+list(models)].mean().reset_index()
    r["siteyears"]=len(t)
    for m in ["mci","height","cnnscore","linscore"]+list(models):
        auc=roc_auc_score(q.y,q[m]) if q.y.nunique()>1 else None
        ap=average_precision_score(q.y,q[m]) if q.y.sum()>0 else None
        rho=spearmanr(t.y,t[m]).statistic if t.y.nunique()>1 and t[m].nunique()>1 else None
        r[m]=[auc,ap,rho]
        if m in models:
            r[m]+=[float(((q.y-q[m])**2).mean()),float(abs(t.y-t[m]).mean()*100)]
            delta=100*(abs(t.y-t.base)-abs(t.y-t[m]))
            win=delta.groupby([t.year,t.box]).mean()
            g=delta.groupby(t.STATION).agg(["sum","size"])
            ix=np.random.default_rng(302).integers(len(g),size=(5000,len(g)))
            bs=g["sum"].values[ix].sum(1)/g["size"].values[ix].sum(1)
            r[m]+=[float(delta.mean()),*np.quantile(bs,[.025,.975]).tolist(),int((win>0).sum()),len(win)]
    return r
results={}
q=train("fog")
q.to_csv(out/"probabilities.csv.gz",index=False)
print("UNLABELLED",set(d.STATION)-set(q.STATION))
def diagnostics(q):
    t=q.groupby(["STATION","year","box"])[["y","mci"]+list(models)].mean().reset_index()
    r={}
    for b,m in [("base","terrain"),("base","joint"),("terrain","joint"),("mci_only","joint")]:
        delta=100*(abs(t.y-t[b])-abs(t.y-t[m]))
        u=delta.groupby(t.STATION).mean()
        bs=np.random.default_rng(920).choice(u.values,(10000,len(u))).mean(1)
        omit=[delta[t.box!=k].mean() for k in range(4)]
        r[b+"_"+m]=[u.mean(),*np.quantile(bs,[.025,.975]),int((u>0).sum()),float(u.max()),float(u.drop(u.idxmax()).mean()),*omit]
    long=obs.dropna(subset=["fog"]).groupby(["STATION","year","hour"]).fog.agg(["mean","size"]).reset_index()
    broad=q.groupby(["STATION","year","hour"]).size().reset_index(name="n").merge(long,on=["STATION","year","hour"])
    broad["pos"]=broad["mean"]*broad.n
    agg=broad.groupby(["STATION","year"])[["pos","n"]].sum()
    joined=t.merge((agg.pos/agg.n).rename("long"),on=["STATION","year"])
    r["calendar"]={m:[100*abs(joined.long-joined[m]).mean(),spearmanr(joined.long,joined[m]).statistic] for m in ["mci_only","base","terrain","satellite","joint"]}
    r["long_n"]=int(broad["size"].sum())
    return r
results["diagnostics"]=diagnostics(q)
print("RESULT","diagnostics",json.dumps(results["diagnostics"],separators=(",",":")),flush=True)
for key,x in [("main",q),("vis",train("lowvis")),("am9",q[q.hour==9]),("am12",q[q.hour==12]),("pm18",q[q.hour==18]),("high",q[q.z>=500]),("y23",q[q.year==2023]),("y24",q[q.year==2024]),("aligned",q[abs(q.z-q.dem)<=30])]:
    if len(x)<10:continue
    r=summarize(x)
    results[key]=r
    print("RESULT",key,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
(out/"results.json").write_text(json.dumps(results,indent=2))
