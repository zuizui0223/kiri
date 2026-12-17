"""Out-of-box, out-of-date prediction of visible low-liquid detections."""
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


files=sorted(Path("data").glob("*.csv.gz"))
assert len(files)==72
d=pd.concat([pd.read_csv(p,usecols=lambda c: "scan" not in c.lower()) for p in files],ignore_index=True)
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


from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr
d["y"]=low.astype(int)
d["panel"]=d.slot.mod(100).isin([3,21,27]).astype(int)
assert (d.groupby("panel").slot.nunique()==36).all()
d["dew"]=d["2m_temperature"]-d["2m_dewpoint_temperature"]
d["rel"]=d.elev-d.cell.map(loc.assign(cell=loc.ilat*10000+loc.ilon,elev=z.mean(axis=(1,2))).groupby("cell").elev.mean())
# Use actual wind vectors. Reuse identical patches across both date panels.
d=d.reset_index(drop=True)
for box,q in d.groupby("box"):
    lat,lon=q.lat.values,q.lon.values
    dx=1/(111200*np.cos(np.radians(lat)))
    u,v=(q.u/q.speed.clip(lower=.001)).values,(q.v/q.speed.clip(lower=.001)).values
    base=q.elev.values.copy()
    for km in [1,2,3,5,7,10]:
        h=np.mean([sample(lat+(-km*1000*v+j)/111200,lon+(-km*1000*u+i)*dx)
                   for i,j in [(0,0),(450,0),(-450,0),(0,450),(0,-450)]],axis=0)
        base=np.minimum(base,h)
    d.loc[q.index,"up"]=np.where(q.speed>=2,q.elev.values-base,0.)
    print("TERRAIN",box,len(q),flush=True)
d["windy"]=(d.speed>=2).astype(int)
cols=["low_cloud_cover","total_cloud_cover","2m_temperature","dew","u","v","speed","windy","elev","rel","up"]
X=d[cols].to_numpy(np.float32)
assert np.isfinite(X).all()
Y=d.y.to_numpy()
models=["logit","base","wind"]
res={}
def evaluate(t):
    keys=["cell","pid"]
    s=t.groupby(keys)[["y"]+models].mean()
    s["n"]=t.groupby(keys).size()
    s["height"]=t.groupby(keys).elev.first()
    s=s[s.n>=30].copy()
    center=s-s.groupby(level=0).transform("mean")
    # Restrict the matched contrast to the same full calendar at both sites.
    counts=[]
    for cell,g in s[s.n==36].groupby(level=0):
        z=g.height.to_numpy()
        i,j=np.where(np.triu(abs(z[:,None]-z)<=50,1))
        vals=g[["y"]+models].to_numpy()
        delta=vals[i]-vals[j]
        delta=delta[abs(delta[:,0])>1e-8]
        if len(delta):counts.append([len(delta),*(.5+.5*np.sign(delta[:,1:]*delta[:,0,None])).mean(axis=0)])
    a=np.array(counts)
    r=dict(n=len(s),cells=len(a),unequal_pairs=int(a[:,0].sum()) if len(a) else 0,frequency=s.y.mean())
    for j,m in enumerate(models):
        r[m]=dict(mae=(s[m]-s.y).abs().mean(),rho=spearmanr(s[m],s.y).statistic,
            local_mae=(center[m]-center.y).abs().mean(),local_rho=spearmanr(center[m],center.y).statistic,
            rank=a[:,j+1].mean() if len(a) else None,brier=((t[m]-t.y)**2).mean())
    return r,s
for panel in [1,0]:
    for box in range(4):
        test=(d.box.eq(box)&d.panel.eq(panel)).values
        train=np.flatnonzero((d.box.ne(box)&d.panel.ne(panel)).values)
        idx=np.random.default_rng(401+box+10*panel).choice(train,90000,replace=False)
        norm=StandardScaler().fit(X[idx])
        a,b=norm.transform(X[idx]),norm.transform(X[test])
        t=d.loc[test,["cell","pid","slot","elev","y","visible"]].copy()
        t["logit"]=LogisticRegression(max_iter=200).fit(a,Y[idx]).predict_proba(b)[:,1]
        for model in ["wind","base"]:
            if model=="base":
                a[:,-1]=0
                b[:,-1]=0
            preds=[]
            for seed in [32,79]:
                clf=MLPClassifier(hidden_layer_sizes=(32,16),max_iter=16,batch_size=512,random_state=seed,tol=0,n_iter_no_change=20)
                clf.fit(a,Y[idx])
                preds.append(clf.predict_proba(b)[:,1])
            t[model]=np.mean(preds,axis=0)
        k=f"p{panel}b{box}"
        r,s=evaluate(t)
        s.to_csv(f"out/{k}.csv.gz")
        t.to_csv(f"out/{k}_daily.csv.gz",index=False)
        res[k]=r
        print("RESULT",k,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
Path("out/results.json").write_text(json.dumps(res,indent=2))
