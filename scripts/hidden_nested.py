"""Himawari P2 hidden-low pilot. No refit of the released product."""
import numpy as np,pandas as pd,glob
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,average_precision_score
from scipy.stats import spearmanr
import rasterio
out=Path("out");out.mkdir(exist_ok=True)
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
a=pd.DataFrame(y,index=times,columns=loc.station).rename_axis("utc").reset_index().melt("utc",var_name="station",value_name="code")
a.utc=a.utc.dt.tz_localize(None).astype("datetime64[ns]")
files=sorted(glob.glob("input/era_*.csv.gz"));assert len(files)==24,len(files)
f=pd.concat([pd.read_csv(x,parse_dates=["utc"]) for x in files],ignore_index=True)
assert not f.duplicated(["station","utc"]).any()
a=a.merge(f,on=["station","utc"],validate="1:1").merge(loc[["station","area","panel","elev","lat","lon","km","ground"]],on="station",validate="m:1")
a=a[a.code<3].copy()
a["yr"]=a.utc.dt.year
a["month"]=a.utc.dt.month
a["hour"]=a.utc.dt.hour
a["hidden"]=(a.code==2).astype(int)
a["baseline"]=(a.code==1).astype(float)
a["fold"]=a.area.map({k:i%5 for i,k in enumerate(sorted(a.area.unique()))})
a["slot"]=a.utc.dt.strftime("%m%d%H%M")
# Paired negative control: use counterpart year's actual upper cloud as a mask on visible slope pixels.
a["other"]=4049-a.yr
slope=a[a.panel=="slope"].copy()
slope=slope.merge(slope[["station","yr","slot","hidden"]].rename(columns={"yr":"other","hidden":"fake"}),on=["station","other","slot"],how="left",validate="1:1")
assert slope.fake.eq(1).any() and slope.fake.eq(0).any()
core=["elev","hour","month","speed"]
vertical=["under","near","lower","middle","above","upper"]
groups={"profile":vertical+["water_"+k for k in vertical],"base":["cb","contact","base_grid","no_base","zerr"],"terrain":["rise","barrier"]}
allcols=core+sum(groups.values(),[])
variants={"tree":allcols,**{"omit_"+k:[f for f in allcols if f not in v] for k,v in groups.items()}}
def fit(train,cols,target):
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=45,l2_regularization=4,early_stopping=False,random_state=1226).fit(train[cols],train[target])

from itertools import combinations_with_replacement
def features(d,mask,label):
    c=d[~d.no_base].groupby("station").cb.quantile([.1,.9]).unstack()
    q=d.groupby(["area","fold","station"]).agg(elev=("elev","first"),shelter=("barrier","mean"),rise=("rise","mean"),occ=(mask,"mean")).reset_index()
    q["span"]=q.station.map(c[.9]-c[.1])
    r=q.groupby(["area","fold"]).agg(base=("span","median"),relief=("elev",lambda x:x.max()-x.min()),wind=("shelter","std"),lift=("rise","std"),cover=("occ","mean")).reset_index()
    r["wind"]=np.hypot(r.wind,r.lift)
    assert len(r)==16 and not r.isna().any().any()
    return r.assign(panel=label)
control=slope[(slope.hidden==0)&slope.fake.notna()]
pd.concat([features(slope[slope.hour==1],"hidden","landsat")]+[features(t,"fake",str(y)) for y,t in control.groupby("yr")]).to_csv(out/"features.csv",index=False)
frames=[]
for i,j in combinations_with_replacement(sorted(slope.fold.unique()),2):
    held=slope.fold.isin([i,j])
    # For each outer group, predictions for training mountains exclude both groups.
    for yr in [2024,2025]:
        train=slope[(slope.yr!=yr)&(~held)&(slope.hidden==0)]
        test=slope[(slope.yr==yr)&held&((slope.hour==1)|((slope.hidden==0)&slope.fake.notna()))].copy()
        assert set(train.area).isdisjoint(test.area)
        model=fit(train,allcols,"baseline")
        test["p"]=model.predict_proba(test[allcols])[:,1]
        test["outer"]=np.where(test.fold==i,j,i)
        frames.append(test[["station","area","outer","fold","yr","month","hour","baseline","hidden","fake","p"]])
    print(i,j,flush=True)
d=pd.concat(frames,ignore_index=True)
t=d[d.hour==1].copy()
t["visible"]=t.baseline.where(t.hidden==0)
t["raw"]=np.where(t.hidden,t.p,t.baseline)
keys=["outer","fold","area","station"]
m=t.groupby(keys+["month"])[["visible","raw"]].mean().dropna()
g=m.groupby(level=keys)
m=g.mean().loc[g.size()==6].reset_index()
blocks=[m.assign(panel="landsat")]
for yr,t in d[(d.hidden==0)&d.fake.notna()].groupby("yr"):
    t=t.copy()
    t["visible"]=t.baseline.where(t.fake==0)
    t["raw"]=np.where(t.fake,t.p,t.baseline)
    blocks.append(t.groupby(keys)[["visible","raw","baseline"]].mean().rename(columns={"baseline":"truth"}).reset_index().assign(panel=str(yr)))
pd.concat(blocks).to_csv(out/"nested.csv",index=False)
