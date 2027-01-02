"""Audit final stage32 pixels. Research overlay only."""
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio
from pyproj import Transformer
from stage32 import lo, si, q4

out = Path("out")
out.mkdir(exist_ok=True)
root = Path("rc/realfog-japan-v1.3-rc1")
def layer(name):
    return rio.open(root / ("RealFog_Japan_v1.3-rc1_"+name+".tif"))

p = pd.read_csv("k50/predictions.csv").query("mode=='loyo'").copy()
w = pd.read_csv("candidate/windows.csv").set_index("site")
with rio.open(next(Path("candidate").glob("*.tif"))) as src:
    r = (p.site.map(w.row)+p.cell//201).to_numpy(int)
    c = (p.site.map(w.col)+p.cell%201).to_numpy(int)
    p["z"] = src.read(4)[r,c]
    x,y = Transformer.from_crs(src.crs,4326,always_xy=True).transform(*src.xy(r,c))
with layer("fog_by_hour_may-oct") as f:
    p["i"],p["j"] = rio.transform.rowcol(f.transform,x,y)
    profile = f.profile.copy()
    hours = f.read([4,5,6])
with layer("method") as f:
    method = f.read(1)
keys = ["site","i","j"]
annual = keys+["year"]
assert p.z.min()>=600 and not p.duplicated(["site","year","cell"]).any()
q = p.groupby(annual,as_index=False).agg(n=("cell","size"),obs=("obs","mean"),
    z=("z","mean"),v=("v12","mean"),pair=("stable_pairs","mean"))
q["delta"] = (lo(q.pair)-lo(q.v))*np.minimum(q.n/25,1)
g = q.groupby(keys,as_index=False).delta.mean()
g = g[method[g.i,g.j]>0].reset_index(drop=True)
idx = (g.i.to_numpy(),g.j.to_numpy())
mask = (method[idx]&32)>0
assert mask.sum()==np.count_nonzero(method&32)==29
assert np.array_equal(mask,g.site.isin(["Aso","Kuju"]) & (g.delta!=0)) or np.all(g.loc[~mask & g.site.isin(["Aso","Kuju"]),"delta"].abs()<1e-9)
orig = hours[:,idx[0],idx[1]].T / 10000.
assert np.all(orig<=1)
def shift(v,d):
    return np.where(d[:,None]==0,v,q4(si(lo(v)+d[:,None])))
d = g.delta.to_numpy()*mask
off = shift(orig,-d)
assert np.max(abs(shift(off,d)-orig))<=.000101
g["order"] = mask
g["rc1"] = orig.mean(1)
g["off"] = off.mean(1)
g["pixel"] = g.index
q = q.merge(g.drop(columns="delta"),on=keys,validate="many_to_one")
q["fold_pair"] = shift(off[q.pixel],q.delta.to_numpy()).mean(1)
q["legacy"] = q.v
q["legacy_pair"] = q.pair
# Frozen model increments on unique 100 m support, no repeated years as extra cells.
t = pd.read_csv("k54/predictions.csv").query("mode=='year'").copy()
t = t.merge(p[["site","year","cell","i","j","obs"]],on=["site","year","cell"],validate="one_to_one",suffixes=("","_check"))
assert np.allclose(t.obs,t.obs_check)
alts = ["stable50","hier52","analog","equal"]
assert t.groupby(["site","cell"])[alts].std().fillna(0).max().max()<1e-7
u = t.drop_duplicates(["site","cell"]).groupby(keys)
a = u[alts+["v12"]].mean()
a["count"] = u.size()
a = g[keys].merge(a.reset_index(),on=keys,how="left")
maps = {"rc1":orig,"off":off}
for name in alts:
    delta = ((lo(a[name])-lo(a.v12))*np.minimum(a["count"]/25,1)).fillna(0).to_numpy()
    maps[name] = shift(off,delta)
    g[name] = maps[name].mean(1)
    q[name] = g[name].to_numpy()[q.pixel]
q = q.merge(t[annual+["panel"]].drop_duplicates(),on=annual,how="left",validate="one_to_one")
q.to_csv(out/"cells.csv",index=False)
g.to_csv(out/"pixels.csv",index=False)
rows = []
for (site,year),b in q.groupby(["site","year"]):
    for n,z in [(3,50),(3,10),(1,50)]:
        v = b[b.n>=n]
        i,j = np.triu_indices(len(v),1)
        def diff(k):
            x=v[k].to_numpy()
            return x[i]-x[j]
        keep=(abs(diff("z"))<=z)&(abs(diff("obs"))>1e-9)
        for name in [*maps,"fold_pair","legacy","legacy_pair"]:
            hit=diff("obs")[keep]*diff(name)[keep]
            rows.append(dict(site=site,year=year,panel=b.panel.iloc[0],n=n,z=z,model=name,
                cells=len(v),pairs=len(hit),mae=100*(v.obs-v[name]).abs().mean(),
                rank=100*np.where(abs(hit)<1e-12,.5,hit>0).mean() if len(hit) else np.nan))
scores=pd.DataFrame(rows)
scores.to_csv(out/"years.csv",index=False)
main=scores.query("n==3 and z==50")
summary=[]
choices=[]
overlay=hours.copy()
for site,s in main.groupby("site"):
    order=site in ["Aso","Kuju"]
    for part,b in [("all",s),("fixed",s[s.panel.notna()]),("screen",s[s.panel.isin(["limited","two"])]),("check",s[s.panel=="four"])]:
        for name,m in b.groupby("model"):
            summary.append(dict(site=site,part=part,model=name,years=len(m),paired=m["rank"].count(),
                 pairs=m.pairs.sum(),mae=m.mae.mean(),rank=m["rank"].mean()))
    def compare(b,x,y):
        def get(k):
            return b[b.model==k].set_index("year")
        a,c=get(x),get(y)
        return (a.mae.mean()<c.mae.mean()-1e-9 and a["rank"].mean()>c["rank"].mean()+1e-9
                and ((a.mae<=c.mae+1e-9)&(a["rank"]>=c["rank"]-1e-9)).mean()>=2/3)
    if order:
        ok=compare(s,"rc1","off") and compare(s,"fold_pair","off")
        pick="rc1" if ok else "off"
        trial="rc1"
    else:
        train=s[s.panel.isin(["limited","two"])]
        good=[k for k in alts if compare(train,k,"rc1")]
        trial=min(good,key=lambda k:train[train.model==k].mae.mean()) if good else "none"
        ok=trial!="none" and compare(s[s.panel=="four"],trial,"rc1")
        pick=trial if ok else "rc1"
    loc=g.site==site
    overlay[:,g.i[loc],g.j[loc]]=np.rint(maps[pick][loc].T*10000)
    choices.append(dict(site=site,trial=trial,passed=bool(ok),use=pick,
        changed=int(np.any(maps[pick][loc]!=orig[loc],axis=1).sum())))
pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
pd.DataFrame(choices).to_csv(out/"choices.csv",index=False)
assert np.all(overlay[:,method==0]==hours[:,method==0])
profile.update(count=3,compress="deflate")
with rio.open(out/"experimental_day.tif","w",**profile) as dst:
    dst.write(overlay)
    for b,h in enumerate([9,12,15],1):
        dst.set_band_description(b,f"May-Oct {h} JST fog x10000")
with rio.open(out/"experimental_day.tif") as f:
    assert np.array_equal(f.read(),overlay)
print(choices)
