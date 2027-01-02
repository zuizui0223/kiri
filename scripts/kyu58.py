"""Locked warm daytime 500 m comparison. Never use camera labels to set parameters."""
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio
from scipy.spatial import cKDTree

out=Path("out")
out.mkdir(exist_ok=True)
g=pd.read_csv("sat/s2.csv")
q=pd.read_csv("audit/cells.csv")[["site","year","i","j","n","z","obs"]]
assert not set(q.year)&{2007,2008,2009,2014,2023,2026}
with rio.open(next(Path("rc").rglob("*rc2_fog_by_hour_may-oct.tif"))) as f:
    xy=f.xy(g.i.to_numpy(),g.j.to_numpy())
    base=np.array(list(f.sample(zip(*xy),indexes=[4,5,6]))).astype(float)/10000
    assert np.all((base>=0)&(base<=1))
k=np.load("k21/loo.npz")
l=np.load("k21/kyushu2026.npz")
assert np.allclose(k["la"],l["la"]) and np.allclose(k["lo"],l["lo"])
dist,j=cKDTree(np.c_[k["lo"],k["la"]]).query(np.array(xy).T)
assert max(dist)<1e-6
models=k["model"].tolist()
camera={"Yakushima":60,"Kirishima":59,"Kuju":0,"Aso":58}
g["elevation"]=k["z"][j]
g["rc2"]=base.mean(1)
g["hm"]=[k["f"][models.index(camera[s]),1,:,ix].mean() for s,ix in zip(g.site,j)]
g["min_hours"]=k["n"][1][:,j].min(0)
w=(l["month"]>=5)&(l["month"]<=10)
a=l["q"][w].sum(0)
g["him_low"]=a[2,j]/a[0,j]
g["era"]=[np.load(f"era/e{v.pixel}.npy")[int(round(v.elevation/5))] for v in g.itertuples()]
for name in ["s2","era","him_low","hm","rc2"]:
    assert g[name].between(0,1).all()
assert g.min_hours.min()>=150 and len(g)==42
# Interannual offsets between optical sensors are removed within each mountain.
diff=g.s2-g.him_low
g["anomaly"]=diff-diff.groupby(g.site).transform("mean")
g["hm_mix"]=.5*(g.rc2+g.hm)
g["no_s2"]=.5*g.rc2+.25*(g.hm+g.era)
g["no_era"]=.5*g.rc2+.5*(g.hm+g.anomaly*g.hm).clip(0,1)
g["fusion"]=.5*g.rc2+.5*(.5*(g.hm+g.era)+g.anomaly*g.era).clip(0,1)
g.to_csv(out/"features.csv",index=False)
data=q.merge(g,on=["site","i","j"],how="left",validate="many_to_one")
assert len(data)==len(q)==177 and data.fusion.notna().all()
rows=[]
for (site,year),b in data.groupby(["site","year"]):
    for threshold,dz in [(3,50),(1,50),(3,10)]:
        v=b[b.n>=threshold]
        i,jj=np.triu_indices(len(v),1)
        def delta(c):
            z=v[c].to_numpy()
            return z[i]-z[jj]
        keep=(abs(delta("z"))<=dz)&(abs(delta("obs"))>1e-9)
        for name in ["rc2","hm_mix","no_s2","no_era","fusion"]:
            hits=(delta("obs")*delta(name))[keep]
            obs=v.obs.to_numpy()
            pred=v[name].to_numpy()
            rows.append(dict(site=site,year=year,n=threshold,dz=dz,model=name,cells=len(v),
                 pairs=len(hits),correct=np.where(abs(hits)<1e-12,.5,hits>0).sum(),
                 mae=100*abs(pred-obs).mean(),bias=100*(pred-obs).mean()))
r=pd.DataFrame(rows)
r["rank"]=100*r.correct/r.pairs
r.to_csv(out/"years.csv",index=False)
group=["site","n","dz"]
m=r.groupby(group+["model"]).agg(years=("year","size"),paired=("rank","count"),pairs=("pairs","sum"),correct=("correct","sum"),mae=("mae","mean"),bias=("bias","mean"),rank=("rank","mean"))
m["pooled"]=100*m.correct/m.pairs
m.to_csv(out/"summary.csv")
dec=[]
for site,b in r.query("n==3 and dz==50").groupby("site"):
    def by(name):
        return b[b.model==name].set_index("year")
    f,c=by("fusion"),by("rc2")
    a=m.loc[(site,3,50,"fusion")]
    z=m.loc[(site,3,50,"rc2")]
    joint=((f.mae<c.mae)&(f["rank"]>c["rank"])).sum()
    nw=((f.mae<=c.mae)&(f["rank"]>=c["rank"])).sum()
    status="no_pairs" if not a.paired else ("pass" if a.mae<z.mae and a["rank"]>z["rank"] and a.pooled>z.pooled and nw>=2*len(f)/3 else "hold")
    dec.append(dict(site=site,years=len(f),paired=a.paired,joint=joint,nonworse=nw,status=status))
pd.DataFrame(dec).to_csv(out/"decision.csv",index=False)
print(dec)
print(m.reset_index().query("n==3 and dz==50").round(3).to_string(index=False))
