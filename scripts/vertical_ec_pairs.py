import glob,pandas as pd,numpy as np,h5py
from pathlib import Path
def earth(path):
 with h5py.File(path) as f:
    z=f["height"][:]
    e=f["elevation"][:]
    c=f["synergetic_target_classification"][:]
    r=f["quality_status"][:]
    rel=z-e[:,None]
    low=(rel>=500)&(rel<=2000)
    good=np.isin(r,[1,2,3,4,6,8,9])
    upper=(z>=4000)&(rel>=3000)&np.isin(c,[19,20,21])&good
    positive=low&good&np.isin(c,[8,18,20])
    negative=low&good&np.isin(c,[1,21,25,26,27,28,29,30,31,32,33,34])
    ok=(upper.sum(1)>=2)&~np.isin(c,[5,6,9,10,11,12]).any(1)
    y=positive.any(1)
    valid=ok&((positive|negative).sum(1)>=.8*low.sum(1))&(y|((negative.sum(1)==low.sum(1))&(low.sum(1)>0)))
    print(path,"upper",ok.sum(),"valid",valid.sum(),"positive",y[valid].sum())
    time=pd.to_datetime(f["time"][:],unit="s",origin="2000-01-01")
    a=pd.DataFrame(dict(utc=time,lat=f["latitude"][:],lon=f["longitude"][:],elev=e-f["geoid_offset"][:],low=y,station=np.arange(len(e)),orbit=Path(path).stem.split("_")[-1]))
    print(a[valid].groupby([a.utc.dt.floor("h")]).low.agg(["size","mean"]))
    return a[valid&~(a.lat.between(23,47)&a.lon.between(122,149))].copy()


from vertical_pairs import collocate
s=pd.concat([earth(k) for k in glob.glob("ec/*.h5")])
assert s.orbit.nunique()==2
x=pd.concat([collocate(t) for _,t in s.groupby(["orbit",s.utc.dt.floor("h")])])
x.to_csv("data/earth.csv.gz",index=False)
