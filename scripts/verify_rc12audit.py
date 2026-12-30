"""Reconcile archived audit tables without downloading imagery again."""
from pathlib import Path
import sys
import pandas as pd

root = Path(sys.argv[1])
def read(name):
    return pd.read_csv(root / (name + ".csv"))

v = read("visibility")
y = read("visibility_years")
f = read("frames")
r = read("ridge")
p = read("pairs")
assert not v.duplicated(["site","lat","lon","e","warm"]).any()
assert not r.duplicated(["site","period"]).any()
assert not f.duplicated(["camera","new"]).any()
assert v.n.sum() == y["size"].sum()
assert abs((v.obs * v.n / 100).sum() - y["sum"].sum()) < 1e-6
assert (v.v11.isna()==v.rc1.isna()).all()
print("Visibility", v.n.sum(), "fog", y["sum"].sum(), "mapped", v.dropna().n.sum())
print(v.groupby("site").n.sum())
print("Images", f["size"].sum(), "added", f.loc[f.new,"size"].sum())
print("Repeat times", read("repeat").t.sum())
print("Provisional camera pairs meeting duration and elevation", (p.same50 & (p.days >= 30)).sum())
for period,g in r[r.status=="screen"].dropna().groupby("period"):
    print(period, len(g), g.loc[g.delta.abs()>1e-8,["site","mae11","maerc"]])
