from pathlib import Path
import pandas as pd
from jp_contact_score import compare

x = pd.read_csv("panel.csv")
assert not x.duplicated(["station","utc"]).any()
ok = (x.fog.notna() & x.offset_km.le(4) & x.top.between(0,20000)
      & x.dem.between(-50,4000) & x.base.between(-200,5000)
      & x.cover.between(0.01,100) & x.grid_z.notna() & x.base.le(x.top))
cols = ["station","utc","top","qf","grid_z","base","dem","cover","offset_km"]
x.loc[x.fog.eq(1),cols].assign(eligible=ok).round(3).to_csv("events.csv",index=False)
rows = []
for sub,d in [("all",x[ok]),("without_RJCK",x[ok & x.station.ne("RJCK")]),
              ("qf0",x[ok & x.qf.eq(0)])]:
    for rule in ["original","no_top_cap"]:
        z = d.copy()
        if rule=="no_top_cap":
            # All sites below 2 km. Remove only the cap, preserving the lower bound.
            assert z[["grid_z","dem"]].max().max()<2000
            z["top"] = z.top.clip(upper=2000)
        m = compare(z)
        if rule=="no_top_cap":
            m = m[m.model!="low"]
        rows.append(m.assign(subset=sub,rule=rule))
result=pd.concat(rows)
result.to_csv("audit.csv",index=False)
print(result.to_string(index=False))
