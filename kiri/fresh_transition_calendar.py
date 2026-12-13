"""Metadata-only fresh temporal holdout selection for frozen onset correction."""
import hashlib
import numpy as np
import pandas as pd
from scripts.fresh_global_calendar import blocks,zones,outside
YEAR=2017
CAP=8
def calendar():
    rows=[]
    for m in range(1,13):
        for day in (3,17):
            start=pd.Timestamp(year=YEAR,month=m,day=day,tz="UTC")
            for h in range(48):rows.append(dict(slot=start+pd.Timedelta(hours=h),window=f"{m:02d}:{day:02d}",hour_in_window=h))
    d=pd.DataFrame(rows)
    if len(d)!=1152 or d.slot.duplicated().any():raise RuntimeError("calendar identity")
    return d
def select(h,ids,blocked):
    q=h.copy()
    q["block"]=blocks(q.LON,q.LAT);q["zone"]=zones(q.LON,q.LAT)
    q=q[outside(q.LON,q.LAT)&~q.id.isin(ids)&~q.block.isin(blocked)].copy()
    q["elev_class"]=np.where(q["ELEV(M)"]>=1500,"high1500",np.where(q["ELEV(M)"]>=500,"mid500","low500"))
    q["rank"]=q.id.map(lambda x:hashlib.sha256(("kiri-v058-fresh-2017:"+str(x)).encode()).hexdigest())
    return q.sort_values("rank").drop_duplicates("block").groupby(["zone","elev_class"]).head(CAP).copy()
