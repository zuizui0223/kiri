"""V0.42 support accounting, not an alternative fog-response fit."""
import numpy as np
import pandas as pd
from kiri.copenhagen_fog_support import LAT,LON,fog_support
from kiri.satellite_metrics import solar_elevation

def calendar(year,site):
    full=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="h",inclusive="left",tz="UTC")
    local=(full.tz_convert("Europe/Copenhagen").tz_localize(None)-pd.Timedelta(hours=12)).normalize()
    night=np.asarray((solar_elevation(full,LON,LAT)<=-5)&(solar_elevation(full,site["lon"],site["lat"])<=-5),bool)
    return full,local,night

def event_mask(local,night,a,b,mode):
    if mode=="interior":return np.asarray((local>a)&(local<b),bool)&night
    if mode=="start_inclusive":return np.asarray((local>=a)&(local<b),bool)&night
    if mode=="boundary_envelope":return np.asarray((local>=a)&(local<=b),bool)&night
    raise ValueError("date convention")

def audit(events,weather,site):
    # Same valid intervals, same years, same labels. All quantities before
    # the coverage gate are diagnostics, never eligible response estimates.
    e=events[events.valid_interval].copy()
    rows=[];months=[];partition=[]
    for year,y0 in sorted(weather.items()):
        full,local,night=calendar(year,site)
        y=y0.reindex(full).to_numpy(float)
        if np.isinf(y).any() or not np.isin(y[np.isfinite(y)],[0.,1.]).all():raise ValueError("label domain")
        known=np.isfinite(y);positive=y==1
        warm=np.asarray(full.month.isin(range(4,12)),bool)
        q=e[e.start.dt.year.eq(year)]
        union=np.zeros(len(full),bool);counts=np.zeros(len(full),int)
        for event_key,a,b in q[["_id","start","end"]].itertuples(index=False,name=None):
            for mode in ("interior","start_inclusive","boundary_envelope"):
                mask=event_mask(local,night,a,b,mode)
                ok=mask&known;n=int(mask.sum());k=int(ok.sum())
                daily=pd.DataFrame({"day":local[mask],"known":ok[mask]}).groupby("day").known.mean()
                min_day=float(daily.min()) if len(daily) else None
                gate=bool(n and k/n>=.8 and min_day is not None and min_day>=.75)
                failure=("none" if gate else "no_planned_night" if not n else
                         "no_known" if not k else "overall_coverage" if k/n<.8 else "per_night_coverage")
                rows.append(dict(event_key=event_key,
                    year=year,mode=mode,planned=n,known=k,positive=int((positive&mask).sum()),supported=gate,
                    failure=failure,min_day=min_day,rate=float((positive&mask).sum()/k) if gate else None))
                if mode=="interior":
                    union|=mask;counts+=mask.astype(int)
        # Disjoint union accounting; overlapping collection intervals are
        # explicitly diagnosed rather than counting the same positive twice.
        z=[("outside_apr_nov",~warm),("apr_nov_not_dark",warm&~night),
           ("apr_nov_dark_interior",warm&night&union),("apr_nov_dark_outside_intervals",warm&night&~union)]
        if not np.equal(np.stack([m for _,m in z]).sum(axis=0),1).all():raise ValueError("partition overlap")
        for label,m in z:
            partition.append(dict(year=year,window=label,planned=int(m.sum()),known=int((m&known).sum()),
                positive=int((m&positive).sum()),overlap_hours=int((m&(counts>1)).sum())))
        for m in range(1,13):
            take=np.asarray(full.month==m,bool)
            months.append(dict(year=year,month=m,known=int((take&known).sum()),positive=int((take&positive).sum()),
                dark_known=int((take&night&known).sum()),dark_positive=int((take&night&positive).sum()),
                interior_dark_positive=int((take&union&positive).sum())))
    columns=["event_key","year","mode","planned","known","positive","supported","failure","min_day","rate"]
    d=pd.DataFrame(rows,columns=columns)
    # V0.41 actual interior estimand must replay exactly.
    old=fog_support(events,weather,site)
    x=d[d["mode"].eq("interior")].merge(old,on=["event_key","year"],suffixes=("","_prior"),validate="one_to_one")
    if len(x)!=len(old) or len(x)!=len(d[d["mode"].eq("interior")]):raise ValueError("event keys")
    for k in ("planned","known","positive","supported"):
        if not x[k].eq(x[k+"_prior"]).all():raise ValueError("V0.41 replay "+k)
    if not np.allclose(x.loc[x.supported,"rate"].to_numpy(dtype=float),x.loc[x.supported,"rate_prior"].to_numpy(dtype=float),atol=1e-12):raise ValueError("V0.41 rate replay")
    return d,pd.DataFrame(months),pd.DataFrame(partition)
