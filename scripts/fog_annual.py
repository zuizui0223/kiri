"""ISD annual references excluding all UTC dates in each input panel."""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from kiri.satellite_metrics import solar_elevation


def acquire(panel,year,shard):
    f=pd.read_csv(f"data/{panel}/surface_route_pairs.csv.gz",dtype={"STATION":str})
    f.slot=pd.to_datetime(f.slot,utc=True)
    assert f.slot.dt.year.eq(year).all()
    h=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="h",inclusive="left",tz="UTC")
    off=~h.normalize().isin(f.slot.dt.normalize().unique())
    assert off.mean()>.5
    gv.YEAR=year
    def one(item):
        sid,g=item
        info=dict(source=panel,year=year,STATION=sid)
        try:
            d,_=gv.process((f"{year}/{sid}.csv",panel))
            d=d[d.STATION==sid]
            a=g.iloc[0]
            ok=(d.LATITUDE-a.LATITUDE).abs().le(.001)&((d.LONGITUDE-a.LONGITUDE+180)%360-180).abs().le(.001)&(d.ELEVATION-a.ELEVATION).abs().le(10)
            ix=h.get_indexer(d.slot)
            assert (ix>=0).all() and not d.slot.duplicated().any()
            v=np.full(len(h),np.nan)
            v[ix]=d.fog.where(ok).to_numpy(float)
            test=g.dropna(subset=["fog"])
            mism=int((v[h.get_indexer(test.slot)]!=test.fog.to_numpy()).sum())
            angle=solar_elevation(h,a.LONGITUDE,a.LATITUDE)
            ans=[]
            for regime,mask in [("night",angle<=-5),("day",angle>=10)]:
                for step in [1,3]:
                    use=off&mask&(h.hour%step==0)
                    good=use&np.isfinite(v)
                    n=int(good.sum())
                    months=sum(int(u.any() and good[u].mean()>=.5) for u in [use&(h.month==m) for m in range(1,13)])
                    ans.append(dict(**info,regime=regime,step=step,mismatch=mism,status="ok",
                        total=int(use.sum()),known=n,events=int(np.nansum(v[good])),months=months,
                        eligible=bool(mism==0 and n>=.7*use.sum() and months>=10)))
            return ans
        except Exception as ex:
            return [dict(**info,status=repr(ex)[:180])]
    with ThreadPoolExecutor(4) as pool:
        rows=[r for block in pool.map(one,list(f.groupby("STATION"))[shard::8]) for r in block]
    print(panel,len(rows),[r for r in rows if r["status"]!="ok"][:1],flush=True)
    return rows


if __name__=="__main__":
    k=int(sys.argv[1])
    rows=[]
    for name,y in [("globaltrain",2024),("globaltest",2023),("regionaltest",2020),("regional",2024)]:
        rows.extend(acquire(name,y,k))
    Path("annual").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(f"annual/ref{k}.csv",index=False)
