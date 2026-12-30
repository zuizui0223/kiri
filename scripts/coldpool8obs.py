from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import realfog as r
from realfog5 import codes

out=Path('later')
out.mkdir(exist_ok=True)
d=pd.read_pickle('g9/pred.pkl')
d=d.loc[~d.hold & (d.e<600)]
assert d.s.nunique()==212 and d.p.notna().all()
def read(pair):
    year,s=pair
    a=r.isd(pair)
    if a is None or a.empty:
        return None
    a=codes(a[a.vis.notna() & (a.t.dt.hour%3==0) & (a.t.dt.year==year)].copy())
    x=a.groupby('t').agg(vis=('vis','first'),snow=('snow','max')).reset_index()
    x=x.loc[~x.snow]
    j=x.t+pd.Timedelta(hours=9)
    return x.assign(s=s,year=year,mon=j.dt.month,jst=j.dt.hour,fog=x.vis<1000).groupby(['s','year','mon','jst']).fog.agg(['sum','size']).reset_index()

with ThreadPoolExecutor(10) as ex:
    frames=list(ex.map(read,[(y,s) for y in (2023,2024,2025) for s in sorted(d.s.unique())]))
a=pd.concat(frames,ignore_index=True)
print(a.groupby('year').agg({'s':'nunique','size':'sum','sum':'sum'}))
a.to_pickle(out/'sample.pkl')
assert a.s.nunique()>10
