import pandas as pd
from scripts import global_visibility as gv,ground_core as core
from concurrent.futures import ThreadPoolExecutor
sites=pd.read_csv('sites.csv',dtype={'STATION':str})
exclude={t.date() for t in core.slots([2023,2024])}
def read(r):
    key=f'{gv.YEAR}/{r.STATION}.csv'
    d,_=gv.process((key,r.region))
    d=d[~d.slot.dt.date.isin(exclude)].copy()
    d['year']=gv.YEAR
    d['hour']=d.slot.dt.hour
    d['month']=d.slot.dt.month
    d['unknown']=d.fog.isna().astype(int)
    d['low']=(d.visibility_m<1000).where(d.visibility_m.notna()).astype(float)
    return d.groupby(['STATION','year','month','hour'],as_index=False).agg(n=('fog','count'),fog=('fog','sum'),unknown=('unknown','sum'),vis_n=('low','count'),low=('low','sum'))
parts=[]
for year in [2023,2024]:
    gv.YEAR=year
    with ThreadPoolExecutor(8) as pool:
        parts.extend(pool.map(read,sites[sites.year==year].itertuples(index=False)))
d=pd.concat(parts,ignore_index=True)
print(d.STATION.nunique(),d.n.sum(),d.fog.sum())
d.to_csv('dense.csv.gz',index=False)
