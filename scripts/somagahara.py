import requests,io
import pandas as pd,numpy as np
from pathlib import Path
out=Path('out');out.mkdir(exist_ok=True)
url='https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-station/GHCNh_JAI0000RJTS_por.psv'
r=requests.get(url,timeout=150);r.raise_for_status()
d=pd.read_csv(io.BytesIO(r.content),sep='|',dtype=str,low_memory=False)
print(d.DATE.min(),d.DATE.max())
key=max(d.columns,key=lambda k:d[k].tail(500).str.contains('METAR RJTS',na=False).sum())
print(key)
t=pd.to_datetime(d.DATE,utc=True)+pd.Timedelta(hours=9)
rem=d[key].fillna('').str.split(r'\b(?:RMK|BECMG|TEMPO|FCST|NOSIG)\b',regex=True).str[0]
valid=rem.str.contains(r'(?:METAR|SPECI) RJTS')&rem.str.contains(r'\b(?:SKC|CLR|CAVOK|NSC|NCD|(?:FEW|SCT|BKN|OVC)\d{3})')
low=rem.str.extractall(r'\b(?:SCT|BKN|OVC)(\d{3})')[0].astype(float).mul(30.48).between(500,2000).groupby(level=0).any()
slot=t.dt.round('h')
a=pd.DataFrame(dict(slot=slot,gap=(slot-t).abs().dt.total_seconds(),truth=d.index.isin(low[low].index).astype(int)))
a=a[valid&(a.gap<=300)&slot.dt.hour.isin([8,10,11,12,15])&slot.dt.month.between(5,10)]
g=a[a.gap==a.groupby('slot').gap.transform('min')].groupby('slot').truth.mean().reset_index()
print(g.groupby([g.slot.dt.year,g.slot.dt.month]).size().unstack())
q=pd.read_csv('check/scores.csv').query("ICAO=='RJTS' and kind=='matched'")
r=q.iloc[0];results=[]
for i,j in [(2009,2024),(2021,2024),(2021,2025),(2009,2025)]+[(v,v) for v in range(2009,2027)]:
    z=g[g.slot.dt.year.between(i,j)]
    m=z.groupby([z.slot.dt.month,z.slot.dt.hour]).truth.agg(['mean','size'])
    if len(m)!=30 or m['size'].min()<5:continue
    v=m['mean'].groupby(level=1).mean()
    y=(v[8]+(v[10]+v[11])/2+v[12]+v[15])/4
    results.append(dict(start=i,end=j,n=len(z),years=z.slot.dt.year.nunique(),obs=y,base=100*abs(y-r.base),uniform=100*abs(y-r.uniform),full=100*abs(y-r.full)))
x=pd.DataFrame(results)
print(x.to_string(index=False))
assert len(x)
x.to_csv(out/'successor.csv',index=False)
g.groupby([g.slot.dt.year.rename('year'),g.slot.dt.month.rename('month')]).size().unstack().to_csv(out/'counts.csv')
