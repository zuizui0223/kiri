from pathlib import Path
import pandas as pd,numpy as np,rasterio,re
out=Path("out");out.mkdir(exist_ok=True)
x=pd.read_csv("inv/inventory.csv",dtype={'id':str})
f=pd.read_csv('prior/fixed.csv')
past=set(f.loc[~f.new,'station'])
for path in ['prior/sites.csv','last/sites.csv']:
    past.update(pd.read_csv(path).station)
x['area']=(x.LAT//2).astype(int).astype(str)+'_'+(x.LON//2).astype(int).astype(str)
x['used']=x.ICAO.isin(past)
x['shift']=x.area.map(f.groupby('area').offset.first())
with rasterio.open(next(Path('release').rglob('kiri_slope_cloud_500m.tif'))) as r:
    x['base']=[float(v[0])*.0001 if v[0]!=65535 else np.nan for v in r.sample(zip(x.LON,x.LAT),indexes=[r.descriptions.index('warm')+1])]
x['uniform']=x.base+(f.uniform-f.base).mean()
x['full']=x.base+x['shift']
for key in ['uniform','full']:
    assert x.groupby('area')[key].rank().equals(x.groupby('area').base.rank())
x.to_csv(out/'predictions.csv',index=False)
from concurrent.futures import ThreadPoolExecutor
import requests,io
def fetch_year(y):
    k='47643599999'
    for url in [f'https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{k}.csv',f'https://www.ncei.noaa.gov/data/global-hourly/access/{y}/{k}.csv']:
        try:
            r=requests.get(url,timeout=35);r.raise_for_status()
            a=pd.read_csv(io.BytesIO(r.content),dtype=str)
            a=a[pd.to_datetime(a.DATE).dt.month.between(5,10)]
            a.to_csv(f'reports/{y}-{k}.csv.gz',index=False);return
        except Exception as e:print(str(e)[:110])
with ThreadPoolExecutor(3) as pool:list(pool.map(fetch_year,[2009,2011,2012,2013,2014,2015,2016,2018,2019,2020,2026]))
for url in ['https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh-station-list.txt','https://www.ncei.noaa.gov/pub/data/ghcn/hourly/doc/ghcnh-station-list.txt','https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year/2026/']:
    try:
        r=requests.get(url,timeout=40);r.raise_for_status()
        print(url,len(r.content),[l[:140] for l in r.text.splitlines() if 'SOMAGAHARA' in l.upper() or '476435' in l or 'RJTS' in l][:4])
    except Exception as e: print(str(e)[:110])
audit=[];events=[]
for path in sorted(Path('reports').glob('*.csv.gz')):
    yr,k=path.name.split('.')[0].split('-')
    a=pd.read_csv(path,dtype=str)
    a['t']=pd.to_datetime(a.DATE,utc=True)+pd.Timedelta(hours=9)
    a=a[a.t.dt.month.between(5,10)].copy()
    met=a.REPORT_TYPE.isin(['FM-15','FM-16'])
    rem=a.REM.fillna('').str.split(' RMK').str[0]
    valid=rem.str.contains(r'\b(?:SKC|CLR|CAVOK|NSC|NCD|(?:FEW|SCT|BKN|OVC)\d{3})')
    low=rem.str.extractall(r'\b(?:SCT|BKN|OVC)(\d{3})')[0].astype(float).mul(.3048*100).between(500,2000).groupby(level=0).any()
    a['truth']=a.index.isin(low[low].index).astype(int)
    t=a.t.dt.round('h')
    a['gap']=(a.t-t).abs().dt.total_seconds()
    a['slot']=t
    a['station_id']=k
    a['year']=int(yr)
    b=a[met&valid&(a.gap<=300)&t.dt.hour.isin([8,10,11,12,15])]
    audit.append(dict(year=yr,id=k,rows=len(a),synop=(~met).sum(),metar=met.sum(),decoded=(met&valid).sum(),matching=len(b),GA1=int(a.GA1.notna().sum()) if 'GA1' in a else 0))
    if len(b):events.append(b[['station_id','year','slot','truth','gap','REPORT_TYPE']])
pd.DataFrame(audit).to_csv(out/'coverage.csv',index=False)
e=pd.concat(events,ignore_index=True)
r=[]
for period,years in [('recent',range(2021,2026)),('historical',range(2009,2021)),('complete',range(2021,2025)),('all_complete',range(2009,2025))]+[(str(y),[y]) for y in range(2009,2027)]:
    for kind in ['matched','routine']:
        b=e[e.year.isin(years)]
        if kind=='routine':b=b[b.REPORT_TYPE=='FM-15']
        b=b[b.gap==b.groupby(['station_id','slot']).gap.transform('min')]
        z=b.groupby(['station_id','slot']).truth.mean().reset_index()
        for k,g in z.groupby('station_id'):
            m=g.groupby([g.slot.dt.month,g.slot.dt.hour]).truth.agg(['mean','size'])
            if len(m)!=30 or m['size'].min()<5:continue
            v=m['mean'].groupby(level=1).mean()
            y=(v[8]+(v[10]+v[11])/2+v[12]+v[15])/4
            r.append(dict(id=k,period=period,kind=kind,n=len(g),truth=y,years=g.slot.dt.year.nunique()))
q=pd.DataFrame(r).merge(x,on='id',validate='m:1')
for col in ['base','uniform','full']:q[col+'_ae']=100*(q[col]-q.truth).abs()
q['delta']=q.full_ae-q.uniform_ae
cols=['id','ICAO','e','area','used','period','kind','n','years','truth','base','uniform','full','base_ae','uniform_ae','full_ae','delta']
q[cols].to_csv(out/'scores.csv',index=False)
print(q.loc[~q.used,cols].round(5).to_string(index=False))
print(q.loc[(q.period=='recent')&(q.kind=='matched'),cols].round(4).to_string(index=False))
