import numpy as np,pandas as pd,requests,io,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
out=Path('out');out.mkdir(exist_ok=True)
y=int(sys.argv[1])
d=pd.read_csv("inv/inventory.csv",dtype={'id':str})
d=d[(d.CTRY.isin(['CH','CN']))&d.lon.between(101,113)&d.lat.between(24,39)&(d.elev>=200)]
def one(k):
    for url in [f'https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{k}.csv',f'https://www.ncei.noaa.gov/data/global-hourly/access/{y}/{k}.csv']:
        try:
            r=requests.get(url,timeout=50);r.raise_for_status()
            a=pd.read_csv(io.BytesIO(r.content),dtype=str)
            t=pd.to_datetime(a.DATE,utc=True)+pd.Timedelta(hours=8)
            rem=a.REM.fillna('').str.split(r'\b(?:RMK|BECMG|TEMPO|FCST|NOSIG)\b',regex=True).str[0]
            ok=rem.str.contains(r'\b(?:SKC|CLR|CAVOK|NSC|NCD|(?:FEW|SCT|BKN|OVC)\d{3})')&a.REPORT_TYPE.isin(['FM-15','FM-16'])
            low=rem.str.extractall(r'\b(?:SCT|BKN|OVC)(\d{3})')[0].astype(float).mul(30.48).between(500,2000).groupby(level=0).any()
            slot=t.dt.round('h')
            b=pd.DataFrame(dict(id=k,slot=slot,truth=a.index.isin(low[low].index).astype(int),gap=(t-slot).abs().dt.total_seconds(),routine=a.REPORT_TYPE=='FM-15'))
            b=b[ok&slot.dt.month.between(5,10)&slot.dt.hour.isin([8,10,11,12,15])&(b.gap<=300)]
            print(k,len(b),ok.sum(),a.REPORT_TYPE.value_counts().to_dict())
            return b
        except Exception as e:print(k,str(e)[:95])
with ThreadPoolExecutor(4) as pool:
    q=pd.concat(pool.map(one,d.id),ignore_index=True)
q.to_csv(out/f'obs{y}.csv.gz',index=False)
