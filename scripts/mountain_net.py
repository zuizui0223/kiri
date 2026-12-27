from pathlib import Path
import requests,io,pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor
out=Path('out');out.mkdir(exist_ok=True)
def get(url):
    r=requests.get(url,timeout=35);r.raise_for_status();return r
try:
    c=pd.DataFrame(get('https://cloudnet.fmi.fi/api/sites').json())
    print(c.columns,c[(c.latitude.between(24,46))&(c.longitude.between(122,147))])
    c.to_csv(out/'cloudnet.csv',index=False)
except Exception as e:print(e)
for url in ['https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv','https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv','https://www.ncei.noaa.gov/pub/data/noaa/isd-history.txt']:
    try:
        r=get(url)
        x=pd.read_csv(io.BytesIO(r.content),dtype=str) if url.endswith('csv') else pd.read_fwf(io.BytesIO(r.content),skiprows=20,dtype=str)
        print(x.columns);assert 'USAF' in x
        break
    except Exception as e:print(e)
x=x[(x.CTRY=='JA')&(x.END>='20210501')].copy()
x['e']=pd.to_numeric(x['ELEV(M)'],errors='coerce')
x['id']=x.USAF+x.WBAN
x=x[x.e>=200]
x.to_csv(out/'inventory.csv',index=False)
print(x.to_string(index=False))
def one(k):
    for url in [f'https://noaa-global-hourly-pds.s3.amazonaws.com/2024/{k}.csv',f'https://www.ncei.noaa.gov/data/global-hourly/access/2024/{k}.csv',f'https://www.ncei.noaa.gov/access/services/data/v1?dataset=global-hourly&stations={k}&startDate=2024-05-01&endDate=2024-10-31&format=csv']:
        try:
            a=pd.read_csv(io.BytesIO(get(url).content),dtype=str)
            t=pd.to_datetime(a.DATE,utc=True)
            a=a[t.dt.month.between(5,10)]
            print(k,a.REPORT_TYPE.value_counts().to_dict(),{v:a[v].value_counts().head(3).to_dict() for v in ['CIG','GA1','GD1','GF1'] if v in a})
            a.to_csv(out/(k+'.csv.gz'),index=False);return
        except Exception as e:print(str(e)[:130])
with ThreadPoolExecutor(5) as pool:list(pool.map(one,x.id))
