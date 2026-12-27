import requests,pandas as pd,io,sys,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
out=Path('out');out.mkdir(exist_ok=True)
x=pd.read_csv('inv/inventory.csv',dtype=str)
year=int(sys.argv[1])
def one(k):
    for url in [f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{k}.csv',f'https://www.ncei.noaa.gov/data/global-hourly/access/{year}/{k}.csv']:
        try:
            r=requests.get(url,timeout=50);r.raise_for_status()
            a=pd.read_csv(io.BytesIO(r.content),dtype=str)
            t=pd.to_datetime(a.DATE,utc=True)
            a=a[t.dt.month.between(5,10)].copy()
            cols=[c for c in ['STATION','DATE','REPORT_TYPE','REM','GA1','GA2','GA3','GA4','GF1','GD1','GD2','GD3','GD4','CIG'] if c in a]
            a=a[cols]
            a.to_csv(out/f'{year}-{k}.csv.gz',index=False)
            print(k,len(a),cols)
            return
        except Exception as e:print(str(e)[:125])
with ThreadPoolExecutor(3) as pool:list(pool.map(one,x.id))
