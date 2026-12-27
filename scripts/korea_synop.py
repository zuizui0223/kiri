import pandas as pd,requests,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
out=Path("out");out.mkdir(exist_ok=True)
r=requests.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=70);r.raise_for_status()
d=pd.read_csv(io.BytesIO(r.content),dtype={'USAF':str,'WBAN':str})
d=d[(d.CTRY=='KS')&d.LON.between(126,130)&d.LAT.between(34,39)&(d.END>=20210501)&(d['ELEV(M)']>=200)&d.ICAO.isna()].copy()
d['id']=d.USAF+d.WBAN
print(d.to_string(index=False));d.to_csv(out/'mountains.csv',index=False)
def audit(k):
    try:
        r=requests.get(f'https://noaa-global-hourly-pds.s3.amazonaws.com/2024/{k}.csv',timeout=70);r.raise_for_status()
        x=pd.read_csv(io.BytesIO(r.content),dtype=str)
        a=x[pd.to_datetime(x.DATE).dt.month.between(5,10)]
        print(k,len(a),a.REPORT_TYPE.value_counts().to_dict(),a.REM.dropna().head(1).tolist(),a.GA1.value_counts().head().to_dict() if 'GA1' in a else None)
        a.to_csv(out/(k+'.csv.gz'),index=False)
    except Exception as e: print(k,e)
with ThreadPoolExecutor(3) as pool:list(pool.map(audit,d.id))
