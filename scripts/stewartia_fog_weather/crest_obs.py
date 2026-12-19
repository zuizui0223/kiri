import pandas as pd,numpy as np,concurrent.futures as cf,subprocess
from pathlib import Path
def download(url,p):
 if not p.exists():subprocess.run(['curl','--max-time','65','--retry','1','-fsSL',url,'-o',str(p)],check=True)
def candidates():
 download('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',Path('history.csv'))
 a=pd.read_csv('history.csv',dtype={'USAF':str,'WBAN':str})
 a=a[(a.END>=20241201)&(a.BEGIN<20240201)&a.LAT.between(45,52)&a.LON.between(5,21)&(a['ELEV(M)']>700)].copy()
 a['id']=a.USAF+a.WBAN
 return a.sort_values('ELEV(M)',ascending=False)
def get(k):
 try:
    p=Path('obs/'+k+'.csv')
    download('https://noaa-global-hourly-pds.s3.amazonaws.com/2024/'+p.name,p)
    a=pd.read_csv(p,usecols=['VIS','DATE','LATITUDE','LONGITUDE','ELEVATION','REPORT_TYPE'])
    vis=a.VIS.str.split(',').str
    t=pd.to_datetime(a.DATE)
    v=pd.to_numeric(vis[0],errors='coerce')
    ok=vis[1].isin(['0','1','4','5','9'])&v.between(0,999998)&t.dt.hour.isin([0,6,12,18])&(t.dt.minute==0)
    d=a[ok].copy();d['vis']=v[ok]
    d=d.groupby('DATE').vis.median()
    if len(d):
        print(k,len(d),flush=True)
        d.to_csv('vis/'+k+'.csv')
 except Exception as e:print(k,e,flush=True)
if __name__=='__main__':
 for p in ['obs','vis']:Path(p).mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(10) as pool:list(pool.map(get,candidates().id))
