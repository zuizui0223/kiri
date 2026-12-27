import requests,pandas as pd,io,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
out=Path('out');out.mkdir(exist_ok=True)
base='https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/'
r=requests.get(base+'doc/ghcnh-station-list.txt',timeout=60);r.raise_for_status()
rows=[]
for l in r.text.splitlines():
    if not l.startswith("JA"):continue
    try:k,y,x,z=l.split()[:4];z=float(z)
    except:continue
    if z>=200:rows.append([k,y,x,z,l[40:100].strip(),l[100:].strip()])
a=pd.DataFrame(rows,columns=['id','lat','lon','elev','name','years'])
print(a.to_string(index=False)[:5000])
a.to_csv(out/'inventory.csv',index=False)
for path in ['access/by-year/2025/','access/by-station/','access/by-year/2026/','doc/']:
    try:
        r=requests.get(base+path,timeout=25);print(path,r.status_code,r.text[:120])
        print([l[:190] for l in r.text.splitlines() if 'RJTS' in l or ('doc/'==path and 'href' in l)][:20])
    except Exception as e:print(e)
