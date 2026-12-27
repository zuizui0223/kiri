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
def get(pair):
    k,y=pair
    for path in [f'access/by-year/{y}/GHCNh_{k}_{y}.psv',f'access/by-year/{y}/GHCNh_{k}_{y}.parquet',f'access/by-station/GHCNh_{k}_por.psv']:
        try:
            r=requests.get(base+path,timeout=45);r.raise_for_status()
            if r.content.startswith(b'PAR1'):continue
            t=r.text.splitlines()
            if '|' not in t[0]:continue
            print(k,path,len(t),t[0][:220],t[-1][:100])
            if k=='JAI0000RJTS':print(t[0][:3500],t[-1][:1800])
            (out/(k+'-'+str(y)+'.psv')).write_bytes(r.content)
            return
        except Exception as e:print(str(e)[:180])
with ThreadPoolExecutor(3) as pool:list(pool.map(get,[(k,y) for k in a.id if k.startswith('JAI') for y in [2025,2026]]))
