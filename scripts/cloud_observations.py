from pathlib import Path
import requests,numpy as np,netCDF4 as nc, json
from bs4 import BeautifulSoup
from urllib.parse import urljoin
out=Path("audit")
out.mkdir(exist_ok=True)
api='https://cloudnet.fmi.fi/api/'
def get(url,**params):
    r=requests.get(url,params=params,timeout=35)
    r.raise_for_status()
    return r
url='https://www-lidar.nies.go.jp/AD-Net/'
try:
    html=BeautifulSoup(get(url).content,'html.parser')
    for e in html.select('frame, a')[:20]:
        u=urljoin(url,e.get('src') or e.get('href'))
        print(u)
        if e.name=='frame':
            h=BeautifulSoup(get(u).content,'html.parser')
            print([a.get('href') for a in h.select('a')][:35])
except Exception as e: print(e)
sites=get(api+'sites').json()
print(sites[0])
high=[s for s in sites if (s.get('altitude') or 0)>=500]
print([s['id'] for s in high])
(out/'high.json').write_text(json.dumps(high))
records=[]
for s in high:
    try:
        files=get(api+'files',site=s['id'],product='classification',dateFrom='2024-05-01',dateTo='2025-10-31').json()
        files=[f for f in files if 5<=int(f['measurementDate'][5:7])<=10]
        print(s['id'],len(files))
        if not files: continue
        f=files[len(files)//2]
        with nc.Dataset('file',memory=get(f['downloadUrl']).content) as d:
            print(list(d.variables))
            if 'cloud_base_height_agl' in d.variables: print(d['cloud_base_height_agl'])
            print(str(getattr(d,'source',''))[:200])
            records.append(dict(site=s['id'],days=len(files),url=f['downloadUrl'],source=getattr(d,'source','')))
    except Exception as e:print(s['id'],str(e)[:160])
(out/'coverage.json').write_text(json.dumps(records))
