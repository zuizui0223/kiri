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
import csv,concurrent.futures
sites=['granada','laquila','maido','munich','potenza','schneefernerhaus','troll']
def inventory(site):
    fs=get(api+'files',site=site,product='classification',dateFrom='2024-05-01',dateTo='2025-10-31').json()
    return [(site,f) for f in fs if 5<=int(f['measurementDate'][5:7])<=10]
def fetch(pair):
    site,f=pair
    try: return site,f,get(f['downloadUrl']).content
    except Exception as e:print(site,str(e)[:130]);return site,f,None
records=[]
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    files=sum(pool.map(inventory,sites),[])
    manifest=sorted((s,f['measurementDate'],f['downloadUrl']) for s,f in files)
    with open(out/'manifest.csv','w') as h:
        w=csv.writer(h);w.writerow(['site','date','url']);w.writerows(manifest)
    selected={}
    for s,f in sorted(files,key=lambda p:(abs(int(p[1]['measurementDate'][-2:])-15),p[1]['measurementDate'])):
        selected.setdefault((s,f['measurementDate'][:7]),(s,f))
    for s,f,b in pool.map(fetch,list(selected.values())):
        if b is None: continue
        with nc.Dataset('profile',memory=b) as d:
            if 'cloud_base_height_agl' not in d.variables: continue
            v=d['cloud_base_height_agl']
            assert v.units=='m'
            a=v[:].compressed()
            a=a[np.isfinite(a)&(a>=0)]
            records.append([s,f['measurementDate'],float(np.ma.median(d['altitude'][...])),len(v),len(a),int((a<=2000).sum()),str(getattr(d,'source','unknown')).replace('\n',' | '),f['downloadUrl']])
with open(out/'profiles.csv','w') as h:
    w=csv.writer(h);w.writerow('site date elevation profiles valid_base low_base source url'.split());w.writerows(records)
print(len(files),len(selected),len(records))
assert len(records)>0
