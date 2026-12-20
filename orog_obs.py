import pandas as pd,requests,io,zipfile,re,time,os,concurrent.futures as cf
os.makedirs('out',exist_ok=True)
d=pd.read_csv('dem/sites.csv',dtype={'key':str})
d=d[d.ok]
def get(url):
 for i in range(4):
    try:
        a=requests.get(url,timeout=(8,45))
        a.raise_for_status()
        return a
    except Exception:
        if i==3:raise
        time.sleep(i+1)
for folder in ['visibility','precipitation','air_temperature','weather_phenomena']:
 url=f'https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/{folder}/historical/'
 files=re.findall('href="([^"]+zip)"',get(url).text)
 print(folder,len(files),files[:1])
 def read(key):
    paths=[f for f in files if '_'+key+'_' in f and f.split('_')[-3][:4]<='2010' and f.split('_')[-2][:4]>='2010']
    if not paths:return None
    z=zipfile.ZipFile(io.BytesIO(get(url+paths[-1]).content))
    f=next(f for f in z.namelist() if f.startswith('produkt'))
    a=pd.read_csv(z.open(f),sep=';',encoding='latin1',low_memory=False)
    a.columns=a.columns.str.strip()
    a['key']=key
    a['src']=paths[-1]
    return a[a.MESS_DATUM.astype(str).str.startswith('2010')]
 with cf.ThreadPoolExecutor(4) as pool:
    res=[x for x in pool.map(read,d.key) if x is not None]
 if res:
    a=pd.concat(res)
    print(folder,a.key.nunique(),len(a),list(a.columns),a.MESS_DATUM.astype(str).str[-2:].value_counts().to_dict())
    a.to_csv(f'out/{folder}.csv.gz',index=False)
assert os.path.exists('out/visibility.csv.gz')