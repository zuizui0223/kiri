"""Audit NASA GLOBE annual observations, Zenodo 18763550."""
import requests, pandas as pd, io, zipfile, re, pathlib
from pathlib import Path
url='https://zenodo.org/api/records/18763550'
r=requests.get(url,timeout=60);r.raise_for_status()
files=r.json()['files']
print([(f['key'],f['size']) for f in files])
data=[]
def parse(f):
 a=pd.read_csv(f,nrows=2,encoding='latin1')
 print(list(a)[:22])
 def col(*options):
  return next(c for c in a if re.sub('[^a-z0-9]','',c.lower()) in options)
 lat=col('observationlatitude','latitude','lat','globelatitude','observerlatitude','latitudedegrees')
 lon=col('observationlongitude','longitude','lon','globelongitude','observerlongitude','longitudedegrees')
 dt=col('measurementdateutc','date','datetime','observationdate','observationdatetime','dateutc','measurementdate','datetimeutc')
 tm=next((c for c in a if re.sub('[^a-z0-9]','',c.lower()) in ('measurementtimeutc','time','timeutc','observationtime','measurementtime')),None)
 f.seek(0)
 import csv
 reader=csv.reader(io.TextIOWrapper(f,encoding='latin1'))
 keys=next(reader)
 needed=[lat,lon,dt,tm,'Site ID']
 idx=[keys.index(c) for c in needed]
 picked=[]
 for row in reader:
  try:
   if 24<=float(row[idx[0]])<=46 and 122<=float(row[idx[1]])<=147:
    picked.append([row[j] for j in idx])
  except (ValueError,IndexError):continue
 a=pd.DataFrame(picked,columns=needed)
 a=a[pd.to_numeric(a[lat],errors='coerce').between(24,46)&pd.to_numeric(a[lon],errors='coerce').between(122,147)]
 print('box',len(a),a[dt].head(1).tolist(),a[tm].head(1).tolist() if tm else '')
 data.append(pd.DataFrame(dict(site=a['Site ID'],lat=a[lat].astype(float),lon=a[lon].astype(float),ts=a[dt]+(' '+a[tm] if tm else ''))))
from concurrent.futures import ThreadPoolExecutor
def download(x):
 for i in range(3):
  try:
   r=requests.get(x['links']['self'],timeout=180);r.raise_for_status();return r
  except requests.RequestException:
   if i==2:raise
for r in ThreadPoolExecutor(3).map(download,files):
 f=io.BytesIO(r.content)
 if zipfile.is_zipfile(f):
  with zipfile.ZipFile(f) as z:
   print(z.namelist()[:10])
   for k in z.namelist():
    if k.lower().endswith('.csv') and '__MACOSX' not in k:parse(io.BytesIO(z.read(k)))
 else:parse(f)
d=pd.concat(data,ignore_index=True)
print(len(d),d.ts.notna().sum())
d['t']=pd.to_datetime(d.ts,utc=True,errors='coerce',format='mixed')+pd.Timedelta(hours=9)
assert d.t.notna().mean()>.99
d['m']=d.t.dt.month
d['h']=d.t.dt.round('h').dt.hour
d['date']=d.t.dt.date
d=d[d.h.isin([9,15])&d.m.between(5,10)]
rows=[]
for deg in [2,1,0]:
 p=d.groupby([d.lat.round(deg),d.lon.round(deg),'m','date']).h.nunique()
 n=p[p==2].groupby(level=[0,1,2]).size().unstack(fill_value=0).reindex(columns=range(5,11),fill_value=0)
 rows.append(dict(years=len([a for a in data if a is not None]),digits=deg,records=len(d),pairs=int((p==2).sum()),sites=len(n),eligible=int((n.min(axis=1)>=15).sum())))
pairs=d.dropna(subset=['site']).groupby(['site','m','date']).h.nunique()
n=pairs[pairs==2].groupby(level=[0,1]).size().unstack(fill_value=0).reindex(columns=range(5,11),fill_value=0)
rows.append(dict(years=len(data),digits='site',records=len(d),pairs=int((pairs==2).sum()),sites=len(n),eligible=int((n.min(axis=1)>=15).sum())))
print(rows)
Path('obs').mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv('obs/globe.csv',index=False)
