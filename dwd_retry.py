import pandas as pd,numpy as np,requests as r,io,re,zipfile,concurrent.futures as cf
from pathlib import Path
from scipy.spatial import cKDTree
import sys
sys.path.insert(0,'frozen')
from scripts.mci_pilot import load_climatology,point_layers
Path('out').mkdir(exist_ok=True)
base='https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/'
d=pd.read_csv('inv/dwd.csv',dtype={'key':str})
d['name']=d.name.str.strip()
catalog={}
for kind in ['visibility','air_temperature','precipitation','weather_phenomena']:
 html=Path('inv/'+kind+'.html').read_text()
 catalog[kind]={}
 for f,key,a,b in re.findall(r'(stundenwerte_[A-Z0-9]+_(\d{5})_(\d{8})_(\d{8})_hist.zip)',html):
  catalog[kind].setdefault(key,set()).add((f,int(a),int(b)))
 print('ARCHIVES',kind,len(catalog[kind]),list(catalog[kind].items())[:1])
def getfile(kind,key,year):
 a,b=year*10000+101,year*10000+1231
 candidates=[f for f,start,end in catalog[kind].get(key,[]) if start<=a and end>=b]
 return sorted(candidates)[0] if candidates else None
# Choose year using joint archive availability before outcomes.
def candidates(year):
 q=d[(d.begin<=year*10000+101)&(d.end>=year*10000+1231)].copy()
 for kind in ['visibility','air_temperature','precipitation']:
  q[kind]=[getfile(kind,k,year) for k in q.key]
 return q.dropna(subset=['visibility','air_temperature','precipitation'])
def triples(q):
 if len(q)<3:return 0
 x,y=np.radians(q.x),np.radians(q.y)
 xyz=np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]
 a=cKDTree(xyz).sparse_distance_matrix(cKDTree(xyz),2*np.sin(125/12742),output_type='coo_matrix').tocsr()
 a.data[:]=1;a.setdiag(0)
 return round((a@a@a).diagonal().sum()/6)
years=range(1950,2026)
year=max(years,key=lambda y:(triples(candidates(y)),len(candidates(y)),-y))
d=candidates(year)
print('YEAR',year,len(d),triples(d))
d['yr']=year
d['key']='DWD'+d.key
d.to_csv('out/pool.csv',index=False)
# Read original archives and metadata. Require station metadata covering full year.
def load_archive(kind,f):
 res=r.get(base+kind+'/historical/'+f,timeout=90);res.raise_for_status()
 z=zipfile.ZipFile(io.BytesIO(res.content))
 fn=next(n for n in z.namelist() if n.startswith('produkt_'))
 g=pd.read_csv(z.open(fn),sep=';',encoding='latin1',skipinitialspace=True,na_values=[-999,-999.0],low_memory=False)
 g.columns=g.columns.str.strip()
 t=pd.to_datetime(g.MESS_DATUM.astype(str),format='%Y%m%d%H',errors='coerce')
 g=g.set_index(t).sort_index()
 g=g[(g.index.year==year)&~g.index.duplicated()]
 geo=[n for n in z.namelist() if n.lower().startswith('metadaten_geographie')]
 return g,z,geo
def read_station(row):
 try:
  v,z,geo=load_archive('visibility',row.visibility)
  # DWD geography product metadata; parse semicolon fields from archive.
  if not geo:raise ValueError('no geography metadata')
  meta=pd.read_csv(z.open(geo[0]),sep=';',encoding='latin1',skipinitialspace=True)
  meta.columns=meta.columns.str.strip()
  print('GEO',row.key,meta.columns.tolist(),meta.tail(1).to_dict('records'),flush=True)
  valid=meta[(pd.to_numeric(meta.von_datum,errors='coerce').fillna(0)<=year*10000+101)&(pd.to_numeric(meta.bis_datum,errors='coerce').fillna(99999999)>=year*10000+1231)]
  if len(valid)!=1:raise ValueError('station relocation or metadata gap')
  loc=valid.iloc[0]
  delta=111*np.hypot(loc['Geogr.Breite']-row.y,(loc['Geogr.Laenge']-row.x)*np.cos(np.radians(row.y)))
  if delta>0.5 or row.sep-delta<=10 or abs(loc.Stationshoehe-row.z)>50:raise ValueError('coordinate or elevation discrepancy')
  t,_,_=load_archive('air_temperature',row.air_temperature)
  p,_,_=load_archive('precipitation',row.precipitation)
  print('COLUMNS',row.key,v.columns.tolist(),t.columns.tolist(),p.columns.tolist(),flush=True)
  g=pd.concat([v.V_VV.rename('vis'),t.RF_TU.rename('rh'),p.R1.rename('rain')],axis=1)
  g=g[g.vis.ge(0)&g.rh.between(0,100)&g.rain.eq(0)]
  # low visibility in saturated, nonprecipitating air
  g['fog']=g.vis.lt(1000)&g.rh.ge(95)
  g=g[g.rh.notna()]
  ww=getfile('weather_phenomena',row.key[3:],year)
  if ww:
   try:
    w,_,_=load_archive('weather_phenomena',ww)
    print('WW',row.key,w.columns.tolist(),flush=True)
    if 'WW' in w:g['ww']=pd.to_numeric(w.WW,errors='coerce').reindex(g.index)
   except Exception as e:print('OPTIONAL_WW',row.key,repr(e))
  g['x']=loc['Geogr.Laenge'];g['y']=loc['Geogr.Breite'];g['z']=loc.Stationshoehe;g['sep']=row.sep-delta
  from datetime import datetime
  tt=g.index
  angle=2*np.pi/365*(tt.dayofyear-1+(tt.hour-12)/24)
  eq=229.18*(.000075+.001868*np.cos(angle)-.032077*np.sin(angle)-.014615*np.cos(2*angle)-.040849*np.sin(2*angle))
  dec=.006918-.399912*np.cos(angle)+.070257*np.sin(angle)-.006758*np.cos(2*angle)+.000907*np.sin(2*angle)-.002697*np.cos(3*angle)+.00148*np.sin(3*angle)
  ha=np.radians((tt.hour*60+eq+4*loc['Geogr.Laenge'])/4-180)
  lat=np.radians(loc['Geogr.Breite'])
  g=g[np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha)>0]
  g['id']=row.key;g['t']=g.index
  return g,meta
 except Exception as e:print('STATIONFAIL',row.key,repr(e),flush=True);return None,None
old=pd.read_csv('first/raw_hours.csv.gz',dtype={'id':str})
d=d[~d.key.isin(old.id)].copy()
with cf.ThreadPoolExecutor(6) as pool:
 results=list(pool.map(read_station,d.itertuples()))
# Keep unmodified data for subsequent relocation audit.
frames=[g for g,m in results if g is not None and len(g)]
pd.concat([old]+frames,ignore_index=True).to_csv('out/raw_hours.csv.gz',index=False)
for row,(g,m) in zip(d.itertuples(),results):
 if m is not None:m.to_csv('out/geo_'+row.key+'.csv',index=False)
print('STATIONS_DATA',old.id.nunique(),len(frames))
