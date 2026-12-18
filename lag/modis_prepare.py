from pathlib import Path
import pandas as pd,numpy as np,json,base64,zlib
d=pd.read_csv('lag/slope.csv').merge(pd.read_csv('lag/coords.csv'),on='pixel',validate='1:1').sort_values('pixel')
dates=sorted(set(f'A{y}{i:03d}' for y in [2024,2025,2026] for i in range(1,242 if y==2026 else 366,8)))
V=np.zeros((len(dates),len(d),2),dtype='<i2');Q=np.zeros_like(V,dtype='uint8');ledger=[]
for f in sorted(Path('modis').glob('*.json')):
 p=json.loads(f.read_text());site=int(f.name[:6]);sel=(d.pixel==15586) if 'extra' in f.name else ((d.site==site)&(d.pixel!=15586));g=d[sel]
 x=6371007.181*np.radians(g.lon)*np.cos(np.radians(g.lat));y=6371007.181*np.radians(g.lat)
 c=np.floor((x-float(p['xllcorner']))/p['cellsize']).astype(int)
 r=p['nrows']-1-np.floor((y-float(p['yllcorner']))/p['cellsize']).astype(int)
 ok=r.between(0,p['nrows']-1)&c.between(0,p['ncols']-1);sel=sel&d.pixel.isin(g.pixel[ok]);r,c=r[ok],c[ok]
 assert ok.all(),f
 assert len(p["subset"])==len(set((rec["modis_date"],rec["band"]) for rec in p["subset"]))
 assert len(p["subset"])==4*len(set(rec["modis_date"] for rec in p["subset"]))
 for rec in p['subset']:
  name=rec['band'];t=dates.index(rec['modis_date']);j=int('Night' in name)
  z=np.array(rec['data'])[r*p['ncols']+c]
  if name.startswith('QC'):Q[t,sel,j]=z
  else:
   V[t,sel,j]=z
   ledger.append(('extra' in f.name,site,rec['modis_date'],j,rec['proc_date'],rec['tile']))
L=pd.DataFrame(ledger,columns='extra site date night proc tile'.split());print(L.groupby('site').size())
assert not L.duplicated(['extra','site','date','night']).any()
valid=(V>12000)&(V<17500)&((Q&3)<=1)&((Q>>6)<=1)
print('valid',valid.mean((0,1)))
Z=np.where(valid,V,0).astype('<i2')
prod=np.zeros((len(dates),3,2),dtype='<i4')
assert len(L)==4*len(dates)*2
for i,row in L.groupby(['site','date','night'],as_index=False).proc.max().iterrows():prod[dates.index(row.date),sorted(d.site.unique()).index(row.site),row.night]=int(str(row.proc)[:7])
data=dict(dates=dates,pixels=d.pixel.tolist(),sites=sorted(map(int,d.site.unique())),proc=prod.tolist(),values=base64.b64encode(zlib.compress(Z.tobytes())).decode())
Path('lag/modis.json').write_text(json.dumps(data,separators=(',',':')))
L.to_csv('modis_ledger.csv',index=False)
