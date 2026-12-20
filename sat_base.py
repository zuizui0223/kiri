import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
regions=dict(Cantabria=(42,44,-9,-2,250),Pyrenees=(42,43.5,-1.99,3.5,300),Iberian=(39,41.99,-9,1,500),Betic=(36,38.99,-6,-1,300),MassifCentral=(43.51,46.6,1,4.8,350),Apennines=(40,44.5,10,16,300),Calabria=(37,39.99,13,17,240),Scotland=(55,59,-6,-2,120),Scandes=(59,65,6,15,200),Urals=(51,59,55,61,250),Altai=(48,53,82,91,450),TienShan=(40,44,69,81,600),Pamir=(36,39.99,66,75,700),Sayan=(50,55,91.01,106,500),Mongolia=(45,49.99,90,110,900),BalkanAnatolia=(38,41.9,26,34.95,400),IranEast=(28,34.99,53,61,700),Balochistan=(26,33.9,62,71,600),Ecuador=(-5,1.99,-81,-76,700),Chile=(-38,-24,-72,-64,600),Argentina=(-34,-24,-63.99,-60,450),Sulawesi=(-5,2,118,125,200),Luzon=(14,19,119,123,180),TaiHighlands=(15,21,97,100.99,250),Kenya=(-4,4,34,39,900),AusAlps=(-38,-32,146,151,450),AusNorth=(-31.99,-25,149,153,350),NZSouth=(-46,-40,166,174,150),NZNorth=(-40,-36,174,178,200),Madagascar=(-23,-13,45,49,500))
hist=hist[(hist.END>=20241201)&(hist.BEGIN<=20230201)].rename(columns={'LAT':'y','LON':'x','ELEV(M)':'z','STATION NAME':'name'})
hist['key']=hist.USAF+hist.WBAN
prior=pd.concat([pd.read_csv(p,dtype={'key':str}) for p in glob.glob('results/range_points_*.csv')]).drop_duplicates('key')
assert len(prior)==193
hist=hist[~hist.key.isin(prior.key)]
for b in prior.itertuples():
 hist=hist[np.hypot((hist.x-b.x)*111*np.cos(np.radians(b.y)),(hist.y-b.y)*111)>10]
parts=[]
for name,(l,h,w,e,z) in regions.items():
 a=hist[hist.y.between(l,h)&hist.x.between(w,e)&(hist.z>=z)].sort_values('z',ascending=False).drop_duplicates(['x','y']).head(100)
 parts.append(a.assign(area=name))
d=pd.concat(parts,ignore_index=True)[['area','key','x','y','z','name']]
from pathlib import Path
from scripts.mci_pilot import load_climatology,point_layers
files=sorted(glob.glob('acc/**/*npz',recursive=True))
print(files)
with np.load(files[0]) as f:print(f.files,[(k,f[k].shape) for k in f.files if k!='meta'])
for f in files:
 p=Path(f)
 print(p.name)
 if p.parent!=Path('acc'):p.rename('acc/'+p.name)
cl=load_climatology('acc')
v=point_layers(cl,*[d[k].values for k in ['x','y','z']])
for k in ['cif_annual','cif_day','cif_night','below_lowest_level_share']:d[k]=v[k]
d['strict']=(d.below_lowest_level_share==0)&np.isfinite([w for k,w in v.items() if k.startswith('cif_') and k!='cif_dry']).all(0)
print(d.groupby('area').strict.agg(['sum','size']))
d=d.drop_duplicates('key').drop_duplicates(['x','y']);assert d.key.is_unique
d.to_csv('baseline.csv',index=False)
