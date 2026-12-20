import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
regions=dict(Pontic=(40,42.5,35,42,350),Taurus=(36,39,29,37,500),Anatolia=(37,39.99,37.01,44,650),Zagros=(29,36.99,45,52,700),Alborz=(35,38,52.01,60,500),Caucasus=(39,44,44.01,49,450),Himalaya=(26,34,75,92,500),Ghats=(8,19,72,79,400),Ethiopia=(5,15,35,42,800),Atlas=(29,36, -10,6,400),Mexico=(18,22,-104,-96,850),SierraMadre=(22.01,29,-108,-99,800),Colombia=(2,8,-78,-72,700),CentralAmerica=(9,17,-92,-82,450),Annam=(11,22,101,109,400),Sumatra=(-6,5,95,105,400),Brazil=(-26,-19,-50,-40,650),Andes=(-18,-7,-78,-68,1200),Drakensberg=(-32,-25,26,31,900),Highveld=(-30,-24,22,25.99,900))
hist=hist[(hist.END>=20241201)&(hist.BEGIN<=20230201)].rename(columns={'LAT':'y','LON':'x','ELEV(M)':'z','STATION NAME':'name'})
hist['key']=hist.USAF+hist.WBAN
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
d=d.drop_duplicates('key');assert d.key.is_unique
d.to_csv('baseline.csv',index=False)
