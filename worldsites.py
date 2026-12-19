import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
regions=dict(Sierra=(35,41,-121.5,-118,850),GreatBasin=(36,42,-117.99,-111,1400),Arizona=(31,35.99,-114,-108,1250),NewMexico=(31,35.99,-107.99,-104,1400),UtahRockies=(39,42,-110.99,-109.01,1500),Wyoming=(42.01,45,-111,-105,1600),BC=(49.01,55,-127,-114,500),NewEngland=(42,46,-74,-69,300),Quebec=(46.01,51,-75,-65,200),Korea=(34,38.6,126,129.7,150),Taihang=(34,41,110,116,600),Yunnan=(23,30,98,105,1000),Hengduan=(27,34,95,97.99,1800),Sichuan=(30.01,33.99,98,105,1000),Changbai=(40,46,125,131,250),Honshu=(34,38,136,140,250),Hokkaido=(41,45,140,145,120),Qinling=(31,33.99,105.01,112,450),Shanxi=(38,42,105.01,109.99,900),Guizhou=(24,29,105.01,110,600))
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
for k in ['cif_annual','cif_day','below_lowest_level_share']:d[k]=v[k]
d['strict']=(d.below_lowest_level_share==0)&np.isfinite([w for k,w in v.items() if k.startswith('cif_') and k!='cif_dry']).all(0)
print(d.groupby('area').strict.agg(['sum','size']))
assert d.key.is_unique
d.to_csv('baseline.csv',index=False)
