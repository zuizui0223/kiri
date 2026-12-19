import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
regions=dict(Harz=(49,52.5,6,12,450),Sudetes=(49,51.6,12.01,17.6,500),Carpathians=(45,49.9,17.61,26.7,700),Balkans=(40,44.99,18,26.7,700),Scotland=(55,58.8,-6,-2,300),Iberia=(39,43.5,-8,1,800),Anatolia=(37,41.7,29,41,1000),Caucasus=(41.71,44.9,39,49,700),Korea=(34,38.6,126,129.7,250),Rockies=(36,41,-109,-104,2000),Appalachia=(34,39,-84,-78,550),NewEngland=(42,46,-74,-69,400),Andes=(-20,1,-80,-65,2000),Drakensberg=(-32,-25,26,31,1200),Taihang=(34,41,110,116,800),Yunnan=(23,30,98,105,1200),Cascades=(42,49,-123,-119,700))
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
print(d[d.strict][['area','key','name','z']].to_string(index=False))
d.to_csv('baseline.csv',index=False)
