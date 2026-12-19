import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
regions=dict(NortheastUS=(40,47.5,-78,-68,120),MidAppalachia=(39.01,42,-82,-78.01,200),BlackHills=(43,46,-105,-102,850),Ozarks=(35,38.9,-94.8,-90,200),AdirondackWest=(42.01,45,-80,-78.01,120),CoastRanges=(35,41.99,-124.5,-121.51,100),SCalifornia=(32,34.99,-120,-115,150),PacificNW=(42,49,-125,-123.01,100),Alaska=(58,66,-155,-134,150),CanadianEast=(47.51,52,-68,-54,100),MexicoCentral=(18,23,-105,-97,1600),KoreanPeninsula=(34,42,125,130,50),JapanCentral=(34,38.49,135,141,50),TohokuHokkaido=(38.5,45.6,139,146,50),JapanWest=(31,35.9,129.5,134.99,50),ChinaCentral=(27,34,109,119,200),ChinaNorth=(34.01,42,110,119,200),ChinaSW=(23,33,98,108.99,600),ChinaNE=(42.01,50,119,134,200),Taiwan=(22,25.5,120,122,150))
hist=hist[(hist.END>=20241201)&(hist.BEGIN<=20230201)].rename(columns={'LAT':'y','LON':'x','ELEV(M)':'z','STATION NAME':'name'})
hist['key']=hist.USAF+hist.WBAN
parts=[]
for name,(l,h,w,e,z) in regions.items():
 a=hist[hist.y.between(l,h)&hist.x.between(w,e)&(hist.z>=z)].sort_values('z',ascending=False).drop_duplicates(['x','y']).head(300)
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
