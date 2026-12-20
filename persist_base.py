import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
regions=dict(RockiesN=(45,49,-117,-109,700),RockiesS=(35,40,-109,-104,1200),Cascades=(42,49,-123,-119,250),Sierra=(35,41,-122,-117,450),GreatBasin=(37,42,-116,-110,900),Appalachia=(35,41,-84,-77,350),NewEngland=(42,47,-74,-69,200),BC=(49.01,55,-127,-115,300),MexicoC=(17,22,-103,-96,800),MexicoN=(22.01,30,-109,-99,750),Colombia=(2,11,-78,-72,550),Peru=(-17,-5.1,-79,-69,700),Bolivia=(-22,-12,-69,-63,900),BrazilS=(-30,-20,-53,-42,500),Caucasus=(40,45,39,49,350),Carpathians=(45,50,20,27,350),Dinaric=(42,46,14,19.99,300),Bulgaria=(41.91,44.99,22,28,300),AnatoliaE=(37,40,35,44,600),IranW=(29,38,45,52,600),Himalaya=(26,34,72,93,600),Yunnan=(22,29,98,105,700),Sichuan=(29.01,34,100,108,500),Tibet=(28,35,83,97,2500),ChinaN=(34.1,41,105,115,500),Korea=(34,39,126,130,120),JapanN=(37,44,138,145,100),JapanS=(32,36.99,130,140,150),Sumatra=(-6,5,95,106,200),Java=(-9,-6,106,115,200),SumatraEast=(1,7,115,119,100),AfricaS=(-34,-25,25,32,500),Ethiopia=(5,14,35,42,900),Atlas=(29,36,-9,3,350),Norway=(65.1,70,12,22,150),Alaska=(58,66,-155,-135,100))
hist=hist[(hist.END>=20241201)&(hist.BEGIN<=20230201)].rename(columns={'LAT':'y','LON':'x','ELEV(M)':'z','STATION NAME':'name'})
hist['key']=hist.USAF+hist.WBAN
prior=pd.concat([pd.read_csv(p,dtype={'key':str}) for p in glob.glob('results/range_points_*.csv')]).drop_duplicates('key')
assert len(prior)==193
prev=pd.read_csv('old/baseline.csv',dtype={'key':str})
prior=pd.concat([prior,prev]).drop_duplicates('key')
print('excluded',len(prior))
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
