import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
regions=dict(AlpsW=(44,47.6,4.8,9.99,180),AlpsE=(44.51,48.4,10,16.5,180),Jura=(46.61,49,4,9.99,120),Bohemia=(48.41,51.2,10,18,160),Harz=(50,52.5,6,10,100),Wales=(50,54.99,-6,-1,40),Ireland=(51,55.5,-11,-6.1,30),Balkans=(39,42,19,25.9,80),Greece=(35,39,19,27,40),BlackSea=(40,43,27,42,20),NorwayS=(58,63,4,10,5),NorwayN=(63.01,71,10,31,5),Sweden=(61,69,15,23,100),Iceland=(63,67,-25,-13,1),UralN=(59,66,55,65,100),RussiaFar=(42,51,130,143,20),Sakhalin=(45,55,143,157,5),Baikal=(49,57,106,119,250),Gansu=(33,40,95,105,550),ChinaSE=(23,30,108,121,70),Taiwan=(21.8,25.5,119,122.2,10),IndiaS=(8,19,73,79,150),IndiaNE=(22,28,88,97,50),Pakistan=(30,37,67,75,150),IranN=(35,39,47,59,100),TurkeyW=(36,42,26,35,30),Vietnam=(12,23,102,109,60),JapanWest=(31,37,129,136,10),JapanEast=(34,41,136,142,10),Hokkaido=(41,46,139,146,5),PacificNW=(41,49,-125,-116,10),California=(32,41,-125,-115,40),Arizona=(31,37,-115,-106,300),Utah=(37,42,-114,-105,500),Wyoming=(42,49,-116,-103,500),AppSouth=(32,38,-87,-78,80),AppNorth=(38,43,-82,-73,80),Northeast=(43,48,-76,-66,30),BCcoast=(48,56,-131,-118,5),Alberta=(49,56,-118,-112,300),AlaskaCoast=(54,62,-166,-130,1),CentralAm=(8,18,-95,-82,100),AndesS=(-46,-33,-74,-67,50),Patagonia=(-55,-46,-75,-67,30),BrazilE=(-24,-14,-49,-38,180),Cape=(-35,-29,17,27,40),EastAfrica=(-12,0,28,40,300),NewGuinea=(-11,0,131,155,50),NZ=(-47,-38,166,178,1),Tasmania=(-44,-40,144,149,10))
hist=hist[(hist.END>=20241201)&(hist.BEGIN<=20230201)].rename(columns={'LAT':'y','LON':'x','ELEV(M)':'z','STATION NAME':'name'})
hist['key']=hist.USAF+hist.WBAN
prior=pd.read_csv('results/persist_exclusions.csv',dtype={'key':str})
assert len(prior)==707
prev=pd.read_csv('old/baseline.csv',dtype={'key':str})
prior=pd.concat([prior,prev]).drop_duplicates('key')
print('excluded',len(prior))
prior[['key','x','y']].to_csv('prior.csv',index=False)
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
