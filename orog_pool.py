import glob
import pandas as pd,numpy as np,requests as r,io,concurrent.futures as cf,os,sys
os.makedirs('out',exist_ok=True)

hist=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=50).content),dtype={'USAF':str,'WBAN':str})
hist=hist[(hist.END>=19401201)&(hist.BEGIN<=20250131)].rename(columns={'LAT':'y','LON':'x','ELEV(M)':'z','STATION NAME':'name'})
hist['key']=hist.USAF+hist.WBAN
from scipy.spatial import cKDTree
prior=pd.concat([pd.read_csv('old/'+k+'.csv',dtype={'key':str}) for k in ['baseline','prior']]).drop_duplicates('key')
print('excluded',len(prior))
prior[['key','x','y']].to_csv('prior.csv',index=False)
def xyz(df):
 x,y=np.radians(df.x),np.radians(df.y)
 return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]
d=hist[hist.z.between(30,6000)&hist.y.between(-65,70)&hist.x.between(-179,179)&~hist.key.isin(prior.key)].copy()
d['sep']=12742*np.arcsin(cKDTree(xyz(prior)).query(xyz(d))[0]/2)
d=d[d.sep>5].sort_values(['z','key'],ascending=[False,True]).drop_duplicates(['x','y']).drop_duplicates('key')

d=d[['key','x','y','z','name','CTRY','sep','BEGIN','END']].copy()
print('INVENTORY',len(prior),len(d),d.sep.min())

d=d[d.z>=300]
d.to_csv('out/s.csv',index=False)

inv=pd.read_csv(io.BytesIO(r.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-inventory.csv',timeout=90).content),dtype={'USAF':str,'WBAN':str})
inv['key']=inv.USAF+inv.WBAN
inv=inv[inv.key.isin(d.key)&(inv.YEAR>=1940)]
inv=inv[(inv.iloc[:,3:15]>=30).sum(axis=1)>=10]

inv.to_csv('out/i.csv',index=False)
a=d.merge(inv,on='key')
print(a[a.sep>10].groupby(['CTRY','YEAR']).size().groupby(level=0).max().nlargest(30))
import xarray as xr
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1',chunks=None,storage_options={'token':'anon'})
print(list(ds.data_vars),ds.time.values[[0,-1]])
for folder,prefix in [('visibility','VV'),('weather_phenomena','WW')]:
 url=f'https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/{folder}/historical/'
 import re
 a=r.get(url,timeout=30)
 for file in re.findall('href="([^"]*Beschreibung_Stationen.txt)"',a.text):
    b=r.get(url+file,timeout=30)
    open('out/'+prefix+'.txt','wb').write(b.content)
    print(b.content[:350])
