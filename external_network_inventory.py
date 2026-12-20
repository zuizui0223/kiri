import pandas as pd,numpy as np,requests as r,io,re
from scipy.spatial import cKDTree
from pathlib import Path
Path('out').mkdir(exist_ok=True)
prior=pd.concat([pd.read_csv('old/'+k+'.csv',dtype={'key':str}) for k in ['baseline','prior']])
seen=pd.read_csv('last/baseline.csv',dtype={'key':str})
prior=pd.concat([prior,seen[seen.yr.isin([1974,2021])],pd.read_csv('previous/baseline.csv',dtype={'key':str}),pd.read_csv('extra/baseline.csv',dtype={'key':str})]).drop_duplicates('key')
prior=prior.dropna(subset=['x','y'])
def xyz(df):
 x,y=np.radians(df.x),np.radians(df.y)
 return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]
def screen(d,label):
 d=d.dropna(subset=['x','y','z']).copy()
 d['sep']=12742*np.arcsin(cKDTree(xyz(prior)).query(xyz(d))[0]/2)
 print('NETWORK',label,len(d),sum(d.z>=300),sum((d.z>=300)&(d.sep>10)))
 d=d[(d.z>=300)&(d.sep>10)].copy()
 print(d.to_string(index=False)[:15000])
 d.to_csv('out/'+label+'.csv',index=False)
 return d
root='https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/'
url=root+'visibility/historical/'
res=r.get(url+'VV_Stundenwerte_Beschreibung_Stationen.txt',timeout=60);res.raise_for_status()
print('DWDHEADER',res.text[:700])
rows=[]
for l in res.content.decode('latin1').splitlines()[2:]:
 p=l.split(maxsplit=6)
 try:rows.append([p[0],int(p[1]),int(p[2]),float(p[3]),float(p[4]),float(p[5]),p[6]])
 except (ValueError,IndexError):pass
d=screen(pd.DataFrame(rows,columns=['key','begin','end','z','y','x','name']).drop_duplicates(['key','x','y']),'dwd')
# Save archive listings for later exact date selection.
for k in ['visibility','air_temperature','precipitation','weather_phenomena']:
 a=r.get(root+k+'/historical/',timeout=60)
 print('DWD',k,a.status_code,len(a.content))
 Path('out/'+k+'.html').write_text(a.text)
api='https://dataset.api.hub.geosphere.at/v1/station/historical/synop-v1-1h'
a=r.get(api+'/metadata',timeout=60)
print('AUSTRIA',a.status_code,a.text[:4500])
if a.ok:
 import json
 j=a.json();Path('out/austria.json').write_text(a.text)
 print('AKEYS',list(j),str(j.get('stations',[]))[:2500])
