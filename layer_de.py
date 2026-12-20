import numpy as np,pandas as pd,requests,re,io
from scipy.spatial import cKDTree
from pathlib import Path
Path('out').mkdir(exist_ok=True)
prior=pd.concat([pd.read_csv('old/'+k+'.csv',dtype={'key':str}) for k in ['baseline','prior']]).drop_duplicates('key')
assert len(prior)==6196
prior[['key','x','y']].to_csv('prior.csv',index=False)
def xyz(df):
 x,y=np.radians(df.x),np.radians(df.y)
 return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]

root='https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/'
t=[]
for k,v in [('weather_phenomena','WW'),('visibility','VV')]:
 base=root+k+'/historical/'
 ids=re.findall('stundenwerte_'+v+'_(\\d{5})_',requests.get(base).text)
 raw=requests.get(base+v+'_Stundenwerte_Beschreibung_Stationen.txt').content.decode('latin1')
 print(raw[:450],len(ids))
 for line in raw.splitlines()[2:]:
  b=line.split()
  if b and b[0] in ids:t.append([b[0],v,int(b[1][:4]),int(b[2][:4]),float(b[3]),float(b[4]),float(b[5])])
d=pd.DataFrame(t,columns='id var yr end z y x'.split())
d=d[d.groupby('id')['var'].transform('nunique')==2].drop_duplicates('id')
d['sep']=12742*np.arcsin(cKDTree(xyz(prior)).query(xyz(d))[0]/2)
print('DWD',len(d),d[(d.z>=300)&(d.sep>10)].to_string(index=False)[:1500])
u='https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ogd-smn_meta_parameters.csv'
f=requests.get(u);print('CH',f.status_code,[k[:200] for k in f.content.decode('latin1').splitlines() if 'visibility' in k.lower()][:10])
