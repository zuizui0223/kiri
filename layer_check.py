import pandas as pd,requests,io
from pathlib import Path
Path('out').mkdir(exist_ok=True)
a=pd.read_csv('in/baseline.csv',dtype={'key':str})
print(a[a.yr.isin([2011,2021])].groupby(['yr','CTRY']).size().nlargest(25))
print(a[(a.yr.isin([2011,2021]))&(a.z>=300)][['key','CTRY','name','x','y','z','yr']].to_string(index=False))
inv=requests.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-inventory.csv').content
print(inv[:470])
print(pd.read_csv(io.BytesIO(inv),dtype=str).tail())
for name,url in [('de','https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/visibility/historical/'),('swiss','https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ogd-smn_meta_stations.csv')]:
 r=requests.get(url,timeout=20)
 print(name,r.status_code,len(r.content),r.content[:600])
 Path('out/'+name).write_bytes(r.content)
