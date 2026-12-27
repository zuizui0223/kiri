import pandas as pd,requests,io
from pathlib import Path
out=Path('out');out.mkdir(exist_ok=True)
r=requests.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=90);r.raise_for_status()
d=pd.read_csv(io.BytesIO(r.content),dtype={'USAF':str,'WBAN':str})
d=d[d.LAT.between(22,40)&d.LON.between(95,130)&(d.CTRY!='JA')&(d.END>=20240501)&d.ICAO.notna()].copy()
d['id']=d.USAF+d.WBAN
d=d.rename(columns={'LAT':'lat','LON':'lon','ELEV(M)':'elev','STATION NAME':'name','ICAO':'station'})
d=d.sort_values('END').drop_duplicates('station',keep='last')
d[['id','station','name','lat','lon','elev','CTRY']].to_csv(out/'inventory.csv',index=False)
print(d.groupby('CTRY').size())
c=pd.DataFrame(requests.get('https://cloudnet.fmi.fi/api/sites',timeout=60).json())
print(c[c.longitude.between(70,170)&c.latitude.between(5,52)][['id','latitude','longitude','altitude']])
c.to_csv(out/'lidar.csv',index=False)
