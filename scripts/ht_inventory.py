import requests,io,pandas as pd
from pathlib import Path
Path('out').mkdir(exist_ok=True)
for url in ['https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv','https://noaa-global-hourly-pds.s3.amazonaws.com/isd-history.csv']:
 try:
  r=requests.get(url,timeout=45);r.raise_for_status()
  h=pd.read_csv(io.BytesIO(r.content),dtype=str)
  h['z']=pd.to_numeric(h['ELEV(M)'],errors='coerce')
  h=h[(h.z>=300)&h.CTRY.isin(['JA','TW'])&(h.END>='20120101')&(h.BEGIN<='20141231')]
  print(h.to_string(index=False))
  break
 except Exception as e:print(e)
codes=set('47590 47592 47610 47612 47617 47618 47620 47622 47623 47624 47629 47637 47638 47639 47640 47641 47690 47740 46691 46693 46753 46755 46765 46761 46759 46754'.split())
if 'h' in globals():
 codes.update(h.USAF.str[:5])
for code in sorted(codes):
 for year in [2012,2014]:
  try:
   url=f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{code}099999.csv'
   r=requests.get(url,timeout=30);r.raise_for_status()
   d=pd.read_csv(io.BytesIO(r.content),low_memory=False)
   q=d[d.DATE.str[11:16].isin(['00:00','06:00'])]
   print('SITE',code,year,d.NAME.iloc[0],*d.iloc[0][['LATITUDE','LONGITUDE','ELEVATION']].values,len(q),q.REPORT_TYPE.value_counts().to_dict(),q[[c for c in ['VIS','MW1','AW1'] if c in q]].count().to_dict())
   Path(f'out/{code}-{year}.csv').write_bytes(r.content)
  except Exception as e:print(str(e)[:100])
