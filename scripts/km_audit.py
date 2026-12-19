from pathlib import Path
import requests,io,pandas as pd
Path('out').mkdir(exist_ok=True)
for code in [47818,47821,47814,47824,47829,47830]:
 for year in [2008,2013,2024]:
  for root in ['https://noaa-global-hourly-pds.s3.amazonaws.com','https://www.ncei.noaa.gov/data/global-hourly/access']:
   try:
    url=f'{root}/{year}/{code}099999.csv'
    r=requests.get(url,timeout=25)
    r.raise_for_status()
    d=pd.read_csv(io.BytesIO(r.content),low_memory=False)
    cols=[c for c in d if c.startswith(('MW','AW','VIS'))]
    print(code,year,len(d),d.NAME.iloc[0],d.iloc[0][['LATITUDE','LONGITUDE','ELEVATION']].values,cols,d.REPORT_TYPE.value_counts().to_dict())
    h=d[d.DATE.str[11:16].isin(['00:00','06:00'])]
    print('check',len(h),h[cols].count().to_dict(),h.VIS.value_counts().head(3).to_dict())
    if len(h):print(str(h.iloc[0].get('REM'))[:180])
    Path(f'out/{code}-{year}.csv').write_bytes(r.content)
    break
   except Exception as e:print(str(e)[:140])
