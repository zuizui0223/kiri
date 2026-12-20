"""Audit public observations at candidate high stations for the frozen years and UTC slots."""
import calendar
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import requests
import pandas as pd

years = [2012, 2014]
hist = pd.read_csv('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',dtype=str)
elev = pd.to_numeric(hist['ELEV(M)'],errors='coerce')
existing = {'47690','47622','46753','46755','46765'}
rows=[]
def isd(job):
    station,year=job
    sid=station.USAF+station.WBAN
    url=f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{sid}.csv'
    r=requests.get(url, timeout=35)
    if r.status_code==404:return [sid,year,0,0,0,'404']
    r.raise_for_status()
    a=pd.read_csv(BytesIO(r.content),low_memory=False)
    a=a[a.DATE.str[11:16].isin(['00:00','06:00'])]
    vis=pd.to_numeric(a.VIS.str.split(',').str[0],errors='coerce')
    usable=vis.lt(999999)&~a.VIS.str.split(',').str[1].isin(['2','3','6','7'])
    return [sid,year,len(a),sum(usable),a.get('AW1',pd.Series(dtype=str)).count(),station['STATION NAME']]
for reg,mask in [('JP',(hist.CTRY=='JA')&pd.to_numeric(hist.LAT,errors='coerce').between(34,41.55)&(elev>=1000)),('TW',(hist.CTRY=='TW')&(elev>=1500))]:
    sub=hist[mask&(hist.END>='20120101')&(hist.BEGIN<='20141231')&~hist.USAF.str[:5].isin(existing)]
    print(reg,'INVENTORY',sub[['STATION NAME','USAF','ELEV(M)']].to_string(index=False))
    for row in ThreadPoolExecutor(3).map(isd,[(s,y) for _,s in sub.iterrows() for y in years]):
        print('ISD',reg,*row)
def codis(code):
    allrows=[]
    for year in years:
        for month in range(1,13):
            start=f'{year}-{month:02d}-01'
            end=f'{year}-{month:02d}-{calendar.monthrange(year,month)[1]}'
            base='https://codis.cwa.gov.tw'
            payload=dict(type='report_date',date=start+'T00:00:00+08:00',start=start+'T00:00:00',end=end+'T23:59:59',stn_ID=code,stn_type='auto_C0' if code.startswith('C0') else 'cwb',more='',item='')
            try:
                r=requests.post(base+'/api/station',data=payload,headers={'Referer':base+'/StationData','Origin':base},timeout=30)
                r.raise_for_status()
                response=r.json()
                if not response.get('data'):raise ValueError(str(response)[:250])
                group=response['data'][0]
                assert group['StationID']==code
                for b in group['dts']:
                    t=pd.Timestamp(b['DataTime'])
                    if t.hour not in [8,14]:continue
                    v=(b.get('Visibility') or {}).get('Instantaneous')
                    rh=(b.get('RelativeHumidity') or {}).get('Instantaneous')
                    allrows.append((t,v,rh))
            except Exception as e: print('API',code,start,repr(e)[:400])
    a=pd.DataFrame(allrows,columns=['local','vis','rh']).drop_duplicates('local')
    for c in ['vis','rh']:a[c]=pd.to_numeric(a[c],errors='coerce')
    a.to_csv(code+'.csv',index=False)
    for y in years:
        b=a[a.local.map(lambda t:t.year==y).astype(bool)]
        print('CODIS',code,y,len(b),int(b.vis.between(0,100).sum()),int((b.vis.between(0,100)&b.rh.between(0,100)).sum()),flush=True)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(codis,['C0H9C0','C0H9C1','C0H990','C0T790','C0F860','467530']))
