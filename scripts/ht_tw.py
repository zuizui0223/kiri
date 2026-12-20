import requests,time
s=requests.Session()
base='https://codis.cwa.gov.tw'
s.headers.update({'Referer':base+'/StationData','Origin':base})
page=s.get(base+'/StationData',timeout=30)
def get(code,start,end):
 payload=dict(type=kind,date=start+'T00:00:00+08:00',start=start+'T00:00:00',end=end+'T23:59:59',stn_ID=code,stn_type='cwb',more='',item='')
 time.sleep(1)
 return s.post(base+'/api/station',data=payload,timeout=45)

import re
kind='report_date'
for end in ['2012-01-07','2012-01-01']:
 r=get('467530','2012-01-01',end)
 print(r.status_code,len(r.content),r.text[:110])
 if r.json() and r.json().get('data'):
  a=r.json()['data'][0]['dts'];print(len(a),a[0].keys(),str(a[7])[:2600]);break
v=s.get(base+'/Pages/StationData/StationData.js',timeout=25).text
for token in ['report_date','report_month','stn_ID']:
 i=v.find(token)
 if i>=0:print(v[i-180:i+240])
