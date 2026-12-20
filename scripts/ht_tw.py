import requests,time
s=requests.Session()
base='https://codis.cwa.gov.tw'
s.headers.update({'Referer':base+'/StationData','Origin':base})
page=s.get(base+'/StationData',timeout=15)
def get(code,start,end):
 payload=dict(type=kind,date=start+'T00:00:00+08:00',start=start+'T00:00:00',end=end+'T00:00:00',stn_ID=code,stn_type='cwb',more='',item='')
 time.sleep(1)
 return s.post(base+'/api/station',data=payload,timeout=45)

import re
print('scripts',re.findall(r'<script[^>]+src=["\x27](.*?)["\x27]',page.text)[:24])
for kind in ['report_month','report_date','report_hour','report_day']:
 try:
  r=get('467530','2012-01-01','2012-01-01')
  print(kind,r.status_code,len(r.content),r.text[:1300])
 except Exception as e:print(e)
