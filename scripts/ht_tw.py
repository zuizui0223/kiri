import requests,time
s=requests.Session()
base='https://codis.cwa.gov.tw'
s.headers.update({'Referer':base+'/StationData','Origin':base})
s.get(base+'/StationData',timeout=30)
def get(code,start,end):
 payload=dict(type='report_day',date=start+'T00:00:00+08:00',start=start+'T00:00:00',end=end+'T23:59:59',stn_ID=code,stn_type='cwb',more='',item='')
 time.sleep(1)
 return s.post(base+'/api/station',data=payload,timeout=45)
for end in ['2012-01-31','2012-01-01']:
 r=get('467530','2012-01-01',end)
 print(r.status_code,len(r.content),r.text[:1700],r.text[-400:])
