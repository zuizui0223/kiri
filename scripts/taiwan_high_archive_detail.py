import requests,re
from bs4 import BeautifulSoup
u='https://www.twipcam.com/cam/t14a-29k-200/snapshot/2024-08-01'
r=requests.get(u,timeout=30); print('DATEPAGE',r.status_code,r.url)
s=BeautifulSoup(r.content,'html.parser')
print('TEXT',s.get_text(' ',strip=True)[-2500:])
for t in s.select('script'):
 for line in t.get_text().splitlines():
  if re.search(r'2024-08-01|jsonUrl|snapshot|\.json|imageUrl|timeList',line,re.I):print('CAM_JS',line[:500])
js=requests.get('https://asrad.pccu.edu.tw/dbar/wp-content/plugins/data-controller/js/data_table.js',timeout=30)
js.encoding='utf-8'; lines=js.text.splitlines()
for i in list(range(0,30))+list(range(110,145))+list(range(400,457)):
 if i<len(lines):print('ROAD',i,lines[i][:400])

# Inspect guest-visible metadata only: no accounts, downloads or authentication bypass.
page=requests.get('https://asrad.pccu.edu.tw/dbar/data-download/?id=70552',timeout=30)
for line in page.text.splitlines():
 if re.search(r'\b(API_URL|AUTHEN_URL)\b',line):
  print('ROAD_CONFIG',line[:350])

from datetime import datetime
api='https://asrad.pccu.edu.tw/dbar/wp-json/data/v1'
auth='https://asrad.pccu.edu.tw/dbar/wp-json/user/v1'
s=requests.Session()
r=s.post(auth+'/groups/',json=[],timeout=30)
print('ROAD_GUEST_GROUP',r.status_code)
if r.ok:
 token=r.json()
 if isinstance(token,str):
  r=s.post(api+'/data-list/',json={'id':'70552','token':token},timeout=30)
  print('ROAD_LIST_STATUS',r.status_code)
  if r.ok:
   obj=r.json()
   if isinstance(obj,list):
    print('ROAD_LIST_COUNT',len(obj))
    for row in obj[:2]+obj[-2:]:
     print('ROAD_LIST_ROW',{k:v for k,v in row.items() if re.search(r'date|time|name|size',k,re.I)})
    old=[row for row in obj if re.search(r'2012|2014',str(row))]
    print('ROAD_LIST_2012_OR_2014',len(old))
   else:
    print('ROAD_LIST_RESPONSE',str(obj)[:300])
 else:
  print('ROAD_GROUP_RESPONSE_TYPE',type(token).__name__)
