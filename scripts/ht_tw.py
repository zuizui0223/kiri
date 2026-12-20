import requests,re
from urllib.parse import urljoin
url='https://codis.cwa.gov.tw/StationData'
r=requests.get(url,timeout=35)
print(r.status_code,r.text[:220])
for s in re.findall(r'<script[^>]+src=["\x27](.*?)["\x27]',r.text):
 if 'app' not in s and 'index' not in s and 'station' not in s.lower():continue
 x=requests.get(urljoin(url,s),timeout=35).text
 print(s,len(x))
 for token in ['stnIds','stnId:', 'reportType','/api/station','/api/','StationData','report_type','stationType:']:
  i=x.find(token)
  if i>=0:print(token,x[max(0,i-190):i+320])
print('scripts',re.findall(r'<script[^>]+src=["\x27](.*?)["\x27]',r.text)[:22])
