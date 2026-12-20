import requests,time
from bs4 import BeautifulSoup
from pathlib import Path
Path('out').mkdir(exist_ok=True)
stations={47818:84,47751:60,47894:71,47821:86}
def fetch(code,page,y,m,d):
 url=f'https://www.data.jma.go.jp/stats/etrn/view/{page}.php?prec_no={stations[code]}&block_no={code}&year={y}&month={m}&day={d}&view='+('a4' if page=='annually_s' else '')
 time.sleep(1)
 r=requests.get(url,timeout=25)
 r.raise_for_status()
 soup=BeautifulSoup(r.content,'html.parser',from_encoding='utf-8')
 tab=soup.select_one('#tablefix1')
 print(code,page,y,soup.h3 and soup.h3.get_text(strip=True),len(r.content),bool(tab))
 return tab
import csv,concurrent.futures as cf,io
def noaa(pair):
 c,y=pair
 url=f'https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{c}099999.csv'
 try:
  r=requests.get(url,timeout=40)
  r.raise_for_status()
  a=list(csv.DictReader(io.StringIO(r.text)))
  print('ISD',c,y,len(a),sum(b['VIS'][:6]!='999999' for b in a),sum('MW1' in b and b['MW1']!='' for b in a))
  Path(f'out/{c}_{y}.csv').write_bytes(r.content)
 except Exception as e:print('MISS',c,y,str(e)[:40])
with cf.ThreadPoolExecutor(3) as ex:list(ex.map(noaa,[(c,y) for c in [47627,*stations] for y in range(1983,1986)]))
with open('out/annual.csv','w') as a,open('out/hour.csv','w') as b:
 w=csv.writer(a);v=csv.writer(b)
 w.writerow(['code','year','days']);v.writerow(['code','year','month','hour','precip','wx','vis'])
 for c in stations:
  t=fetch(c,'annually_s',1985,6,15)
  if not t:continue
  assert '霧日数' in t.get_text()
  for tr in t.select('tr'):
   row=[x.get_text(strip=True) for x in tr.select('td')]
   if len(row)>20 and row[0].isdigit() and row[-2]:w.writerow([c,row[0],row[-2]])
 for y in range(1983,1986):
  for m in range(1,13):
   for c in stations:
    try:
     t=fetch(c,'hourly_s1',y,m,15)
     for tr in t.select('tr'):
      row=tr.select('td')
      if len(row)<15 or row[0].get_text(strip=True) not in ['9','15']:continue
      img=row[-3].select_one('img')
      rec=[c,y,m,row[0].get_text(strip=True),row[3].get_text(strip=True),img.get('alt','') if img else '',row[-1].get_text(strip=True)]
      print('OBS',*rec)
      v.writerow(rec)
    except Exception as e:print('ERR',c,y,m,str(e)[:50])
