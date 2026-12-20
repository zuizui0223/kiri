import requests,time
from bs4 import BeautifulSoup
from pathlib import Path
Path('out').mkdir(exist_ok=True)
stations={47627:40,47751:60,47894:71,47821:86}
def fetch(code,page,y,m,d):
 url=f'https://www.data.jma.go.jp/stats/etrn/view/{page}.php?prec_no={stations[code]}&block_no={code}&year={y}&month={m}&day={d}&view='+('a4' if page=='annually_s' else '')
 time.sleep(1)
 r=requests.get(url,timeout=25)
 r.raise_for_status()
 soup=BeautifulSoup(r.content,'html.parser',from_encoding='utf-8')
 tab=soup.select_one('#tablefix1')
 print(code,page,y,soup.h3 and soup.h3.get_text(strip=True),len(r.content),bool(tab))
 return tab
for c in stations:
 for page in ['annually_s','hourly_s1']:
  try:
   t=fetch(c,page,1991,6,15)
   if not t:continue
   Path(f'out/{c}_{page}.html').write_text(str(t))
   for tr in t.select('tr'):
    cells=tr.select('td')
    if cells and cells[0].get_text(strip=True) in (['1985','1991','1992','1993','1996'] if page=='annually_s' else ['9','12','15']):
     print([i.get_text(strip=True) for i in cells],str(cells[-3])[:250])
  except Exception as e:print(repr(e))
