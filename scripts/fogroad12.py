import requests,re,time
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from pathlib import Path
base='https://www2.thr.mlit.go.jp/yamagata/road/'
out=Path('out')
out.mkdir(exist_ok=True)
seen=set()
def read(u):
    time.sleep(1)
    a=requests.get(u,timeout=35)
    t=a.content.decode('utf8','replace')
    if t.count('�')>5:t=a.content.decode('cp932','replace')
    print('REPORT',u,a.status_code,len(t),t[:110].replace('\n',' '))
    return t
for p in ['index.html','weather.html?bur=761','SDKiGnk.htm']:
    t=read(base+p)
    doc=BeautifulSoup(t,'html.parser')
    print('REPORT',[(a.get('href')) for a in doc.select('a[href]') if 'weather' in a.get('href')])
    for tag in doc.select('script[src]'):
        u=urljoin(base,tag['src'])
        if not u.startswith(base) or u in seen or 'jquery' in u:continue
        seen.add(u)
        t+='\n'+read(u)
    lines=[l.strip()[:220] for l in t.splitlines() if re.search(r'json|\.csv|\.xml|\.htm|\.php|視程|\.txt',l,re.I)]
    (out/(p.split('?')[0]+'.txt')).write_text('\n'.join(lines))
    for l in lines[:18]:print('REPORT',l)
