"""Check public archives for time-resolved ground fog above Alishan (2413 m)."""
import re
import json
from pathlib import Path
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

out = Path('results/taiwan_high'); out.mkdir(parents=True, exist_ok=True)
sources = {
    'road_download':'https://asrad.pccu.edu.tw/dbar/data-download/?id=70552',
    'road_station_catalog':'https://asrad.pccu.edu.tw/dbar/?p=60127',
    'kunyang_camera':'https://www.twipcam.com/cam/t14a-29k-200/snapshot',
    'road_camera_list':'https://focustaiwan.net/road/t14a',
    'research_camera_article':'https://amt.copernicus.org/articles/9/1135/2016/',
    'research_camera_catalog':'https://vhrz669.hrz.uni-marburg.de/lcrs/data_pre.do?search=keyword:fog',
}
rows=[]
for name,url in sources.items():
    try:
        r=requests.get(url,timeout=30,headers={'User-Agent':'Mozilla/5.0'})
        r.raise_for_status()
        soup=BeautifulSoup(r.content,'html.parser')
        print('SOURCE',name,r.status_code,r.url)
        print('TEXT',soup.get_text(' ',strip=True)[:2600])
        for selector in soup.select('select'):
            print('SELECT',selector.get('id'),selector.get_text(' ',strip=True)[:600])
        for a in soup.select('a[href]'):
            label=a.get_text(' ',strip=True)
            if re.search(r'下載|download|supplement|資料|archive|camera|snapshot|data availability',label,re.I):
                print('LINK',label[:100],urljoin(r.url,a['href']))
        scripts=[]
        for tag in soup.select('script'):
            if tag.get('src'):
                u=urljoin(r.url,tag['src'])
                if re.search(r'jquery|analytics|gtag|bootstrap|elementor|wp-includes|fontawesome|recaptcha',u,re.I):continue
                if name not in ('road_download','kunyang_camera','road_station_catalog'):continue
                js=requests.get(u,timeout=15)
                if js.ok:scripts.append(js.text)
                print('SCRIPT',u,js.status_code)
            else:scripts.append(tag.get_text())
        for js in scripts:
            for pattern in [r'.{0,100}(?:/api/|admin-ajax|snapshot|archive|startDate|start_date|yearRange|download_file).{0,140}',r'.{0,60}(?:2012|2014|2024|2025|2026).{0,75}']:
                for match in re.findall(pattern,js,re.I)[:20]:
                    print('SCRIPT_HINT',match[:250])
        rows.append(dict(source=name,url=url,status=r.status_code))
    except Exception as e:
        print('SOURCE_ERROR',name,str(e))
        rows.append(dict(source=name,url=url,error=str(e)))
(out/'source_access.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))

import requests
import re
from bs4 import BeautifulSoup
url='https://c01.twipcam.com/cam/snapshot-history/t14a-29k-200.json'
r=requests.get(url,timeout=30)
print('KUNYANG_HISTORY',r.status_code)
r.raise_for_status()
dates=sorted(set(re.findall(r'20\d\d[-/]\d\d[-/]\d\d',r.text)))
print('HISTORY_DATE_COUNT',len(dates),'RANGE',dates[:2],dates[-2:],'OLD',sum(d.startswith(('2012','2014')) for d in dates),'SAMPLE',r.text[:300])
url='https://asrad.pccu.edu.tw/dbar/data-download/?id=70552&start=2014-01-01&end=2014-12-31'
r=requests.get(url,timeout=30)
s=BeautifulSoup(r.content,'html.parser')
print('ROAD_DATED_PAGE',r.status_code,s.get_text(' ',strip=True)[-1500:])
js=requests.get('https://asrad.pccu.edu.tw/dbar/wp-content/plugins/data-controller/js/data_table.js',timeout=30)
js.encoding='utf-8'
for i,line in enumerate(js.text.splitlines()):
    if re.search(r'ajax\(|fetch\(|url:|action:|wp-json|dataset_id|file_list|api_url',line,re.I):
        print('ROAD_JS',i,line[:300])
