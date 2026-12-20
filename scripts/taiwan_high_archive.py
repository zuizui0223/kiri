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
