"""Probe published JMA historic hourly tables, without inferring unknown fog-degree codes.
Small fixed date sample; no fitting, no invented absence. Respect serialized requests.
"""
from pathlib import Path
import requests,hashlib,time,re,json
import pandas as pd
from bs4 import BeautifulSoup
O=Path('jma_probe');O.mkdir(exist_ok=True)
sites=[('Tsurugisan',71,47894),('Ibukiyama',60,47751),('Tsukubasan',40,47627)]
dates=[(yr,mo,15) for yr in [1981,1985,1988,1990,1991,1995,2000] for mo in [5,7]]
S=requests.Session();S.headers['User-Agent']='Kiri research public historical meteorological table audit'
rows=[];audit=[]
def parse(html):
    h=BeautifulSoup(html,'html.parser');table=h.find('table',id='tablefix1')
    if table is None:
        table=next((t for t in h.find_all('table') if '視程' in t.get_text() and '湿度' in t.get_text()),None)
    if table is None:return [],'no hourly table'
    out=[]
    for tr in table.find_all('tr'):
        cells=tr.find_all('td',recursive=False)
        if len(cells)<17:continue
        hr=cells[0].get_text(strip=True)
        if not re.fullmatch(r'\d{1,2}',hr):continue
        if int(hr) not in range(1,25):continue
        # Last three columns are weather, cloud cover, visibility (km).
        # Only use explicit numeric visibility; unknown/missing is never nonfog.
        raw=cells[-1].get_text(strip=True)
        vis=float(raw) if re.fullmatch(r'\d+(?:\.\d+)?',raw) else None
        wc=cells[-3];im=wc.find('img')
        weather=' '.join(x for x in [wc.get_text(strip=True),im.get('alt','') if im else '',im.get('title','') if im else ''] if x)
        out.append(dict(hr=int(hr),visibility_raw=raw,visibility_km=vis,weather_raw=weather,weather_img=im.get('src','') if im else ''))
    return out,'parsed'
for site,prec,block in sites:
    for year,month,day in dates:
        u=f'https://www.data.jma.go.jp/stats/etrn/view/hourly_s1.php?prec_no={prec}&block_no={block}&year={year}&month={month}&day={day}&view='
        rec=dict(site=site,year=year,month=month,day=day,url=u)
        try:
            r=S.get(u,timeout=25);rec['http']=r.status_code;rec['sha256']=hashlib.sha256(r.content).hexdigest()
            r.raise_for_status();r.encoding=r.apparent_encoding
            a,msg=parse(r.text);rec.update(status=msg,rows=len(a),numeric_vis=sum(x['visibility_km'] is not None for x in a),weather=sum(bool(x['weather_raw'] or x['weather_img']) for x in a),fog_degree_present='霧度' in r.text)
            rows.extend([dict(site=site,year=year,month=month,day=day,**x) for x in a])
        except Exception as e:rec['status']=str(e)[:180]
        audit.append(rec);print(rec,flush=True);time.sleep(1)
pd.DataFrame(audit).to_csv(O/'request_audit.csv',index=False)
pd.DataFrame(rows,columns=['site','year','month','day','hr','visibility_raw','visibility_km','weather_raw','weather_img']).to_csv(O/'hourly_probe.csv',index=False)
A=pd.DataFrame(rows)
if len(A):
    A=A[A.visibility_km.notna()].assign(lowvis=lambda q:q.visibility_km.lt(1))
    A.groupby(['site','year']).agg(valid=('visibility_km','size'),lowvis=('lowvis','sum')).reset_index().to_csv(O/'numeric_probe_summary.csv',index=False)
(O/'notes.json').write_text(json.dumps(dict(scope='three historic mountain stations; fixed 14 dates per site, not a frequency sample',unknown_fog_degree='JMA later automatic fog-degree codes recorded as presence only; cannot convert to <1 km before official coding is established',source='JMA historical hourly data search',release_modified=False),indent=2))
