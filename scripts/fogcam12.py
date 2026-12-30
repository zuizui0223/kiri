import re, time, io, subprocess, requests
import numpy as np, pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path
from PIL import Image
from kyushu_cameras import BASE, page_info, metrics, fetch
out=Path('net')
out.mkdir(exist_ok=True)
pdf='https://www.data.jma.go.jp/vois/data/filing/souran/appendix/obs_point.pdf'
page=fetch(BASE+'/volcam/volcam.php')
s=page.content.decode('utf8','replace')
doc=BeautifulSoup(s,'html.parser')
cams={re.search(r'VC=(\d+)',a['href'])[1]:a.get_text(' ',strip=True) for a in doc.select('a[href]') if re.search(r'VC=(\d+)',a['href'])}
print('REPORT',len(cams),list(cams.items())[:3],[(a.get('src')) for a in doc.select('script')][:12],flush=True)
print('REPORT', [l.strip()[:170] for l in s.splitlines() if '北東山麓' in l or '43.63' in l][:5])
pd.DataFrame(cams.items(),columns=['vc','label']).to_csv(out/'list.csv',index=False)
q=fetch(pdf)
data=subprocess.run(['pdftotext','-layout','-','-'],input=q.content,capture_output=True,check=True).stdout.decode()
lines=[l for l in data.splitlines() if '遠望' in l]
print('REPORT',len(lines),[l.split() for l in lines[:3]],flush=True)
rows=[]
for l in lines:
    m=re.search(r'([234]\d\.\d+)\s+(1[234]\d\.\d+)\s+(\d+)',l)
    if not m:continue
    y,x,e=map(float,m.groups())
    if not 200<=e<600:continue
    rows.append((y,x,e,' '.join(l[:m.start()].split())))
pd.DataFrame(rows,columns=['lat','lon','e','desc']).to_csv(out/'points.csv',index=False)
print('REPORT',len(rows),rows[:2],flush=True)
results=[]
for vc,name in cams.items():
    label=name.split()[-1]
    hits=[(y,x,e) for y,x,e,desc in rows if len(label)>=2 and label in desc.split()]
    if len(hits)!=1:continue
    y,x,e=hits[0]
    try:
        a=page_info(int(vc))
        if a is None:continue
        img=fetch(f"{BASE}/camera/{a['cam']}/{a['latest']}.jpg")
        if img is None:continue
        im=Image.open(io.BytesIO(img.content)).convert('RGB')
        results.append(dict(vc=vc,label=name,lat=y,lon=x,e=e,time=a['latest'],**metrics(im)))
    except Exception as err:print('skip',vc,str(err)[:80])
pd.DataFrame(results).to_csv(out/'metrics.csv',index=False)
print('REPORT frames',len(results))
