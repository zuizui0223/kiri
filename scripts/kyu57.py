"""One public page per listed Miyazaki camera. No image redistribution."""
import time, re, csv
from urllib.parse import urljoin,urlparse
from bs4 import BeautifulSoup
import requests
from PIL import Image
from io import BytesIO
from pathlib import Path
import numpy as np
Path("out").mkdir(exist_ok=True)
rows=[]
index="https://www.pref.miyazaki.lg.jp/dorohozen/shakaikiban/kotsu/20231215160127.html"
page=requests.get(index,timeout=20)
links=[urljoin(index,a["href"]) for a in BeautifulSoup(page.content,"html.parser").select("a[href]") if "point_id=" in a["href"]]
print(links)
for i,url in enumerate(dict.fromkeys(links+["https://www.road-info-prvs.mlit.go.jp/roadinfo/sp/spImageDetail_8113E0012B.html"])):
    row=dict(point=i,url=url)
    rows.append(row)
    time.sleep(1)
    try:
        s=requests.Session()
        r=s.get(url,timeout=10,headers={"Referer":index} if "miyazaki" in url else {})
        r.raise_for_status()
        soup=BeautifulSoup(r.content,"html.parser")
        txt=" ".join(soup.stripped_strings)
        row.update(page=txt[:160],options=len(soup.select("option")),
            times=" ".join(re.findall(r"\d{1,2}:\d{2}",txt)[:5]),tail=txt[-100:])
        imgs=[urljoin(url,img["src"]) for img in soup.select("img[src]") if re.search(r"jpg|jpeg|camera|watchimage|\.ashx",img["src"],re.I)]
        row["images"]=" ".join(imgs)[:300]
        for src in imgs[:2]:
            if urlparse(src).hostname!=urlparse(url).hostname: continue
            data=s.get(src,timeout=10,headers={"Referer":url})
            data.raise_for_status()
            im=Image.open(BytesIO(data.content))
            if im.width<240:continue
            a=np.asarray(im.convert("L"))
            row.update(width=im.width,height=im.height,modified=data.headers.get("Last-Modified"),sd=round(a.std(),2))
            break
    except Exception as e:row["error"]=str(e)[:160]
    print(row,flush=True)
with open("out/cameras.csv","w") as f:
    w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
    w.writeheader()
    w.writerows(rows)
