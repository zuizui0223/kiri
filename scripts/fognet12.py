"""Inventory and download. No artificial visibility labels."""
import re, requests, time, json
import numpy as np, pandas as pd
from pathlib import Path
from bs4 import BeautifulSoup
from scipy.spatial import cKDTree
from datetime import datetime,timedelta
import parkcam as pc
out=Path('net')
out.mkdir(exist_ok=True)
old=pd.read_pickle('t7/st.pkl')
pred=pd.read_pickle('g9/pred.pkl')
assert pred.loc[pred.hold,'s'].nunique()==46
blocks=set(pred.loc[~pred.hold,'b'])
def block(y,x):return int(y*111.2//100)*1000+int(x*91//100)
excluded=set(pred.loc[pred.hold,'b'])
def get(u):
    time.sleep(.8)
    a=requests.get(u,headers=pc.H,timeout=35)
    a.raise_for_status()
    return a
def road():
    u='https://www2.thr.mlit.go.jp/yamagata/road/SDKiGnk.htm'
    a=get(u)
    for enc in ['cp932','utf-8','euc_jp']:
        s=a.content.decode(enc,errors='replace')
        if '視程' in s:break
    doc=BeautifulSoup(s,'html.parser')
    rows=[[' '.join(c.stripped_strings) for c in tr.find_all(['td','th'])] for tr in doc.find_all('tr')]
    print('ROAD',a.url,len(rows),str(rows[:5])[:600],flush=True)
    print('links',[(b.get('href'),b.get_text(strip=True)) for b in doc.select('a')][:5])
    pd.DataFrame(rows).to_csv(out/'road.csv',index=False)
def amedas():
    base='https://www.jma.go.jp/bosai/amedas/'
    stations=get(base+'const/amedastable.json').json()
    latest=datetime.fromisoformat(get(base+'data/latest_time.txt').text.strip()).replace(minute=0,second=0)
    sites=[]
    for k,r in stations.items():
        if not 200<=float(r['alt'])<600:continue
        y,x=[r[l][0]+r[l][1]/60 for l in ['lat','lon']]
        b=block(y,x)
        dist=np.hypot((old.lat-y)*111.2,(old.lon-x)*91).min()
        sites.append((k,r['kjName'],y,x,r['alt'],b,dist,b in excluded,b in blocks))
    tab=pd.DataFrame(sites,columns=['id','name','lat','lon','e','b','near_km','reserved','development'])
    print('AMEDAS',len(tab),latest,flush=True)
    tab.to_csv(out/'all.csv',index=False)
    new=tab[(tab.near_km>=5)&~tab.reserved].copy()
    ids=set(new.id)
    obs=[]
    for i in range(56):
        t=latest-timedelta(hours=i*3)
        try:d=get(base+'data/map/'+t.strftime('%Y%m%d%H0000')+'.json').json()
        except Exception as e:
            print('skip',str(e)[:110]);continue
        if not i:print('keys',set().union(*(r.keys() for r in d.values())),flush=True)
        for k in ids.intersection(d):
            def val(q):
                a=d[k].get(q)
                return a[0] if a and a[1]==0 else None
            obs.append((k,t,val('temp'),val('humidity'),val('visibility'),val('precipitation1h')))
    w=pd.DataFrame(obs,columns=['id','jst','temp','rh','vis','rain'])
    w.to_csv(out/'obs.csv',index=False)
    v=w.dropna(subset=['temp','rh'])
    a=new.join(v.groupby('id').size().rename('hours_sampled'),on='id')
    a=a[a.hours_sampled>=32]
    a.to_csv(out/'eligible.csv',index=False)
    print('RH',len(v),len(a),a.b.nunique(),a.groupby('b').size().value_counts().to_dict(),'vis',w.vis.count(),flush=True)
def cameras():
    page=pc.get('index.php').text+pc.get('view_new.php?no=60').text
    ids=sorted(set(int(i) for i in re.findall(r"view(?:_new)?\.php\?no=(\d+)",page)).union(pc.YEARS))
    loc=[]
    land=pd.read_pickle('land/jp.pkl')
    tree=cKDTree(np.c_[land.la*111.2,land.lo*91])
    for n in ids:
        try:
            a=pc.get(f'view_new.php?no={n}').text
            m=re.search(r'maps\.gsi\.go\.jp/[^"\' ]*?#?\d+/([\d.]+)/([\d.]+)',a) or re.search(r'(?:ll|q|center|@)=?(3\d\.\d+|4\d\.\d+),\s*(1[234]\d\.\d+)',a)
            if not m:continue
            y,x=map(float,m.groups())
            dist,i=tree.query([y*111.2,x*91])
            z=land.z.iloc[i]
            frames=len(pc.month(n,2025,7,12)) if 200<=z<600 and dist<1 and block(y,x) not in excluded else -1
            loc.append([n,y,x,z,dist,block(y,x),frames])
        except Exception as e:print('camera error',n,str(e)[:80])
    pd.DataFrame(loc,columns=['id','lat','lon','dem','km','b','july_noon']).to_csv(out/'cams.csv',index=False)
    print('CAM',len(ids),len(loc),[(a[0],a[3],a[-1]) for a in loc if a[-1]>=0],flush=True)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(3) as pool:
    jobs=[pool.submit(fn) for fn in [road,amedas,cameras]]
    for job in jobs:job.result()
