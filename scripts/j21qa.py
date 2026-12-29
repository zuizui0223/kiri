"""Secondary visible low-cloud proxy from Landsat CFMask and Terra CTP."""
import requests,io,sys,time,os
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from j21ref import bounds,f,w,l
from scipy.spatial import cKDTree
k=sys.argv[1];bb=bounds(k);x,y,e,n=bb
f.RG[k]=(k,*bb)
H,W,tr=f.grid(k)
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="3",GDAL_HTTP_RETRY_DELAY="1")
url='https://gibs.earthdata.nasa.gov/'
def get(u):
    for attempt in range(4):
        try:
            r=requests.get(u,timeout=30)
            if r.status_code==200:return r.content
            if r.status_code==404:return None
        except requests.RequestException: pass
        time.sleep(2)
pal=ET.fromstring(get(url+'colormaps/v1.3/MODIS_Cloud_Top_Pressure.xml'))
cols=[];ps=[]
for el in pal.findall('.//ColorMapEntry'):
    if el.get('transparent')=='true':continue
    cols.append(list(map(int,el.get('rgb').split(','))))
    ps.append(float(el.get('value')[1:].split(',')[0]))
assert len(ps)>=150
palette=cKDTree(cols)
R={}
for yr in range(2020,2027):
    for item in f.stac(l.PC,dict(collections=['landsat-c2-l2'],bbox=bb,datetime=f'{yr}-01-01T00:00:00Z/{yr}-12-31T23:59:59Z',limit=200,query={'platform':{'in':['landsat-8','landsat-9']}})):
        if 'qa_pixel' in item['assets']:R.setdefault(item['properties']['datetime'][:10],{})[item['id']]=[None,None,item['assets']['qa_pixel']['href']]
_,q,t=l.stack((H,W),tr,R,False,k)
assert len(t)>60
step=360/20480
i=((90-n+(np.arange(H)+.5)*.001)/step).astype(int)
j=((x+180+(np.arange(W)+.5)*.001)/step).astype(int)
a,b=i.min(),j.min()
def pressure(d):
    v=np.full((i.max()-a+1,j.max()-b+1),np.nan)
    for ty in np.unique(i//512):
        for tx in np.unique(j//512):
            u=url+f'wmts/epsg4326/best/MODIS_Terra_Cloud_Top_Pressure_Day/default/{d:%Y-%m-%d}/2km/5/{ty}/{tx}.png'
            z=get(u)
            if not z:continue
            img=np.asarray(Image.open(io.BytesIO(z)).convert('RGBA'))
            r,c=np.where(np.ones_like(v))
            h=((r+a)//512==ty)&((c+b)//512==tx)
            r,c=r[h],c[h]
            px=img[(r+a)%512,(c+b)%512]
            delta,idx=palette.query(px[:,:3])
            v[r,c]=np.where((delta<2)&(px[:,3]>0),np.asarray(ps)[idx],np.nan)
    return v
with ThreadPoolExecutor(4) as pool:P=np.stack(list(pool.map(pressure,t)))
print(k,len(t),'valid pixels by pressure range',np.histogram(P[np.isfinite(P)],[0,440,680,1101]),flush=True)
assert np.isfinite(P).sum()>0
p=P[:,i-a,:][:,:,j-b]
tot={}
for s,ms in [('summer',range(5,11)),('winter',[11,12,1,2,3,4])]:
    w.wf.MS=ms
    subset=q[np.isin(t.month,ms)]
    valid=(subset<255).sum(0)
    tot[s+'_qasnow']=np.where(valid>=60,(subset==2).sum(0)/np.maximum(valid,1),np.nan)
    print('QA snow',s,np.nanmedian(tot[s+'_qasnow']))
    # Count only confirmed low cloud. Clear and obscured reports are denominator, missing CTP on cloud is unknown.
    for name,flag in [('low',680),('strict',800)]:
        zz=np.where(q==0,0,np.where((q==1)&np.isfinite(p),(p>=flag).astype(int),255))
        v,num=w.wf.qfreq(zz,t,np.ones(len(t),bool))
        tot[s+'_'+name]=v
        tot[s+'_n']=num
        print(s,name,np.nanmean(v),np.nanmedian(num))
Path('height').mkdir(exist_ok=True)
np.savez_compressed('height/'+k+'.npz',**tot)
