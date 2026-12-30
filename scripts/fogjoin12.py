"""Audit independent field evidence before scoring. No thresholding RH as fog."""
from pathlib import Path
from itertools import combinations
import json, re, requests, io
import pandas as pd
import numpy as np
from PIL import Image
import parkcam as pc
from kyushu_cameras import metrics

out=Path('out')
out.mkdir(exist_ok=True)
p=pd.read_csv('am/eligible.csv')
w=pd.read_csv('am/obs.csv')
w=w[w.id.isin(p.id)].dropna(subset=['temp','rh'])
assert not w.duplicated(['id','jst']).any() and not p.reserved.any()
assert (p.near_km>=5).all() and p.e.between(200,599.999).all()
pairs=[]
for b,k in p.groupby('b'):
    for a,c in combinations(k.id,2):
        z=w[w.id==a].merge(w[w.id==c],on='jst',validate='1:1')
        pairs.append([b,a,c,len(z),not k.development.any(),len(z.dropna(subset=['vis_x','vis_y']))])
pairs=pd.DataFrame(pairs,columns=['block','first','second','aligned','new_block','paired_vis'])
pairs.to_csv(out/'pairs.csv',index=False)
p['new_block']=~p.development
p['n']=p.groupby('b').id.transform('size')
p[['id','name','e','b','new_block','n','hours_sampled']].to_csv(out/'sites.csv',index=False)
print('REPORT stations',len(p),len(w),len(pairs),pairs.new_block.sum(),pairs.aligned.min(),w.vis.count())
rows=[]
for path in Path('road').glob('*.json'):
    for row in json.loads(path.read_text()):
        if len(row)!=13 or not re.match(r'\d{4}/',row[0]): continue
        rows.append((path.stem,row[0],row[1],row[2],pd.to_numeric(row[10],errors='coerce')))
roads=pd.DataFrame(rows,columns=['office','time','name','kp','vis'])
roads.dropna().to_csv(out/'road_candidates.csv',index=False)
print('REPORT road',len(roads),roads.vis.count(),roads.vis.min(),roads.vis.max())
u='https://www2.thr.mlit.go.jp/yamagata/road/data/weather.txt'
a=requests.get(u,timeout=40)
a.raise_for_status()
s=a.content.decode('utf8','replace')
if s.count('�')>5:s=a.content.decode('cp932','replace')
print('REPORT current road',len(s),repr(s[:330]))
(out/'road_snapshot.txt').write_text(s)
cam=pd.read_csv('cam/metrics.csv')
cam['block']=(cam.lat*111.2//100).astype(int)*1000+(cam.lon*91//100).astype(int)
print('REPORT camera overlap',len(cam),cam.block.isin(p.loc[p.new_block,'b']).sum())
images=[]
for n in pd.read_csv('am/cams.csv').query('july_noon>0').id:
    for link in pc.month(n,2025,7,12):
        try:
            im=Image.open(io.BytesIO(pc.get(link).content)).convert('RGB')
            images.append(dict(id=n,frame=link.split('/')[-1],**metrics(im)))
        except Exception as e:print('skip',str(e)[:70])
pd.DataFrame(images).to_csv(out/'park_frames.csv',index=False)
print('REPORT park frames',len(images))
# Each label source needs station support, visibility calibration, and seasonal coverage.
assert w.vis.count()==0, 'New direct records available: review station history before scoring'
assert roads.time.str[:10].nunique()<12, 'Review new temporal coverage'
gate=dict(status='insufficient_reference',amesites=len(p),independent_sites=int(p.new_block.sum()),
    independent_blocks=p.loc[p.new_block,'b'].nunique(),independent_pairs=int(pairs.new_block.sum()),
    direct_pairs=int((pairs.new_block&(pairs.paired_vis>0)).sum()),road_dates=int(roads.time.str[:10].nunique()),
    calibrated_cameras=0,mae=None,rho=None)
(out/'gate.json').write_text(json.dumps(gate,indent=2))
print('REPORT',gate)
