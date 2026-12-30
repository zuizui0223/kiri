import pandas as pd, numpy as np,rasterio,itertools
from pyproj import Transformer
tr=Transformer.from_crs(4326,32652,always_xy=True)
p=pd.read_csv('obsnew/strict.csv')
d=pd.read_csv('obsnew/priority.csv')
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 436" width="1040" height="436"><rect width="1040" height="436" fill="white"/><g font-family="sans-serif" fill="#173349">']
def label(x,y,t,f=15):
 s.append(f'<text x="{x}" y="{y}" font-size="{f}">{t}</text>')
label(18,31,'Kyushu  /  Candidate paired surveys within 10 m elevation',23)
label(18,56,'20.1 km windows  ·  north up  ·  land at or above 600 m  ·  lines connect survey targets, not camera sightlines',15)
colors=['#f4f6f8','#d9dfe5','#64859a','#0b8076','#ef931b']
for j,site in enumerate(['Aso','Kirishima','Kuju','Yakushima']):
 x=18+256*j
 label(x,88,site,18)
 with rasterio.open('gr/'+site+'.tif') as ds:
  l,r,o,w,b,e=ds.read()
  a=np.select([o>0,np.isin(l,np.unique(l[o>0]))&(l>=0),l>=0,l==-1],[4,3,2,1],default=0)
  a=a[:200,:200].reshape(100,2,100,2).max(axis=(1,3))
  paths=[[] for _ in colors]
  for i,line in enumerate(a):
   k=0
   for col,g in itertools.groupby(line):
    n=len(list(g))
    paths[col].append(f'M{k} {i}h{n}v1h-{n}z')
    k+=n
  s.append(f'<g shape-rendering="crispEdges" transform="translate({x},99) scale(2.32)">')
  for c,parts in zip(colors,paths):
   if parts:s.append('<path fill="'+c+'" d="'+''.join(parts)+'"/>')
  s.append('</g>')
  u=p[p.site==site].merge(d[['site','cluster','cells']])
  if u.empty:
   label(x,354,'No qualifying pair')
   continue
  t=u.assign(order=u.kind.map({'photo':1,'frame':0,'new_pair':2})).sort_values(['order','cells'],ascending=[True,False]).iloc[0]
  print(site,t.cluster,t.kind,t.z,t.ref_z)
  def coord(lo,la):
   i,j=ds.index(*tr.transform(lo,la))
   return x+1.16*(j+.5),99+1.16*(i+.5)
  X,Y=coord(t.lon,t.lat)
  U,V=coord(t.ref_lon,t.ref_lat)
  s.append(f'<path d="M{X} {Y} L{U} {V}" stroke="#192041" stroke-width="2"/>')
  for a,b,c in [(X,Y,'#bb2051'),(U,V,'#192041')]:
   s.append(f'<circle cx="{a}" cy="{b}" r="5" fill="{c}" stroke="white" stroke-width="1.7"/>')
  label(x,354,f'Cluster {t.cluster}  ·  {t.z:.0f} vs {t.ref_z:.0f} m')
  label(x,375,{'frame':'Frame review','photo':'Photo reference','new_pair':'Two new targets'}[t.kind]+f'  ·  {t.distance_m/1000:.1f} km',14)
for x,c,t in zip([18,180,385,610,800,905],colors[1:]+['#bb2051','#192041'],['Unclassified','Unseen cluster','Photo-linked cluster','Photo footprint','Target','Reference']):
 s.append(f'<rect x="{x}" y="400" width="14" height="14" fill="{c}"/>')
 label(x+20,413,t,14)
s.append('</g></svg>')
open('obsnew/survey.svg','w').write(''.join(s))
