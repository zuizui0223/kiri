import pandas as pd,numpy as np,shapely,shapefile,requests,zipfile,io
from pathlib import Path
from shapely.geometry import Point,shape
url='https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_land.zip'
z=zipfile.ZipFile(io.BytesIO(requests.get(url,timeout=60).content))
reader=shapefile.Reader(shp=io.BytesIO(z.read('ne_10m_land.shp')),shx=io.BytesIO(z.read('ne_10m_land.shx')))
parts=[g for rec in reader.shapes() for g in shapely.get_parts(shape(rec.__geo_interface__))]
def land(x,y):
 g=next(a for a in parts if a.contains(Point(x,y)))
 print(g.bounds,g.area)
 return g
ky=land(130.8,32.55)
ya=land(130.52,30.34)
assert ky.area<6 and ya.area<.1
a=pd.read_csv('private.csv')
b=a[['cell']].drop_duplicates().sort_values('cell').reset_index(drop=True)
b['unit']=b.index
b[['ix','iy']]=b.cell.str.extract(r'\((\d+), (\d+)\)').astype(int)
b['block']=(b.ix//25).astype(str)+'_'+(b.iy//25).astype(str)
e=pd.read_csv('input/environment.csv.gz').query("location=='record'")
old=pd.read_csv('input/records.csv.gz')
a=a.merge(b[['cell','unit']],on='cell')
def fingerprints(d):
 return d.groupby('unit').apply(lambda v: frozenset(zip(v.taxon,v.dataset,v.year,v.species.fillna('?'),v.basis)))
fp=fingerprints(a)
fo=fingerprints(old)
print('before',len(b),len(e))
if len(e)==len(b) and (b.block.values==e.sort_values('unit').block.values).all():
 print('identical',sum(fp==fo))
 assert (fp==fo).mean()>.999
 b=b.loc[fp==fo].copy()
else:
 def join(df,f):
    x=df[['unit','block']].copy()
    x['sig']=x.unit.map(f)
    return x.drop_duplicates(['block','sig'],keep=False)
 b=b.merge(join(b,fp),on=['unit','block']).drop(columns='unit').merge(join(e,fo),on=['block','sig'])
 print('uniquely matched',len(b))
x=(b.ix+.5)/100
y=(b.iy+.5)/100
b['island']=np.select([shapely.contains_xy(ky,x,y),shapely.contains_xy(ya,x,y)],['Kyushu','Yakushima'],default='other')
b['sector']=(b.ix//5).astype(str)+'_'+(b.iy//5).astype(str)
b['quadrant']=(x>=130.52).astype(int)+2*(y>=30.34).astype(int)
print(b.groupby('island').size())
b[['unit','island','block','sector','quadrant']].to_csv('islands.csv',index=False)
