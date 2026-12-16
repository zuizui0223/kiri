import pandas as pd,numpy as np,rasterio,zipfile,glob
from scipy.ndimage import label
d=pd.concat([pd.read_csv(f+'.csv.gz') for f in ['ferns','historical']]).drop_duplicates('key')
d=d[d.family.isin(['Hymenophyllaceae','Dryopteridaceae','Polypodiaceae','Aspleniaceae'])&d.occurrenceStatus.isin(['DETECTED','PRESENT'])].copy()
d['x']=d.decimalLongitude;d['y']=d.decimalLatitude
d=d[d.x.between(129,132,inclusive='left')&d.y.between(30,34,inclusive='left')].reset_index(drop=True)
d['target']=(d.family=='Hymenophyllaceae').astype(int)
d['quality']=np.select([d.coordinateUncertaintyInMeters<=1000,d.coordinateUncertaintyInMeters.isna()],['known','unknown'],default='coarse')
d['period']=np.select([d.year<=2010,d.year<=2020],['historical','old'],default='new')
M=np.zeros((4800,3600),np.float32)
for fn in glob.glob('Copernicus*.tif'):
 with rasterio.open(fn) as a:
  y,x=round(a.transform.f),round(a.transform.c)
  r,c=(34-y)*1200,(x-129)*1200
  M[r:r+1200,c:c+1200]=a.read(1)
L,_=label(M>0,np.ones((3,3)))
def ij(x,y):return np.clip(np.rint((34-y)*1200).astype(int),0,4799),np.clip(np.rint((x-129)*1200).astype(int),0,3599)
i,j=ij(d.x,d.y)
main,yaku=L[ij(131,32.5)],L[ij(130.5,30.35)]
assert main!=yaku and min(main,yaku)>0
d['region']=np.select([L[i,j]==main,L[i,j]==yaku],['Kyushu','Yakushima'],default='other')
d['z']=M[i,j]
d['tile']=['N%dE%d'%(y,x) for y,x in zip(d.y,d.x)]
d['unit']=np.floor(d.x*100).astype(int)*10000+np.floor(d.y*100).astype(int)
d['source']=d.datasetKey.str.startswith('50c9509d').astype(int)
pack=zipfile.ZipFile('../Kiri_MCI_N30_N34.zip')
for tile,q in d.groupby('tile'):
 n=tile+'_1991_2020_strict.tif'
 if n not in pack.namelist():continue
 with rasterio.MemoryFile(pack.read(n)) as m,m.open() as a:
  rr,cc=rasterio.transform.rowcol(a.transform,q.x,q.y)
  for b,k in [(1,'annual'),(14,'day'),(15,'night'),(8,'july')]:
   v=a.read(b)[np.clip(rr,0,1199),np.clip(cc,0,1199)].astype(float);v[v==a.nodata]=np.nan
   d.loc[q.index,k]=v*a.scales[b-1]
d['valid']=d.annual.notna()
a=d.groupby(['region','period','quality','valid']).agg(n=('target','size'),focal=('target','sum'))
print(a);a.to_csv('counts.csv')
d.to_csv('points.csv.gz',index=False)
