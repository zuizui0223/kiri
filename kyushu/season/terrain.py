import pandas as pd,numpy as np,rasterio,zipfile,glob
from scipy.ndimage import uniform_filter
d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse' and target==0 and species==species").copy()
M=np.zeros((4800,3600),np.float32)
for fn in glob.glob('Copernicus*.tif'):
 with rasterio.open(fn) as a:
  y,x=round(a.transform.f),round(a.transform.c)
  r,c=(34-y)*1200,(x-129)*1200
  M[r:r+1200,c:c+1200]=a.read(1)
i=np.clip(np.rint((34-d.y)*1200).astype(int),1,4798)
j=np.clip(np.rint((d.x-129)*1200).astype(int),1,3598)
assert np.allclose(M[i,j],d.z)
d['tpi']=d.z-uniform_filter(M,size=23)[i,j]
d['north']=(M[i+1,j]-M[i-1,j])/185.3
d['east']=(M[i,j-1]-M[i,j+1])/(185.3*np.cos(np.deg2rad(d.y)))
d['slope']=np.hypot(d.north,d.east)
pack=zipfile.ZipFile('../Kiri_MCI_N30_N34.zip')
for tile,q in d.groupby('tile'):
 n=tile+'_1991_2020_strict.tif'
 if n not in pack.namelist():continue
 with rasterio.MemoryFile(pack.read(n)) as m,m.open() as a:
  rr,cc=rasterio.transform.rowcol(a.transform,q.x,q.y)
  for b,k in enumerate(['annual']+['m'+str(i) for i in range(1,13)],1):
   v=a.read(b)[np.clip(rr,0,1199),np.clip(cc,0,1199)].astype(float);v[v==a.nodata]=np.nan
   d.loc[q.index,k]=v*a.scales[b-1]
d=d.dropna(subset=['annual'])
print(d.groupby('region').unit.nunique())
d.to_csv('season/local.csv.gz',index=False)
