import pandas as pd,numpy as np,rasterio,zipfile,glob
from scipy.ndimage import uniform_filter
M=np.zeros((3600,6000),np.float32)
for fn in glob.glob('raw/Copernicus*.tif'):
 with rasterio.open(fn) as a:
  y,x=round(a.transform.f),round(a.transform.c)
  r,c=(35-y)*1200,(x-132)*1200
  M[r:r+1200,c:c+1200]=a.read(1)
from scipy.ndimage import label
L,_=label(M>0,np.ones((3,3)))
def ij(x,y):return np.clip(np.rint((35-y)*1200).astype(int),1,3598),np.clip(np.rint((x-132)*1200).astype(int),1,5998)
sh,ki=L[ij(133.5,33.8)],L[ij(135.7,34.1)]
assert sh!=ki and min(sh,ki)>0
files=sorted(glob.glob('raw/ferns-*.csv.gz'))
assert len(files)==4
d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True).drop_duplicates('key')
d=d[d.occurrenceStatus.isin(['PRESENT','DETECTED']) & d.family.isin(['Hymenophyllaceae','Dryopteridaceae','Polypodiaceae','Aspleniaceae']) & ~d.coordinateUncertaintyInMeters.gt(1000)].copy()
d['x']=d.decimalLongitude;d['y']=d.decimalLatitude
d=d[d.x.between(132,137,inclusive='left')&d.y.between(32.6,34.6,inclusive='left')].copy()
i,j=ij(d.x,d.y)
d['region']=np.select([L[i,j]==sh,(L[i,j]==ki)&(d.x>=135)],['Shikoku','Kii'],default='other')
d['target']=(d.family=='Hymenophyllaceae').astype(int)
d['z']=M[i,j]
d['tile']=['N%dE%d'%(y,x) for y,x in zip(d.y,d.x)]
d['unit']=np.floor(d.x*100).astype(int)*10000+np.floor(d.y*100).astype(int)
d=d[d.region!='other'].copy()
print(d.groupby(['region','family']).size())
d.to_csv('raw/points.csv.gz',index=False)
d=d[(d.target==0)&d.species.notna()].copy()
i,j=ij(d.x,d.y)
d['tpi']=d.z-uniform_filter(M,size=23)[i,j]
d['north']=(M[i+1,j]-M[i-1,j])/185.3
d['east']=(M[i,j-1]-M[i,j+1])/(185.3*np.cos(np.deg2rad(d.y)))
d['slope']=np.hypot(d.north,d.east)
pack=zipfile.ZipFile('../../Kiri_MCI_N30_N34.zip')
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
d.to_csv('raw/local.csv.gz',index=False)

import pandas as pd,numpy as np
q=pd.read_csv('raw/local.csv.gz')
v,p=[np.load('raw/'+k+'.npz') for k in ['vpd','ppt']]
assert str(v['units'])=='kPa' and str(p['units'])=='mm'
for a in [v,p]:
 assert np.array_equal(a['time'].astype('datetime64[M]'),np.datetime64('1991-01')+np.arange(360))
 for k in ['lat','lon']:assert np.array_equal(a[k],v[k])
i=np.abs(q.y.values[:,None]-v['lat']).argmin(1)
j=np.abs(q.x.values[:,None]-v['lon']).argmin(1)
V,P=[d['x'][:,i,j].T.reshape(-1,30,12) for d in [v,p]]
valid=np.isfinite(V+P).all((1,2))
print('excluded',sum(~valid))
q=q[valid].copy();V=V[valid];P=P[valid]
m=q[['m'+str(k) for k in range(1,13)]].values
assert np.isfinite(m).all()
vm,pm=V.mean(1),P.mean(1)
ii=np.arange(len(q));high=vm.argmax(1);low=pm.argmin(1)
q['climcell']=i[valid]*1000+j[valid]
q['peakmonth']=high+1;q['minmonth']=low+1
q['vmax']=vm[ii,high];q['pmaxv']=pm[ii,high]
q['mpeak']=m[ii,high];q['mmin']=m[ii,low]
q['vminp']=vm[ii,low];q['pmin']=pm[ii,low]
q['vavg']=vm.mean(1);q['pavg']=pm.mean(1)
q['extreme']=np.sort(V[ii,:,high],axis=1)[:,-3:].mean(1)
q['stress']=np.sort(V.mean(2),axis=1)[:,-3:].mean(1)
q['major']=q.datasetKey.str.startswith('848f7570');q['early']=q.year.le(2010)
q['summer']=vm[:,5:9].mean(1)
q['msummer']=m[:,5:9].mean(1)
q['psummer']=pm[:,5:9].mean(1)
q.to_csv('raw/env.csv.gz',index=False)
a=q.drop_duplicates(['region','climcell']).groupby(['region','peakmonth','minmonth']).size().rename('cells')
print(a);a.to_csv('raw/months.csv')

