"""Sample GLO-30 terrain at 30 m along WGS84 geodesics."""
import subprocess, concurrent.futures
from pathlib import Path
import rasterio
import pyproj
import numpy as np,pandas as pd
import json,sys
from scipy.ndimage import gaussian_filter1d
import glob
a=pd.read_csv('private.csv')
a['cx']=(np.floor(a.x*100)+.5)/100
a['cy']=(np.floor(a.y*100)+.5)/100
a['d']=((a.x-a.cx)*.84)**2+(a.y-a.cy)**2
b=a.sort_values(['d','id']).drop_duplicates('cell')[['x','y','cx','cy','cell']].copy()
b['location']='record'
g=b.copy()
g['x'],g['y']=g.cx,g.cy
g['location']='center'
s=pd.concat([b,g],ignore_index=True)
print('locations',len(s))
az,dist=np.meshgrid(np.arange(0,360,5),np.arange(0,30001,30),indexing='ij')
geod=pyproj.Geod(ellps='WGS84')
def download(code):
 lat,lon=divmod(code+500,1000)
 lon-=500
 name=f"Copernicus_DSM_COG_10_N{lat:02d}_00_{'W' if lon<0 else 'E'}{abs(lon):03d}_00_DEM"
 url=f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
 path=Path(str(code)+'.tif')
 if not path.exists():
  result=subprocess.check_output(['curl','-sSL','--retry','4','--max-time','120',url,'-w','%{http_code}','-o',str(path)])
  if result==b'404':
   path.unlink()
   return None,url
  assert result==b'200',result
 return path,url
f={'dist':dist[0]}
def terrain(H,sigma):
    a=gaussian_filter1d(H,sigma,axis=2,mode='nearest')[:,:,::-1]
    ascent=np.maximum(np.diff(a,axis=2),0)
    gain=ascent.sum(axis=2)
    final=ascent[:,:1000][:,:,-100:].sum(axis=2)
    # Excess over site and maximum obstruction angle from 300 m to 30 km.
    excess=a[:,:,:-10]-a[:,:,-1:]
    ridge=np.maximum(0,excess.max(axis=2))
    angle=np.maximum(0,(excess/f['dist'][10:][::-1]).max(axis=2))
    net=a[:,:,-1]-a[:,:,0]
    return dict(gain=gain,final=final,ridge=ridge,angle=angle,net=net)


from functools import lru_cache
@lru_cache(maxsize=30)
def grid(code):
 path,url=download(code)
 print(code,path)
 if path is None:return None,None
 with rasterio.open(path) as dem:
  return ~dem.transform,dem.read(1,masked=True).filled(np.nan)
def calc(b):
 x,y,_=geod.fwd(np.broadcast_to(b.x.values[:,None,None],(len(b),72,1001)).copy(),np.broadcast_to(b.y.values[:,None,None],(len(b),72,1001)).copy(),np.tile(az,(len(b),1,1)),np.tile(dist,(len(b),1,1)))
 tile=np.floor(y).astype(int)*1000+np.floor(x).astype(int)
 h=np.zeros_like(x)
 for code in np.unique(tile):
  transform,dem=grid(int(code))
  if transform is None:continue
  k=tile==code
  j,i=transform*(x[k],y[k])
  h[k]=dem[np.floor(i).astype(int).clip(0,dem.shape[0]-1),np.floor(j).astype(int).clip(0,dem.shape[1]-1)]
 assert np.isfinite(h).all()
 b=b.copy()
 b['z']=h[:,0,0]
 b['relief']=np.ptp(h[:,:,:334],axis=(1,2))
 for k,v in terrain(h,3).items():b[k]=v.mean(axis=1)
 return b
s=s.sort_values(['cy','cx'])
d=pd.concat([calc(s.iloc[i:i+32]) for i in range(0,len(s),32)])
grid.cache_clear()
beta=json.load(open('fixed30.json'))
d['delta']=sum(d[k]*v for k,v in beta.items())
from pathlib import Path
from scripts.mci_pilot import load_climatology,point_layers
files=sorted(glob.glob('acc/**/*npz',recursive=True))
print(files)
with np.load(files[0]) as f:print(f.files,[(k,f[k].shape) for k in f.files if k!='meta'])
for f in files:
 p=Path(f)
 print(p.name)
 if p.parent!=Path('acc'):p.rename('acc/'+p.name)
cl=load_climatology('acc')
v=point_layers(cl,*[d[k].values for k in ['x','y','z']])
for k in ['cif_annual','cif_day','below_lowest_level_share']:d[k]=v[k]
d['strict']=(d.below_lowest_level_share==0)&np.isfinite([w for k,w in v.items() if k.startswith('cif_') and k!='cif_dry']).all(0)

d['fixed']=d.cif_day+d.delta
print(d.groupby('location').strict.agg(['size','sum']))
d['region']=np.select([d.cy<30.6,d.cy<31.1,d.cy<31.7,d.cy<32.2,d.cy<32.75,d.cy<33.25],['Yakushima','SouthIslands','South','Kirishima','Central','Aso'],default='North')
d['area']=d.region+'_'+np.where(d.cx<130.9,'W','E')
d.loc[d.cy<31.1,'area']=d.region
d['block']=(d.cx*4).astype(int).astype(str)+'_'+(d.cy*4).astype(int).astype(str)
lookup={c:i for i,c in enumerate(sorted(a.cell.unique()))}
a['unit']=a.cell.map(lookup)
d['unit']=d.cell.map(lookup)
a[['unit','taxon','basis','precise','dataset','year','wood','rock','species']].drop_duplicates().to_csv('audit/records.csv.gz',index=False)
d.drop(columns=['x','y','cx','cy','cell']).to_csv('audit/environment.csv.gz',index=False)
