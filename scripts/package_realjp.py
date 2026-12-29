"""Reproduce the legacy trial, verify all cells and publishable GeoTIFFs."""
from pathlib import Path
import hashlib,os,zipfile
import numpy as np,pandas as pd,rasterio
from rasterio.transform import from_origin
from realjp import shift,OFFSET,hours
from fog6era import slots
tag='realfog-japan-v1.0'
root=Path(tag)
root.mkdir(exist_ok=True)
def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
def package():
 g=pd.read_pickle('land/jp.pkl')
 assert len(g)==1532282 and not g.duplicated(['i','j']).any()
 assert OFFSET==.755
 p=np.array([.001,.01,.1,.5,.99])
 np.testing.assert_allclose(shift(p),np.exp(.755)*p/(1-p+np.exp(.755)*p))
 assert shift(p.mean())-shift(p).mean()>.01
 S=np.zeros((2,6,len(g)),float)
 R=np.zeros_like(S)
 N=np.zeros((2,6),int)
 samples=[]
 for k in range(18):
  with np.load(f'parts/sum{k}.npz') as z:
   assert str(z['source'])==os.environ['MAP_SHA'] and float(z['offset'])==OFFSET
   dates=pd.DatetimeIndex(slots(k,18))+pd.Timedelta(hours=9)
   expected=N*0
   for t in dates:
    expected[int(5<=t.month<=10),hours.index(t.hour)]+=1
    samples.append(t)
   assert np.array_equal(expected,z['n'])
   S+=z['s']
   R+=z['raw']
   N+=z['n']
 assert len(set(samples))==1080 and (N==90).all()
 pd.Series(sorted(set(t.date() for t in samples)),name='date_jst').to_csv(root/'dates.csv',index=False)
 assert len(set(t.date() for t in samples))==180
 S/=90
 R/=90
 # Concavity implies a shift AFTER averaging would give an upper bound.
 assert np.isfinite(S).all() and np.isfinite(R).all()
 assert S.min()>=0 and S.max()<=1.000001 and (S>=R-.000002).all()
 assert (S<=shift(R)+.000005).all() and (shift(R)-S).mean()>.0001
 i,j=g.i.values,g.j.values
 mask=np.zeros((4400,5000),bool)
 mask[i,j]=True
 tr=from_origin(122,46,.005,.005)
 rows=[]
 for w,label in enumerate(['nov-apr','may-oct']):
  orig=Path('old')/f'Japan_RealFog_trial_{label}_500m.tif'
  assert sha(orig)==['d96d990fffb464a2e728f404f75b561068cb3ae68969b3ac854e1e40ea8affd7','989034865b9eb93ca791244ee3264707a823e476d44cca570f948bcbe0226e1b'][w]
  with rasterio.open(orig) as src:
   assert src.transform==tr and src.count==6 and src.nodata==65535
   for b in range(6):
    a=src.read(b+1)
    assert np.array_equal(a!=65535,mask)
    assert abs(a[i,j]/10000-R[w,b]).max()<.000051
    for group,m in [('all',np.ones(len(g),bool)),('below_700',g.z.values<700),('700_to_999',(g.z.values>=700)&(g.z.values<1000)),('1000_plus',g.z.values>=1000)]:
     x=R[w,b,m];y=S[w,b,m]
     assert y.mean()>x.mean()
     rows.append([label,hours[b],group,len(x),100*x.mean(),100*y.mean(),100*(y-x).mean()])
  for name,A,offset in [('corrected',S,OFFSET),('uncorrected',R,0)]:
   path=root/f'RealFog_Japan_{label}_{name}_500m.tif'
   with rasterio.open(path,'w',driver='GTiff',width=5000,height=4400,count=6,dtype='uint16',compress='deflate',tiled=True,nodata=65535,crs='EPSG:4326',transform=tr) as dst:
    dst.update_tags(product=tag,log_odds_offset=offset,period='1991-2020',units='probability times 10000',samples=90,season=label,timezone='Asia/Tokyo',model_commit=os.environ['MAP_SHA'])
    for b,h in enumerate(hours):
     a=np.full(mask.shape,65535,'uint16')
     a[i,j]=np.rint(A[w,b]*10000).astype('uint16')
     dst.write(a,b+1)
     dst.set_band_description(b+1,f'{h:02d} JST')
   with rasterio.open(path) as src:
    assert src.crs.to_epsg()==4326 and src.transform==tr and src.nodata==65535 and src.count==6
    for b,h in enumerate(hours):
     a=src.read(b+1)
     assert src.descriptions[b]==f'{h:02d} JST' and np.array_equal(a!=65535,mask)
     assert a[i,j].max()<=10000 and abs(a[i,j]/10000-A[w,b]).max()<.000051
 table=pd.DataFrame(rows,columns=['season','hour_jst','elevation_m','cells','raw_pct','corrected_pct','change_pp'])
 table.to_csv(root/'comparison.csv',index=False,float_format='%.6f')
 print(table.query("elevation_m=='all'").to_string(index=False))
 assert len(list(root.glob('*.tif')))==4
 assert (root/'README.md').is_file() and (root/'ATTRIBUTION.md').is_file()
 (root/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(root.iterdir()) if f.name!='SHA256SUMS'))
 asset=Path(tag+'.zip')
 with zipfile.ZipFile(asset,'w',compression=zipfile.ZIP_DEFLATED) as z:
  for f in sorted(root.iterdir()):z.write(f)
 with zipfile.ZipFile(asset) as z:assert z.testzip() is None
 Path(tag+'.zip.sha256').write_text(sha(asset)+'  '+asset.name+'\n')
if __name__=='__main__':package()
