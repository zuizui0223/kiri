import numpy as np,requests,sys,rasterio as rio,time,hashlib
from pathlib import Path
m=int(sys.argv[1])
q=np.load('lay/layers.npz')
x=122+(q['j']+.5)*.005
y=46-(q['i']+.5)*.005
for k in range(5):
 try:
  fs=requests.get("https://api.figshare.com/v2/articles/1531955/files?page_size=100",timeout=60).json()
  f=next(a for a in fs if a['name']==f'MCD09_mean_{m:02d}.tif')
  print(f['name'],f['size'],f['id'])
  r=requests.get(f['download_url'],stream=True,timeout=180)
  r.raise_for_status()
  md=hashlib.md5()
  with open('ee.tif','wb') as w:
   for b in r.iter_content(1048576):w.write(b);md.update(b)
  assert Path('ee.tif').stat().st_size==f['size']
  if f.get('computed_md5'):assert md.hexdigest()==f['computed_md5']
  break
 except Exception as e:
  print(str(e)[:120])
  if k==4:raise
  time.sleep(6*(k+1))
with rio.open('ee.tif') as a:
 print(a.bounds,a.nodata,a.transform)
 i,j=rio.transform.rowcol(a.transform,x,y)
 v=a.read(1,window=((i.min(),i.max()+1),(j.min(),j.max()+1)),masked=True).astype('f4').filled(np.nan)[i-i.min(),j-j.min()]/10000
 print(np.nanpercentile(v,[0,25,50,75,100]))
 assert np.isfinite(v).mean()>.85
 Path('out').mkdir(exist_ok=True)
 np.save(f'out/ee{m}.npy',v)
