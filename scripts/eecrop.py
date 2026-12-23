import requests,sys,rasterio as rio
from pathlib import Path
from rasterio.windows import from_bounds
i=int(sys.argv[1])
name=f'MCD09_mean_{i:02}.tif'
a=requests.get('https://api.figshare.com/v2/articles/1531955/files?page_size=100',timeout=60).json()
f=next(t for t in a if t['name']==name)
import subprocess
subprocess.run(['curl','-fsSL','--retry','4',f['download_url'],'-o','global.tif'],check=True)
assert Path('global.tif').stat().st_size==f['size']
with rio.open('global.tif') as s:
 w=from_bounds(122,23,147,47,s.transform).round_offsets().round_lengths()
 z=s.read(1,window=w)
 print(name,s.nodata,z.shape,z.min(),z.max())
 with rio.open(name,'w',driver='GTiff',width=z.shape[1],height=z.shape[0],count=1,crs=s.crs,transform=s.window_transform(w),dtype=z.dtype,nodata=s.nodata,compress='deflate') as o:o.write(z,1)
