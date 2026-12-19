import glob,rasterio as rio
from rasterio.windows import from_bounds
for k in (1,4,12,15,17):
 with rio.open(glob.glob(f'bio/*bio_{k}.tif')[0]) as a:
  w=from_bounds(128,29,133,35,a.transform).round_offsets().round_lengths()
  with rio.open(f'climate/bio{k}.tif','w',driver='GTiff',crs=a.crs,transform=a.window_transform(w),width=w.width,height=w.height,count=1,dtype=a.dtypes[0],nodata=a.nodata) as b:b.write(a.read(1,window=w),1)
