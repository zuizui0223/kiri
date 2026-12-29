"""Check all full-resolution cells, including the original Kyushu window."""
import numpy as np,rasterio as rio,rasterio.shutil
from pathlib import Path
from rasterio.windows import Window
for season,period in [('summer','may_oct'),('winter','nov_apr')]:
    for suffix,name in [('',''),('_quality','_quality'),('_diff','_equal_elevation_difference')]:
        path=f'maps/{season}{suffix}.tif'
        new=f'pkg/kiri_slope_cloud_100m_japan_{period}{name}.tif'
        old=new.replace('_japan_', '_kyushu_')
        rio.shutil.copy(path,new,driver='COG',compress='DEFLATE',predictor='YES',overview_resampling='nearest' if suffix=='_quality' else 'average',num_threads='2')
        with rio.open(path) as s,rio.open(new) as d,rio.open(old) as k:
            assert s.crs==d.crs==k.crs and s.transform==d.transform and d.shape==(22000,25000)
            assert d.descriptions==k.descriptions==s.descriptions and d.scales==s.scales==k.scales
            assert d.nodata==s.nodata==k.nodata and d.dtypes==s.dtypes
            assert d.tags(ns='IMAGE_STRUCTURE').get('LAYOUT')=='COG'
            for i in range(0,22000,250):
                w=Window(0,i,25000,250)
                assert np.array_equal(s.read(window=w),d.read(window=w))
            for i in range(0,8000,500):
                assert np.array_equal(k.read(window=Window(0,i,4000,500)),d.read(window=Window(6500,11000+i,4000,500)))
            print('Verified',new,d.descriptions)
Path('test.csv').write_text('id,lon,lat,uncertainty_m\nYakushima,130.5053,30.3363,30\nOkutama,139.1635,35.7545,30\nKumano,135.6515,33.7345,50\nRokko,135.2635,34.7785,30\nHokkaido,143.4365,43.8935,120\nFuji,138.7275,35.3615,200\nSea,130.0005,31.0005,10\n')
