"""Crop WorldClim 2.1 (1970-2000) to Kyushu, 2.5 arc minutes."""
import zipfile
import hashlib
import subprocess
import sys
from pathlib import Path
import numpy as np
import rasterio

var=sys.argv[1]
assert var in ['tavg','prec','vapr']
stem=f'wc2.1_2.5m_{var}'
url='https://geodata.ucdavis.edu/climate/worldclim/2_1/base/'+stem+'.zip'
subprocess.run(['curl','-fSL','--retry','2',url,'-o','wc.zip'],check=True)
sha=hashlib.sha256(Path('wc.zip').read_bytes()).hexdigest()
data=[]
for month in range(1,13):
    with zipfile.ZipFile('wc.zip') as z:
        path=z.extract(f'{stem}_{month:02d}.tif')
    with rasterio.open(path) as ds:
        assert np.allclose(ds.res,[1/24]*2)
        win=ds.window(129,30,132,34).round_offsets().round_lengths()
        assert np.allclose(ds.window_bounds(win),(129,30,132,34))
        data.append(ds.read(1,window=win,masked=True).astype(float).filled(np.nan))
assert np.shape(data)==(12,96,72)
print(var,sha,np.nanmin(data),np.nanmax(data))
np.savez_compressed(var+'.npz',values=data,sha=sha)
