import sys, time, pathlib
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
from pyproj import Transformer

def sample(lon,lat,dem):
    scale=1 if dem else 3
    code=(lat//scale*scale*1000+lon//scale*scale).astype(int)
    out=np.full(lat.shape,np.nan,np.float32)
    for k in np.unique(code):
        name=f'N{k//1000:02d}E{k%1000:03d}'
        if dem:
            s=f'Copernicus_DSM_COG_10_{name[:3]}_00_{name[3:]}_00_DEM'
            url=f'https://copernicus-dem-30m.s3.amazonaws.com/{s}/{s}.tif'
        else:
            url=f'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{name}_Map.tif'
        ix=code==k
        print(name,dem,ix.sum(),flush=True)
        for retry in range(4):
            try:
                with rio.open(url) as src:
                    c,r=(~src.transform)*(lon[ix],lat[ix])
                    xmin=max(0,int(c.min())-2);ymin=max(0,int(r.min())-2)
                    window=Window(xmin,ymin,int(c.max())+4-xmin,int(r.max())+4-ymin)
                    z=src.read(1,window=window,masked=True).astype('f').filled(np.nan)
                    out[ix]=map_coordinates(z,[r-.5-ymin,c-.5-xmin],order=int(dem),mode='nearest')
                break
            except Exception as e:
                print(e,flush=True)
                if retry==3:
                    if '404' in str(e): break
                    raise
                time.sleep(3*2**retry)
    return out

def main(t):
    g=pd.read_csv(f'out/{t}.csv.gz')
    g=g[(g['mode']=='monthly')&(g.scale=='20_within_100')]
    proj=Transformer.from_crs(32600+int(t[:2]),4326,always_xy=True)
    def grid(delta):
        x,y=np.meshgrid(delta,-delta)
        return proj.transform(g.x.to_numpy()[:,None,None]+x,g.y.to_numpy()[:,None,None]+y)
    with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='3',GDAL_HTTP_RETRY_DELAY='2'):
        wc=sample(*grid(np.arange(5,1000,10)),False)
        z=sample(*grid(np.arange(-10,1020,20)),True)
    assert np.isfinite(z).any() and (wc>0).any()
    pathlib.Path('terrain').mkdir(exist_ok=True)
    np.savez_compressed(f'terrain/{t}.npz',z=z,wc=np.nan_to_num(wc).astype('uint8'),x=g.x.values,y=g.y.values)
    print(t,np.isfinite(z).mean(),(wc>0).mean())
if __name__=='__main__': main(sys.argv[1])
