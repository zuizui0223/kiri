"""Pack elevation, surface and local strata for paired tests at 300–1,000 m.

Inputs are rasters from the Lee and Flux packages. The grid is the original
GLO-90 DSM averaged to output pixel centres, cropped around the valid sample.
"""
from pathlib import Path
import numpy as np
import rasterio as rio
from scripts.mountain_horizon import load_grid
ROOT=Path('lee_cross/terrain')
TILES=('N30E130','N38E138')
def build(tile):
    g=load_grid(tile)
    with rio.open(f'flux/{tile}_07.tif') as f:
        slope,up=[f.read(f.descriptions.index(k)+1) for k in ('slope_deg','upslope_azimuth')]
        tr=f.transform
    h=np.load(f'cloud/{tile}/summary.npz')['dsm_height_m']
    r,c=np.where((h>=300)&(h<1000)&(slope>=0)&(up>=0))
    np.testing.assert_allclose(h[r,c],g[r,c],rtol=0,atol=.0001)
    lat=tr.f+(r+.5)*tr.e
    lon=tr.c+(c+.5)*tr.a
    w=np.cos(np.radians(lat))
    dx=111320*w*tr.a;dy=-111132*tr.e
    mr=int(np.ceil(5000/dy))+2;mc=int(np.ceil(5000/dx.min()))+2
    y0=r.min()-mr;x0=c.min()-mc
    assert y0>=0 and x0>=0 and r.max()+mr<g.shape[0] and c.max()+mc<g.shape[1]
    z=g[y0:r.max()+mr+1,x0:c.max()+mc+1]
    # Preserve the double-precision bilinear inputs for the reference rerun.
    k=(np.floor(h[r,c]/100).astype(int)*1000+np.floor(slope[r,c]/5).astype(int)*10+
       np.floor(((up[r,c]+180+22.5)%360)/45).astype(int))
    ROOT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(ROOT/(tile+'.npz'),grid=z,row=r,col=c,h=h[r,c].astype(float),
      key=k,x0=x0,y0=y0,tr=tr.to_gdal())

def targets(tile):
    with np.load(ROOT/(tile+'.npz')) as d:s=dict(d)
    ox,sx,_,oy,_,sy=s['tr']
    s['lat']=oy+(s['row']+.5)*sy;s['lon']=ox+(s['col']+.5)*sx
    s['r']=s['row']-s['y0'];s['c']=s['col']-s['x0']
    s['w']=np.cos(np.radians(s['lat']))
    s['dx']=111320*s['w']*sx;s['dy']=-111132*sy
    np.testing.assert_allclose(s['grid'][s['r'],s['c']],s['h'],rtol=0,atol=.0001)
    return s
if __name__=='__main__':
    for tile in TILES:build(tile);print(tile,len(targets(tile)['h']))
