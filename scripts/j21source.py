import winter100 as w
import numpy as np,sys,os,glob
import rasterio as rio
from pathlib import Path

def tiles():
    with rio.open('z20/kiri_slope_cloud_500m_nov_apr_day.tif') as r:
        x=r.read(1)!=r.nodata
        ok=x.reshape(r.height//100,100,r.width//100,100).any((1,3))
        return [(round(r.bounds.top-.5*(i+1),1),round(r.bounds.left+.5*j,1)) for i,j in zip(*np.where(ok)) if not(27<=r.bounds.top-.5*(i+1)<35 and 128.5<=r.bounds.left+.5*j<132.5)]
def main():
    L=tiles()
    a=set(map(tuple,w.md.subtiles()))
    w.ktiles=lambda:[t for t in L if t in a]
    w.lowtiles=lambda:[t for t in L if t not in a]
    print('winter tiles',len(L),len(w.ktiles()),flush=True)
    if sys.argv[1]=='terrain':
        w.ktiles=lambda:L
        w.kterr(int(sys.argv[2]),24)
    else:
        w.kmodis(sys.argv[2])
if __name__=='__main__':main()
