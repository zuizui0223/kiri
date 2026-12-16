"""Sample only other-family features. Keep occurrence-level files local."""
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import minimum_filter,maximum_filter

def assemble(all_families=False):
    p=pd.read_csv('kyushu/points.csv.gz').query("region!='other' and quality!='coarse'")
    q=p[p.species.notna()].copy()
    if not all_families:
        q=q[q.target==0].copy()
    dem=np.zeros((4800,3600),np.float32)
    for fn in Path('kyushu').glob('Copernicus*.tif'):
        with rasterio.open(fn) as a:
            i,j=(34-round(a.transform.f))*1200,(round(a.transform.c)-129)*1200
            dem[i:i+1200,j:j+1200]=a.read(1)
    r,c=np.rint((34-q.y)*1200).astype(int).clip(0,4799),np.rint((q.x-129)*1200).astype(int).clip(0,3599)
    assert np.allclose(dem[r,c],q.z)
    q['relief']=(maximum_filter(dem,13)-minimum_filter(dem,13))[r,c]
    dy,dx=np.gradient(dem,93,79)
    q['slope']=np.hypot(dx[r,c],dy[r,c])
    with zipfile.ZipFile('Kiri_MCI_N30_N34.zip') as z:
        for tile,g in q.groupby('tile'):
            fn=tile+'_1991_2020_strict.tif'
            if fn not in z.namelist():continue
            with rasterio.MemoryFile(z.read(fn)) as m,m.open() as a:
                i,j=rasterio.transform.rowcol(a.transform,g.x,g.y)
                i,j=np.clip(i,0,1199),np.clip(j,0,1199)
                for b in range(1,40 if all_families else 16):
                    v=a.read(b)[i,j].astype(float)
                    v[v==a.nodata]=np.nan
                    q.loc[g.index,a.descriptions[b-1]]=v*a.scales[b-1]
    q['contrast']=q.day-q.night
    for name,months in dict(winter=[12,1,2],spring=[3,4,5],summer=[6,7,8],autumn=[9,10,11]).items():
        q[name]=q[[f'{m:02d}' for m in months]].mean(axis=1,skipna=False)
    q['season1']=q.summer-q.winter
    q['season2']=q.spring-q.autumn
    q['season3']=q.summer+q.winter-q.spring-q.autumn
    print(q.groupby('region').annual.agg(['size','count','min','max']))
    q.to_csv('families_private.csv.gz' if all_families else 'sample_private.csv.gz',index=False)

if __name__=='__main__':
    assemble()
