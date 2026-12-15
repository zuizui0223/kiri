"""Pack complete sampled normals. Keep terrain support separate from the index."""
import sys
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.shutil import copy

def pack(src):
    with rio.open(src) as d:
        assert d.tags()['years']=='(1991, 2020)' and d.shape==(1200,1200)
        keys=['annual']+[f'{i:02}' for i in range(1,13)]+['day','night']
        keys += [f'{phase}_{i:02}' for phase in ('day','night') for i in range(1,13)]
        assert d.tags()['coverage']=='complete'
        idx={key:i for i,key in enumerate(d.descriptions,1)}
        assert len(idx)==d.count and None not in idx
        mt=np.isin(d.read(idx['kapos_class']),range(1,7))
        share=d.read(idx['below_lowest_level_share'])
        vals=d.read([idx['cif_'+k] for k in keys])
        valid=np.isfinite(vals).all(axis=0)
        ok=mt & (share==0) & valid
        support=np.select([ok,mt & valid & (share>0) & (share<=1),mt],[1,2,3],0).astype('uint8')
        assert np.all((vals[:,ok]>=0)&(vals[:,ok]<=1))
        buf=np.full(vals.shape,65535,'uint16')
        buf[:,ok]=np.rint(vals[:,ok].astype(float)*50000)
        for suffix,a,nodata,desc,scale in [('strict',buf,65535,keys,2e-5),('support',support[None],None,['support'],1)]:
            dest=src.with_name(src.name[:7]+'_1991_2020_'+suffix+'.tif')
            with rio.open('stage.tif','w',driver='GTiff',width=d.width,height=d.height,
                          transform=d.transform,crs=d.crs,dtype=a.dtype,count=len(a),nodata=nodata) as w:
                w.write(a)
                w.scales=[scale]*len(a)
                w.descriptions=tuple(desc)
                w.update_tags(product='Kiri MCI beta 1991-2020',attribution=d.tags()['attribution'],
                              sampling='4 days per month x 8 UTC slots, uncalibrated ERA5 cloud fraction at DSM height',
                              support='0 outside, 1 strict, 2 substituted, 3 missing',kapos=d.tags()['kapos'])
            copy('stage.tif',dest,driver='COG',compress='DEFLATE',resampling='NEAREST')
            with rio.open(dest) as q:
                assert q.scales[0]==scale and q.transform==d.transform and np.array_equal(q.read(),a)
            Path('stage.tif').unlink()
            print(dest,int(ok.sum()),np.bincount(support.ravel(),minlength=4),dest.stat().st_size)

if __name__=='__main__':
    path,=Path(sys.argv[1]).glob('*_mci_v1_pilot.tif')
    pack(path)
