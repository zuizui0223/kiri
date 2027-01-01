"""Assemble the four locked maps; no test images available to this step."""
import rasterio as rio,numpy as np,pandas as pd,hashlib
from pathlib import Path
from shutil import copyfile
out=Path('candidate');out.mkdir(exist_ok=True)
copyfile('docs/kyu47/MAP.md',out/'README.md')
selected={'Aso':'v12','Kirishima':'aspect','Kuju':'fixed','Yakushima':'mountain'}
rows=[];stats=[]
with rio.open('test37/kyushu37.tif') as ref:
    T=ref.transform
    merged=np.full((4,ref.height,ref.width),-9999,dtype='f')
    for n,(site,model) in enumerate(selected.items(),1):
        with rio.open(('maps46' if site=='Kuju' else 'units44')+'/'+site+'.tif') as src:
            assert src.crs==ref.crs and src.shape==(201,201)
            c,r=(~T)*(src.transform.c,src.transform.f)
            assert np.allclose([c,r],np.round([c,r]))
            r,c=round(r),round(c)
            assert src.transform.almost_equals(T*rio.Affine.translation(c,r))
            a=src.read(src.descriptions.index(model)+1)
            z,reg=ref.read([4,5],window=rio.windows.Window(c,r,201,201))
            b=ref.read(2,window=rio.windows.Window(c,r,201,201))
            ok=a!=src.nodata
            assert np.array_equal(ok,reg=={'Aso':1,'Kirishima':2,'Yakushima':3,'Kuju':4}[site])
            assert np.array_equal(b[ok],src.read(1)[ok]),site
            assert (z[ok]>=600).all() and np.all((a[ok]>=0)&(a[ok]<=1))
            tile=merged[:,r:r+201,c:c+201]
            assert (tile[0,ok]==-9999).all()
            tile[:,ok]=np.stack([a[ok],b[ok],np.full(ok.sum(),n),z[ok]])
            rows.append([n,site,model,r,c,ok.sum(),np.count_nonzero(a[ok]!=b[ok]),a[ok].mean(),b[ok].mean()])
            for level in np.unique(z[ok]//50):
                k=ok&(z//50==level)
                stats.append([site,level*50,k.sum(),a[k].mean(dtype=float),b[k].mean(dtype=float)])
    path=out/'RealFog_Kyushu_v1.3_candidate.tif'
    assert (merged[0]!=-9999).sum()==107618
    with rio.open(path,'w',driver='GTiff',width=ref.width,height=ref.height,transform=T,crs=ref.crs,dtype='float32',count=4,compress='deflate',tiled=True,nodata=-9999) as dst:
        dst.write(merged)
        dst.descriptions=('v13_candidate','v12_reference','mountain_id','DSM_m')
        dst.update_tags(author='zuizui0223',season='May-Oct',hours='09 12 15 JST',status='experimental, four mountain windows only')
    with rio.open(path) as dst:
        assert np.array_equal(dst.read(),merged)
pd.DataFrame(rows,columns='id site rule row col valid changed candidate v12'.split()).to_csv(out/'windows.csv',index=False)
pd.DataFrame(stats,columns='site band n candidate v12'.split()).to_csv(out/'bands.csv',index=False)
(out/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.name!='SHA256SUMS'))
print('DATA',rows)
