"""Terrain-intersected hourly ERA5 model cloud fraction. Full support only."""
from scripts.mountain_runs import write
import json
from pathlib import Path
import numpy as np
import rasterio as rio
from scipy.ndimage import label

def main(visit=None, visit_fields=None):
    out=Path('hourly');out.mkdir(exist_ok=True)
    table=[]
    for tile in ['N30E130','N38E138']:
        d=np.load(f'cloud/{tile}/summary.npz')
        transform=rio.Affine(*json.load(open(f'cloud/{tile}/manifest.json'))['grid']['transform'])
        lab,_=label(d['mountain_class']>0,np.ones((3,3)))
        r,c=np.where(lab==np.bincount(lab.ravel())[1:].argmax()+1)
        lat=transform.f+(r+.5)*transform.e;lon=transform.c+(c+.5)*transform.a
        x=lon*4;y=(lat+90)*4;u=x%1;v=y%1
        corners=(np.floor(y)*1440+np.floor(x)).astype(int)[:,None]+[0,1,1440,1441]
        weights=np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],axis=1)
        dsm=d['dsm_height_m'][r,c];area=np.cos(np.radians(lat))
        files=[np.load(f'raw/{m:02d}_{p}.npz') for m in (2,7) for p in range(4)]
        ids=files[0]['ids']
        assert all(np.array_equal(a['ids'],ids) for a in files)
        z,cf,lwc=[np.concatenate([a[k] for a in files]) for k in ('height_gpm','cf','clwc_kgkg')]
        ok=np.isin(corners,ids).all(1)
        for j,k in enumerate(ids):
            use=(corners==k).any(1)
            if use.any():
                assert np.all(np.diff(z[:,j],axis=1)<0)
                ok[use]&=(dsm[use]>=z[:,j,-1].max())&(dsm[use]<=z[:,j,0].min())
        indices=[]
        for j,k in enumerate(ids):
            w=(weights[ok]*(corners[ok]==k)).sum(1)
            if w.any():indices.append((j,w))
        for mi,m in enumerate([2,7]):
            def field(arr):
                return np.array([sum(w*np.interp(dsm[ok],z[t,j,::-1],arr[t,j,::-1]) for j,w in indices)
                                 for t in range(mi*168,(mi+1)*168)],dtype=np.float32)
            a=field(cf);b=field(lwc)*1e6
            assert ((a>=0)&(a<=1)).all() and ((b>=0)&(b<1e5)).all()
            if visit_fields is not None:
                visit_fields(tile,m,a,b,r[ok],c[ok],area[ok],dsm[ok],transform,lab.shape,field)
                continue
            if visit is not None:
                visit(tile,m,a,r[ok],c[ok],area[ok],dsm[ok],transform,lab.shape)
                continue
            layers=dict(mean_cf=a.mean(0),mean_liquid_mgkg=b.mean(0))
            for cut in [25,50,75]:
                active=a>=cut/100
                run=longest=np.zeros(a.shape[1],int)
                for line in active:
                    run=(run+1)*line;longest=np.maximum(longest,run)
                for key,val in dict(samples=active.sum(0),starts=(~active[:-1]&active[1:]).sum(0),
                                    longest_samples=longest,left_active=active[0],right_active=active[-1]).items():
                    layers[f'cf{cut}_{key}']=val
            with rio.open(out/f'{tile}_2020{m:02d}.tif','w',driver='GTiff',width=lab.shape[1],height=lab.shape[0],
                          count=len(layers),dtype='float32',crs='EPSG:4326',transform=transform,nodata=-9999,
                          tiled=True,compress='deflate') as dst:
                for i,(name,val) in enumerate(layers.items(),1):
                    grid=np.full(lab.shape,-9999,'f4');grid[r[ok],c[ok]]=val
                    dst.write(grid,i);dst.set_band_description(i,name)
            for lower in [-1,*range(0,2000,200)]:
                mask=np.ones(len(r),bool) if lower<0 else (dsm>=lower)&(dsm<lower+200)
                if not mask.any():continue
                row=dict(tile=tile,month=m,base_m=lower,candidate=int(mask.sum()),valid=int((ok&mask).sum()))
                for key,val in layers.items():
                    row[key]=np.average(val[mask[ok]],weights=area[ok&mask]) if row['valid'] else ''
                table.append(row)
    if table:write(out/'terrain.csv',table)
if __name__=='__main__':main()
