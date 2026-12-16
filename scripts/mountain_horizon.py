"""Upwind skyline diagnostics. No wind attenuation or deposition model."""
import numpy as np
import rasterio as rio
from scipy.ndimage import map_coordinates
from pathlib import Path
from scripts.mountain_flux import winds,normal,gradient,overlap
from scripts.mountain_lwc import inputs,top_share
from scripts.mountain_runs import write
from scripts.mountain_run_tiles import main as replay

def load_grid(tile):
    arrays=[]
    for name in ([tile,'N37E138'] if tile=='N38E138' else [tile]):
        with rio.open('dem/'+name+'.tif') as f:
            assert f.shape==(1200,1200) and f.crs.to_epsg()==4326
            assert np.allclose(f.xy(0,0),(int(name[4:]),int(name[1:3])+1),rtol=0,atol=1e-8)
            arrays.append(f.read(1).astype(float))
    a=np.vstack(arrays)
    return (a[:-1,:-1]+a[:-1,1:]+a[1:,:-1]+a[1:,1:])/4

def skyline(z,r,c,dx,dy,n=32):
    result=np.empty((3,n,len(r)),dtype='f4')
    for k in range(n):
        theta=2*np.pi*k/n
        best=np.zeros(len(r))
        for dist in range(300,5001,100):
            up=map_coordinates(z,[r-dist*np.cos(theta)/dy,c+dist*np.sin(theta)/dx],
                               order=1,cval=np.nan)
            best=np.maximum(best,(up-z[r,c])/dist)
            if dist in (1000,3000,5000):
                result[(dist//1000-1)//2,k]=np.degrees(np.arctan(best))
    assert np.isfinite(result).all()
    return result

def source_sector(u,v,n):
    return np.floor(np.arctan2(-u,-v)*n/(2*np.pi)+.5).astype('i2')%n

def main():
    out=Path('horizon');out.mkdir(exist_ok=True)
    U,V=winds();_,L,_=inputs();rows=[];bands=[];cache={}
    def process(tile,m,cf,mix,r,c,w,h,tr,shape,field):
        u,v,l=map(field,(U,V,L))
        dx=111320*tr.a*w;dy=-111132*tr.e
        d=np.load(f'cloud/{tile}/summary.npz')['dsm_height_m'].astype(float)
        gx,gy=gradient(d,r,c,dx,dy,1)
        good=np.isfinite(gx+gy)
        flux=(normal(u,v,gx,gy)*l)[:,good]
        sectors={n:source_sector(u[:,good],v[:,good],n) for n in [16,32]}
        r,c,w,h,dx=[x[good] for x in [r,c,w,h,dx]]
        with rio.open(f'flux/{tile}_{m:02d}.tif') as f:
            base=f.read(f.descriptions.index('slope_flux_1')+1)[r,c]
            np.testing.assert_allclose(flux.mean(0),base,atol=1e-7)
        if m==2:
            z=load_grid(tile)
            assert np.max(abs(z[r,c]-h))<.0001
            cache[tile]=skyline(z,r,c,dx,dy)
        sky=cache[tile]
        total=flux.sum(0)
        def ratio(x,y):return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
        layers=dict(slope_flux=base)
        for n in [32,16]:
            for j,km in enumerate([1,3,5]):
                angles=sky[j,::32//n][sectors[n],np.arange(len(r))]
                if n==32:
                    layers[f'angle_{km}km']=ratio((flux*angles).sum(0),total)
                for cut in [5,10,15]:
                    exposed=(flux*(angles>=cut)).sum(0)
                    clear=(total-exposed)/168
                    fraction=np.dot(exposed,w)/np.dot(total,w)
                    rows.append(dict(tile=tile,month=m,sectors=n,km=km,cut_deg=cut,n=len(r),
                        flux_share=fraction,top20_overlap=overlap(base,clear,w)))
                    if n==32 and cut==10:
                        layers[f'share_{km}km']=ratio(exposed,total)
                        if km==5:
                            layers['below10_flux']=clear
                            for low in range(200,2000,200):
                                a=(h>=low)&(h<low+200)
                                if not a.any():continue
                                bands.append(dict(tile=tile,month=m,base_m=low,n=a.sum(),
                                    flux_share=np.dot(exposed[a],w[a])/np.dot(total[a],w[a]) if total[a].sum()>0 else '',
                                    avg_flux=np.average(base[a],weights=w[a]),below10_flux=np.average(clear[a],weights=w[a])))
        with rio.open(out/f'{tile}_{m:02d}.tif','w',driver='GTiff',height=shape[0],width=shape[1],
                count=len(layers),dtype='float32',nodata=-9999,crs='EPSG:4326',transform=tr,tiled=True,compress='deflate') as dst:
            for i,(name,val) in enumerate(layers.items(),1):
                grid=np.full(shape,-9999,'f4');grid[r,c]=np.where(np.isfinite(val),val,-9999)
                dst.write(grid,i);dst.set_band_description(i,name)
    replay(visit_fields=process)
    write(out/'sensitivity.csv',rows);write(out/'bands.csv',bands)
if __name__=='__main__':main()
