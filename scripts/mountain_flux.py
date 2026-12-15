"""Potential horizontal and terrain-normal cloud liquid transport."""
from pathlib import Path
import numpy as np
import rasterio as rio
from scripts.mountain_run_tiles import main as replay
from scripts.mountain_lwc import inputs,top_share
from scripts.mountain_runs import write

def winds():
    parts=[]
    for month in (2,7):
        for part in range(4):
            name=f'{month:02d}_{part}.npz'
            with np.load('wind/'+name) as a,np.load('raw/'+name) as b:
                for k in ['utc','ids','level']:
                    if not np.array_equal(a[k],b[k]):raise ValueError(name+k)
                x=np.stack([a['u'],a['v']])
                assert x.shape==(2,42,10,47) and np.all(np.abs(x)<200)
                parts.append(x)
    return np.concatenate(parts,axis=1)

def gradient(z,r,c,dx,dy,k):
    if not ((r>=k)&(c>=k)&(r+k<z.shape[0])&(c+k<z.shape[1])).all():raise ValueError('edge')
    return (z[r,c+k]-z[r,c-k])/(2*k*dx),(z[r-k,c]-z[r+k,c])/(2*k*dy)

def normal(u,v,gx,gy):
    return np.maximum(0,u*gx+v*gy)/np.sqrt(1+gx*gx+gy*gy)

def overlap(a,b,w):
    return np.average(np.minimum(top_share(a,w),top_share(b,w)),weights=w)/.2

def main():
    out=Path('flux');out.mkdir(exist_ok=True)
    u0,v0=winds();_,liquid,_=inputs()
    results=[];sensitivity=[];aspects=[]
    def calc(tile,m,cf,mix,r,c,w,h,tr,shape,field):
        u,v,L=map(field,(u0,v0,liquid))
        with rio.open(f'liquid/{tile}_{m:02d}.tif') as f:
            np.testing.assert_allclose(L.mean(0,dtype=float),f.read(1)[r,c],rtol=1e-6)
        speed=np.hypot(u,v)
        mean=lambda a:a.mean(0,dtype=float)
        conc=mean(L);horizontal=mean(L*speed);product=conc*mean(speed)
        z=np.load(f'cloud/{tile}/summary.npz')['dsm_height_m'].astype(float)
        dx=111320*tr.a*w;dy=-111132*tr.e
        layers=dict(lwc_gm3=conc,speed_ms=mean(speed),horizontal=horizontal,
                    east=mean(L*u),north=mean(L*v),product_means=product)
        for k in (1,3,5):
            gx,gy=gradient(z,r,c,dx,dy,k)
            proj=normal(u,v,gx,gy)
            layers['slope_flux_'+str(k)]=mean(L*proj)
            if k==1:
                layers['slope_deg']=np.rad2deg(np.arctan(np.hypot(gx,gy)))
                layers['upslope_azimuth']=np.where((gx==0)&(gy==0),np.nan,np.degrees(np.arctan2(gx,gy))%360)
            del proj
        primary=layers['slope_flux_1']
        assert np.nanmax(primary-horizontal)<1e-6
        common=np.logical_and.reduce([np.isfinite(layers[f'slope_flux_{k}']) for k in [1,3,5]])
        key=dict(tile=tile,month=m)
        for k in [1,3,5]:
            y=layers[f'slope_flux_{k}'];a=common
            sensitivity.append(dict(**key,offset=k,valid=np.isfinite(y).sum(),common=a.sum(),
                avg=np.average(y[a],weights=w[a]),vs_primary=overlap(primary[a],y[a],w[a]),
                vs_lwc=overlap(conc[a],y[a],w[a]),vs_horizontal=overlap(horizontal[a],y[a],w[a])))
        # Downslope bearings describe the direction the slope faces.
        facing=(layers['upslope_azimuth']+180+22.5)%360
        for lower in [-1,*range(200,2000,200)]:
            mask=np.ones(len(h),bool) if lower<0 else (h>=lower)&(h<lower+200)
            a=mask&np.isfinite(primary)
            if not a.any():continue
            avg=lambda y:np.average(y[a],weights=w[a])
            for sector,direction in enumerate(['N','NE','E','SE','S','SW','W','NW']):
                sel=a&(facing>=45*sector)&(facing<45*(sector+1))
                if not sel.any():continue
                def part(x):return np.average(x[sel],weights=w[sel])
                aspects.append(dict(**key,base_m=lower,aspect=direction,n=sel.sum(),
                    elevation=part(h),slope_deg=part(layers['slope_deg']),lwc=part(conc),
                    horizontal=part(horizontal),slope_flux=part(primary)))
            results.append(dict(**key,base_m=lower,n=mask.sum(),valid=a.sum(),mean_lwc=avg(conc),
                 speed=avg(layers["speed_ms"]),horizontal=avg(horizontal),slope_flux=avg(primary),
                 product_means=avg(product),east=avg(layers['east']),north=avg(layers['north']),
                 lwc_horizontal=overlap(conc[a],horizontal[a],w[a]),lwc_slope=overlap(conc[a],primary[a],w[a]),
                 horizontal_slope=overlap(horizontal[a],primary[a],w[a])))
        with rio.open(out/f'{tile}_{m:02d}.tif','w',driver='GTiff',height=shape[0],width=shape[1],
                count=len(layers),dtype='float32',nodata=-9999,crs='EPSG:4326',transform=tr,tiled=True,compress='deflate') as dst:
            for i,(name,val) in enumerate(layers.items(),1):
                grid=np.full(shape,-9999,'f4');grid[r,c]=np.where(np.isfinite(val),val,-9999)
                dst.write(grid,i);dst.set_band_description(i,name)
    replay(visit_fields=calc)
    write(out/'aspects.csv',aspects)
    write(out/'bands.csv',results);write(out/'scale.csv',sensitivity)
if __name__=='__main__':main()
