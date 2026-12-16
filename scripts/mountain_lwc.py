"""Terrain profiles of grid-mean cloud liquid mass per air volume."""
from pathlib import Path
import numpy as np
import rasterio as rio
from scripts.mountain_runs import write
from scripts.mountain_run_tiles import main as replay

def density(T,q,sp,pv):
    T,q,sp,pv=[np.asarray(v,float) for v in [T,q,sp,pv]]
    if T.shape!=q.shape or T.shape[:-1]!=sp.shape or pv.shape!=(2,T.shape[-1]+1):
        raise ValueError('dimensions')
    if not (((T>150)&(T<350)).all() and ((q>=0)&(q<.1)).all() and ((sp>20000)&(sp<110000)).all()):
        raise ValueError('T, q or sp unsupported')
    ph=pv[0]+sp[...,None]*pv[1]
    if not (np.diff(ph,axis=-1)>0).all() or not np.allclose(ph[...,-1],sp):
        raise ValueError('pressure order')
    p=(ph[...,1:]+ph[...,:-1])/2
    return p/(287.05*T*(1+.6077*q))

def inputs():
    rho=[];lwc=[];checks=[]
    for m in (2,7):
        for part in range(4):
            name=f'{m:02d}_{part}.npz'
            a=np.load('raw/'+name);b=np.load('thermo/'+name)
            for k in ['utc','ids','level']:
                if not np.array_equal(a[k],b[k]):raise ValueError(name+k)
            assert np.array_equal(a['level'],np.arange(91,138))
            assert np.array_equal(a['utc'],np.datetime64(f'2020-{m:02d}-01T00','h')+part*42+np.arange(42))
            d=density(b['T'],b['q'],b['sp'],b['pv'])
            v=a['clwc_kgkg']*d*1000
            assert np.isfinite(v).all() and (v>=0).all()
            checks.append(dict(file=name,n=v.size,min_rho=d.min(),max_rho=d.max(),max_gm3=v.max()))
            rho.append(d);lwc.append(v)
    return np.concatenate(rho),np.concatenate(lwc),checks

def top_share(x,w):
    order=np.argsort(-x);target=.2*w.sum()
    threshold=x[order[np.searchsorted(np.cumsum(w[order]),target)]]
    sel=x>threshold;ties=x==threshold
    return sel.astype(float)+ties*((target-w[sel].sum())/w[ties].sum())

def main():
    out=Path('liquid');out.mkdir(exist_ok=True)
    densities,values,checks=inputs()
    bands=[];comp=[];sensitivity=[]
    def calculate(tile,m,cf,mix,r,c,w,h,tr,shape,field):
        lwc=field(values)
        rho=field(densities)
        assert np.isfinite(lwc).all() and (lwc>=0).all()
        active=cf>=.5
        starts=(~active[:-1]&active[1:]).sum(0)
        count=active.sum(0)
        mass=(lwc*active).sum(0,dtype=float)
        mean=lwc.mean(0,dtype=float)
        layers=dict(mean_g_m3=mean,p95_g_m3=np.quantile(lwc,.95,axis=0),max_g_m3=lwc.max(0),
                    mean_density_kg_m3=rho.mean(0),mean_mix_mg_kg=mix.mean(0),cf50_samples=count,
                    cf50_starts=starts,cf50_mean_g_m3=np.divide(mass,count,out=np.full(len(h),np.nan),where=count>0))
        for cut in [.25,.5,.75]:
            below=cf<cut
            sensitivity.append(dict(tile=tile,month=m,cut=cut,
                below_share=np.average(below.mean(0),weights=w),
                water_below=np.average((lwc*below).sum(0,dtype=float),weights=w)/np.average(lwc.sum(0,dtype=float),weights=w)))
        for low in [-1,*range(200,2000,200)]:
            mask=(h>=low)&(h<low+200) if low>=0 else np.ones(len(h),bool)
            if not mask.any():continue
            def avg(x):return np.average(x[mask],weights=w[mask])
            row=dict(tile=tile,month=m,base_m=low,n=mask.sum())
            row.update({k:avg(v) for k,v in layers.items() if k!='cf50_mean_g_m3'})
            row['cf50_pooled_g_m3']=avg(mass)/avg(count) if avg(count)>0 else ''
            row['liquid_share_below50']=1-avg(mass)/(168*avg(mean)) if avg(mean)>0 else ''
            bands.append(row)
        for key in ['cf50_starts','cf50_samples','mean_mix_mg_kg']:
            x=layers[key];p=top_share(x,w);q=top_share(mean,w)
            comp.append(dict(tile=tile,month=m,indicator=key,cut=x[p>0].min(),
                matched_share=np.average(np.minimum(p,q),weights=w)/.2,
                elev_indicator=np.average(h,weights=w*p),elev_lwc=np.average(h,weights=w*q)))
        with rio.open(out/f'{tile}_{m:02d}.tif','w',driver='GTiff',height=shape[0],width=shape[1],
            count=len(layers),dtype='float32',nodata=-9999,crs='EPSG:4326',transform=tr,tiled=True,compress='deflate') as dst:
            for i,(name,val) in enumerate(layers.items(),1):
                grid=np.full(shape,-9999,'f4');grid[r,c]=np.where(np.isfinite(val),val,-9999)
                dst.write(grid,i);dst.set_band_description(i,name)
    replay(visit_fields=calculate)
    for k,v in [('bands',bands),('overlap',comp),('checks',checks),('thresholds',sensitivity)]:write(out/(k+'.csv'),v)
if __name__=='__main__':main()
