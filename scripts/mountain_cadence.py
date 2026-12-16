"""Terrain-level hourly runs, gaps, and all-offset subsampling diagnostics."""
from pathlib import Path
import numpy as np
import rasterio as rio
from scripts.mountain_run_tiles import main as replay
from scripts.mountain_runs import write

def longest(x):
    n=np.zeros(x.shape[1],int);best=n.copy()
    for row in x:
        n=(n+1)*row
        best=np.maximum(n,best)
    return best

def features(x):
    n=np.zeros(x.shape[1],int);complete=n.copy();seen=n.astype(bool)
    for row in x:
        complete=np.maximum(complete,n*(seen&row))
        seen|=row
        n=(n+1)*~row
    y=longest(~x)
    edge=np.maximum(np.argmax(x,0),np.argmax(x[::-1],0))
    tied=((edge==y)|~seen)&(y>0)
    return dict(samples=x.sum(0),starts=(~x[:-1]&x[1:]).sum(0),longest=longest(x),
        gap=y,gap_edge=tied,inside_gap=np.where(complete>0,complete,np.nan))

def thin(x,step,f):
    assert x.shape[0]%step==0
    # A known hourly start is first sampled at one of its first step positions.
    # Starts visible in the first coarse sample have no preceding coarse observation.
    age=np.zeros(x.shape[1],int);hit=age.copy();left=age.copy()
    for i,row in enumerate(x):
        age=(age+1)*row
        first=row&(age<=step)&(age<=i)
        hit+=first
        if i<step:left+=first
    hits=hit/step
    sub=[];errors=[];spans=[]
    for k in range(step):
        a=x[k::step]
        sub.append((~a[:-1]&a[1:]).sum(0))
        errors.append(abs(a.sum(0)*step-f['samples']))
        spans.append(abs(np.maximum(longest(a)-1,0)*step-np.maximum(f['longest']-1,0)))
    mean=np.mean(sub,0)
    assert (hits<=f['starts']+1e-8).all() and (hits>=mean-1e-8).all()
    merged=hits-mean-left/step
    assert (merged>=-1e-8).all()
    return dict(detected=mean,missed=f['starts']-hits,merged=np.maximum(0,merged),left=left/step,
        sample_mae=np.mean(errors,0),span_mae=np.mean(spans,0)),sub

def main():
    out=Path('cadence');out.mkdir(exist_ok=True)
    rows=[];phases=[]
    def process(tile,m,a,r,c,w,h,tr,shape):
        masks=[(-1,np.ones(len(h),bool))]+[(i,(h>=i)&(h<i+200)) for i in range(200,2000,200)]
        layers={}
        for cut in (25,50,75):
            x=a>=cut/100;f=features(x)
            data=f.copy();offsets={}
            for step in [3,6]:
                res,sub=thin(x,step,f)
                offsets[step]=sub
                data.update({f'{name}_{step}h':v for name,v in res.items()})
            for lower,b in masks:
                if not b.any():continue
                key=dict(tile=tile,month=m,cut=cut,base_m=lower,n=b.sum())
                def avg(v):
                    valid=b&np.isfinite(v)
                    return np.average(v[valid],weights=w[valid]) if valid.any() else ''
                row=dict(**key,inside_share=avg(np.isfinite(f['inside_gap'])))
                row.update({name:avg(v) for name,v in data.items()})
                for step,sub in offsets.items():
                    row[f'loss_{step}h']=1-row[f'detected_{step}h']/row['starts'] if row['starts'] else ''
                    for k,v in enumerate(sub):
                        phases.append(dict(**key,step=step,offset=k,starts=avg(v)))
                rows.append(row)
            if cut==50:layers=data
        with rio.open(out/f'{tile}_{m:02d}.tif','w',driver='GTiff',height=shape[0],width=shape[1],
                      count=len(layers),dtype='float32',nodata=-9999,crs='EPSG:4326',transform=tr,tiled=True,compress='deflate') as dst:
            for i,(name,v) in enumerate(layers.items(),1):
                grid=np.full(shape,-9999,dtype='f4');grid[r,c]=np.where(np.isfinite(v),v,-9999)
                dst.write(grid,i);dst.set_band_description(i,name)
    replay(process)
    write(out/'summary.csv',rows);write(out/'phases.csv',phases)
if __name__=='__main__':main()
