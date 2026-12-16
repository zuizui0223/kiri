"""Dry-lift terrain scenarios at hourly wind bearings. No deposition correction."""
from pathlib import Path
import csv
import numpy as np
import rasterio as rio
from scipy.ndimage import map_coordinates
from scripts.mountain_horizon import load_grid
from scripts.mountain_flux import winds
from scripts.mountain_run_tiles import main as replay
from scripts.mountain_runs import write
from scripts.parcel_lcl import bolton,numerical

OUT=Path('lift')
KEYS=['valid','source_cloud','source_sat','clear','short','ridge_only','net','high','high_ridge','high_net','low_net','high_clear','lift_m','lcl_m','near','cold_net','net01','net20']
def air(month):
    parts=[]
    for part in range(4):
        name=f'{month:02d}_{part}.npz'
        a=dict(np.load('sourceair/'+name));b=np.load('raw/'+name);c=np.load('thermo/'+name)
        idx=np.searchsorted(a['ids'],b['ids'])
        assert np.array_equal(a['ids'][idx],b['ids']) and np.array_equal(a['utc'],b['utc'])
        assert (a['level']==np.arange(109,138)).all() and np.array_equal(a['level'],b['level'][18:])
        for k,ref in [('T',c['T']),('q',c['q']),('z',b['height_gpm']),('cf',b['cf'])]:
            np.testing.assert_allclose(a[k][:,idx],ref[:,:,18:],atol=1e-5,rtol=1e-6)
        np.testing.assert_allclose(a['sp'][:,idx],c['sp'])
        A,B=a['pv'];ph=A+B*a['sp'][...,None]
        p=(ph[...,1:]+ph[...,:-1])/2
        assert (np.diff(a['z'],axis=-1)<0).all() and (np.diff(p,axis=-1)>0).all()
        assert (np.diff(a['ids'])>0).all()
        if part==0:ids=a['ids']
        assert np.array_equal(ids,a['ids'])
        parts.append((a['z'],np.stack([p,a['T'],a['q'],a['cf']],axis=-1)))
    z,vals=[np.concatenate(x) for x in zip(*parts)]
    return ids,z,vals

def interpolate(data,t,x,y,alt):
    ids,z,vals=data
    ix=np.floor(x).astype(int);iy=np.floor(y).astype(int)
    base=iy*1440+ix
    result=np.zeros((len(x),4))
    # Model levels are searched by height in each contributing column.
    zz=z[t,:,::-1];vv=vals[t,:,::-1,:]
    lookup=(zz+10000*np.arange(len(ids))[:,None]).ravel()
    assert (np.diff(lookup)>0).all()
    for ofs,w in [(0,(1-x%1)*(1-y%1)),(1,(x%1)*(1-y%1)),(1440,(1-x%1)*(y%1)),(1441,(x%1)*(y%1))]:
        j=np.searchsorted(ids,base+ofs)
        assert (ids[j]==base+ofs).all()
        k=np.clip(np.searchsorted(lookup,alt+10000*j)-j*zz.shape[1],1,zz.shape[1]-1)
        a=(alt-zz[j,k-1])/(zz[j,k]-zz[j,k-1])
        term=vv[j,k-1]+a[:,None]*(vv[j,k]-vv[j,k-1])
        term[((a<0)|(a>1))&(w>0)]=np.nan
        result+=w[:,None]*term
    return result.T

def classes(rise,crest,lcl,cloud,valid):
    source=valid&(cloud>=.05)
    sat=valid&~source&(lcl<=0)
    clear=valid&~source&~sat
    net=clear&(rise>=lcl)
    ridge=clear&(rise<lcl)&(crest>=lcl)
    short=clear&(crest<lcl)
    assert np.array_equal(valid.astype(int),source.astype(int)+sat+net+ridge+short)
    return source,sat,clear,short,ridge,net

def safe(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)

def run(month=None):
    OUT.mkdir(exist_ok=True)
    U,V=winds();stats=[];samples=[];pair_stats=[];bands=[]
    pairs=[x for x in csv.DictReader(open('horizon/pair_check.csv')) if x['retained']=='1']
    def process(tile,m,cf,mix,r,c,w,h,tr,shape,field):
        if month and month!=m:return
        data=air(m)
        grid=load_grid(tile)
        with rio.open(f'flux/{tile}_{m:02d}.tif') as f:
            good=f.read(7)[r,c]>=0
        u,v=[field(k)[:,good] for k in (U,V)]
        r,c,w,h=[a[good] for a in (r,c,w,h)]
        assert np.max(abs(grid[r,c]-h))<.0001
        dx=111320*tr.a*w;dy=-111132*tr.e
        key=dict(tile=tile,month=m)
        if tile=='N30E130':
            idx={(i,j):k for k,(i,j) in enumerate(zip(r,c))}
            pi=np.array([idx[int(a['row']),int(a['col'])] for a in pairs])
        scenarios=[(1,100),(3,100),(5,100),(5,200)]
        sums={s:np.zeros((len(KEYS),len(r))) for s in scenarios}
        per={s:[] for s in scenarios}
        conditions={s:[] for s in scenarios}
        for t in range(168):
            theta=np.arctan2(-u[t].astype(float),-v[t].astype(float))
            move=np.hypot(u[t],v[t])>=1
            dr=-np.cos(theta)/dy;dc=np.sin(theta)/dx
            top=h.copy().astype(float);tan=np.zeros(len(h))
            for distance in range(100,5001,100):
                rr=r+dr*distance;cc=c+dc*distance
                terrain=map_coordinates(grid,[rr,cc],order=1,cval=np.nan)
                top=np.maximum(top,terrain)
                if distance>=300:tan=np.maximum(tan,(terrain-h)/distance)
                if distance not in [1000,3000,5000]:continue
                assert np.isfinite(top).all()
                x=(tr.c+(cc+.5)*tr.a)*4;y=(tr.f+(rr+.5)*tr.e+90)*4
                for agl in ([100,200] if distance==5000 else [100]):
                    scenario=(distance//1000,agl)
                    p,T,q,cloud=interpolate(data,t,x,y,terrain+agl)
                    valid=move&np.isfinite(p+T+q+cloud)&(q>0)
                    lcl=np.full(len(h),np.nan)
                    lcl[valid]=bolton(p[valid],T[valid],q[valid])
                    rise=h-terrain;peak=top-terrain
                    source,sat,clear,short,ridge,net=classes(rise,peak,lcl,cloud,valid)
                    high=valid&(tan>=np.tan(np.radians(10)))
                    test=valid&(lcl>0)&(rise>=lcl)
                    values=[valid,source,sat,clear,short,ridge,net,high,high&ridge,high&net,~high&net,high&clear,
                       np.where(clear,np.maximum(rise,0),0),np.where(clear,lcl,0),clear&(abs(rise-lcl)<=10),
                       net&(T-9.80665*lcl/1004<273.15),test&(cloud<.01),test&(cloud<.20)]
                    for dest,a in zip(sums[scenario],values):dest+=a
                    if tile=='N30E130':
                        per[scenario].append(np.stack([valid[pi],clear[pi],net[pi],ridge[pi],high[pi]]))
                        conditions[scenario].append(np.stack([rise[pi],peak[pi],lcl[pi],cloud[pi],np.hypot(u[t,pi],v[t,pi])]))
                    if scenario==(5,100):
                        j=np.flatnonzero(valid)[::251]
                        samples.append(np.column_stack([p[j],T[j],q[j],lcl[j],rise[j]]))
        for (km,agl),arr in sums.items():
            info=dict(**key,km=km,launch_agl=agl)
            d=dict(zip(KEYS,arr))
            def row(mask):
                vals={k:np.average(a[mask],weights=w[mask]) for k,a in d.items()}
                return dict(**info,n=int(mask.sum()),**vals)
            stats.append(row(np.ones(len(h),bool)))
            if (km,agl)==(5,100):
                for lower in range(200,2000,200):
                    mask=(h>=lower)&(h<lower+200)
                    if mask.any():bands.append(dict(**row(mask),base_m=lower))
                out={k:d[k] for k in KEYS[:12]}
                out.update(mean_rise=safe(d['lift_m'],d['clear']),mean_lcl=safe(d['lcl_m'],d['clear']),
                           net_share=safe(d['net'],d['clear']),ridge_share=safe(d['ridge_only'],d['clear']))
                with rio.open(OUT/f'{tile}_{m:02d}.tif','w',driver='GTiff',height=shape[0],width=shape[1],
                         count=len(out),dtype='float32',nodata=-9999,crs='EPSG:4326',transform=tr,tiled=True,compress='deflate') as dst:
                    for i,(name,a) in enumerate(out.items(),1):
                        image=np.full(shape,-9999,'f4');image[r,c]=np.where(np.isfinite(a),a,-9999)
                        dst.write(image,i);dst.set_band_description(i,name)
            if tile=='N30E130':
                mat=np.stack(per[km,agl])
                cond=np.stack(conditions[km,agl])
                np.savez_compressed(OUT/f'sources_{m:02d}_{km}_{agl}.npz',pair=[int(a['pair']) for a in pairs],
                    rise=cond[:,0],peak=cond[:,1],lcl=cond[:,2],cloud=cond[:,3],speed=cond[:,4],
                    valid=mat[:,0],clear=mat[:,1],net=mat[:,2],ridge=mat[:,3],high=mat[:,4])
                for j in range(0,len(pi),2):
                    both=mat[:,1,j]&mat[:,1,j+1]
                    rec=dict(**info,pair=pairs[j]['pair'],both_clear=both.sum())
                    for side,k in [('A',j),('B',j+1)]:
                        for name,col in [('net',2),('ridge',3),('sky',4)]:
                            rec[side+'_'+name]=int(mat[both,col,k].sum())
                        rec[side+'_valid']=int(mat[:,0,k].sum())
                    pair_stats.append(rec)
            print(info,stats[-1]['net'],flush=True)
    replay(visit_fields=process)
    p,T,q,a,rise=np.vstack(samples).T
    ref=numerical(p,T,q)
    err=np.abs(a-ref)
    checks=[dict(month=month,n=len(err),mae_m=err.mean(),p95_m=np.percentile(err,95),max_m=err.max(),
                 discordant=np.sum(((a>0)&(rise>=a))!=((ref>0)&(rise>=ref))))]
    for name,rows in [('regions',stats),('bands',bands),('pairs',pair_stats),('lcl_check',checks)]:
        suffix=f'_{month:02d}' if month else ''
        write(OUT/(name+suffix+'.csv'),rows)
def merge():
    for name in ('regions','bands','pairs','lcl_check'):
        rows=[]
        for m in [2,7]:
            with open(OUT/f'{name}_{m:02d}.csv') as f:rows.extend(csv.DictReader(f))
        write(OUT/(name+'.csv'),rows)

if __name__=='__main__':
    import sys
    if len(sys.argv)==1:
        for month in [2,7]:run(month)
        merge()
    elif sys.argv[1]=='merge':merge()
    else:run(int(sys.argv[1]))
