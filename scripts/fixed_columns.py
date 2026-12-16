"""Build fixed-footprint vertical CF profiles, with no extrapolation."""
import numpy as np,csv,json,hashlib
from pathlib import Path
from scipy.ndimage import label

def write(path,data):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        w.writeheader();w.writerows(data)

def build():
    out=Path('columns');out.mkdir(exist_ok=True)
    profiles=[];checks=[];peaks=[]
    files=sorted(Path('inputs/monthly').glob('*/*.npz'))
    assert len(files)==12
    for tile,top in [('N38E138',1200),('N30E130',1950)]:
        p=Path('cloud')/tile
        manifest=json.loads((p/'manifest.json').read_text())
        hashes=manifest['metadata']['diel_aggregation']['input_hashes']['monthly_accumulators']
        a,_,x,_,e,y=manifest['grid']['transform']
        z=np.load(p/'summary.npz')
        lab,n=label(z['mountain_class']>0,np.ones((3,3)))
        r,c=np.where(lab==np.bincount(lab.ravel())[1:].argmax()+1)
        h=z['dsm_height_m'][r,c].astype(float)
        lon=x+(c+.5)*a;lat=y+(r+.5)*e
        fx=lon*4;fy=(lat+90)*4
        base=np.floor(fy).astype(int)*1440+np.floor(fx).astype(int)
        u=fx%1;v=fy%1
        ids=base[:,None]+[0,1,1440,1441]
        weights=np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],axis=1)
        heights=np.arange(400,top+1,50)
        low=(h>=300)&(h<400)
        unique,rev=np.unique(ids,return_inverse=True)
        rev=rev.reshape(ids.shape)
        tables=[];errors=[]
        for month,file in enumerate(files,1):
            assert hashlib.sha256(file.read_bytes()).hexdigest()==hashes[str(month)]
            d=dict(np.load(file))
            lookup={k:i for i,k in enumerate(d['ids'])}
            offset=np.r_[0,np.cumsum(d['hi']-d['lo']+1)]
            table=np.full((len(unique),50),np.nan)
            for j,k in enumerate(unique):
                i=lookup[k];s=slice(offset[i],offset[i+1]);l=d['lo'][i];b=d['hi'][i]+1
                assert d['n_all'][:,i].sum()==320
                vals=d['s_all'][:,s].astype(float).sum(axis=0)/320
                vals[(d['n_above'][:,s]+d['n_below'][:,s]).sum(axis=0)>0]=np.nan
                table[j,l:b]=vals
            tables.append(table)
            ix=(h+100)/50;left=ix.astype(int);t=ix-left
            replay=sum(weights[:,j]*((1-t)*table[rev[:,j],left]+t*table[rev[:,j],left+1]) for j in range(4))
            errors.append(abs(replay-z['monthly_model_cloud_fraction_%02d'%month][r,c]).max())
        tables=np.array(tables)
        assert max(errors)<1e-6 and np.isfinite(errors).all(),errors
        eligible=np.isfinite(tables[:,:,(heights+100)//50]).all(axis=(0,2))[rev].all(axis=1)
        for lower in [300,400,500]:
            mask=eligible&(h>=lower)&(h<lower+100)
            levels=heights[heights>=lower+100]
            w=np.cos(np.radians(lat[mask]))
            cf=sum(weights[mask,j][None,:,None]*tables[:,rev[mask,j],:][:,:,(levels+100)//50] for j in range(4))
            assert np.isfinite(cf).all() and len(w)>0
            if lower==300:
                np.savez_compressed(out/(tile+'.npz'),cf=cf.astype('float32'),altitude_m=levels,month=np.arange(1,13),latitude=lat[mask],longitude=lon[mask],dsm_m=h[mask],row=r[mask],col=c[mask],area_weight=w)
            mean=np.average(cf,axis=1,weights=w)
            checks.append(dict(tile=tile,base_m=lower,pixels=len(w),available=int(((h>=lower)&(h<lower+100)).sum()),top_m=top,max_dsm=h.max(),replay_max=max(errors),stencils=len(np.unique(base[mask]))))
            for m,pr in enumerate(mean,1):
                k=pr.argmax()
                peaks.append(dict(tile=tile,base_m=lower,month=m,peak_m=levels[k],value=pr[k],edge='upper' if k==len(pr)-1 else 'lower' if k==0 else 'interior',top_value=pr[-1]))
                for level,val in zip(levels,pr):
                    profiles.append(dict(tile=tile,base_m=lower,month=m,level_m=level,mean_cf=val))
            if tile=='N30E130':
                for m in [2,6,7,8]:
                    diff=cf[m-1,:,np.where(levels==1550)[0][0]]-cf[m-1,:,np.where(levels==750)[0][0]]
                    checks[-1]['delta_'+str(m)]=np.average(diff,weights=w)
                    checks[-1]['pos_'+str(m)]=np.average(diff>0,weights=w)
    for x in checks:
        for k in checks[-1]:x.setdefault(k,None)
    for k,v in [('profiles',profiles),('peaks',peaks),('checks',checks)]:write(out/(k+'.csv'),v)
if __name__=='__main__':build()
