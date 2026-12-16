"""Encode only Kapos land cells, with shared climatology and full COG readback."""
from scripts.mci_pilot import load_climatology,point_layers,kapos_inputs,tile_spec,mci
from scripts.global_tile_pilot import terrain
import rasterio as rio
from rasterio.shutil import copy
from affine import Affine
from pathlib import Path
import numpy as np
import json,sys,hashlib,time,traceback

keys=['annual']+[f'{i:02}' for i in range(1,13)]+['day','night']+[f'{p}_{i:02}' for p in ['day','night'] for i in range(1,13)]
def render(clim,name,folder):
    w,s=int(name[4:])*(-1 if name[3]=='W' else 1),int(name[1:3])*(-1 if name[0]=='S' else 1)
    spec=tile_spec(w,s,3)
    assert name==spec['id']
    for trial in range(3):
        try:
            z,lc,land,valid,meta=terrain(w,s,spec)
            break
        except Exception:
            if trial==2:raise
            time.sleep(5*(trial+1))
    slope,rng,_=kapos_inputs(z,s+.5)
    kap=mci.kapos_classes(z,slope,rng)
    y,x=np.where(valid&(kap>0))
    mask=np.zeros(z.shape,'u1')
    buf=np.full((39,*z.shape),65535,'uint16')
    for start in range(0,len(x),100000):
        i=y[start:start+100000];j=x[start:start+100000]
        a=point_layers(clim,w+(j+.5)/1200,s+1-(i+.5)/1200,z[i,j].astype(float))
        share=a['below_lowest_level_share'].astype('f4')
        v=np.array([a['cif_'+k] for k in keys],dtype='f4')
        good=np.isfinite(v).all(0)
        ok=good&(share==0)
        mask[i,j]=np.select([ok,good&(share>0)&(share<=1)],[1,2],3)
        assert ((v[:,ok]>=0)&(v[:,ok]<=1)).all()
        buf[:,i[ok],j[ok]]=np.rint(v[:,ok].astype(float)*50000)
    out=Path('out')/str(folder)
    out.mkdir(parents=True,exist_ok=True)
    q={'tile':name,'counts':np.bincount(mask.ravel(),minlength=4).tolist()}
    for suffix,v,nd,desc,scale in [('strict',buf,65535,keys,.00002),('support',mask[None],None,['support'],1)]:
        dst=out/(name+'_1991_2020_'+suffix+'.tif')
        with rio.open('stage.tif','w',driver='GTiff',width=1200,height=1200,transform=Affine(*spec['transform']),crs='EPSG:4326',dtype=v.dtype,count=len(v),nodata=nd) as f:
            f.write(v);f.descriptions=tuple(desc);f.scales=[scale]*len(v)
            f.update_tags(product='Kiri MCI beta 1991-2020',sampling='4 days per month x 8 UTC slots; uncalibrated ERA5 cloud fraction at DSM height',support='0 outside, 1 strict, 2 substituted, 3 missing',kapos='K1-6, range truncated at edges',attribution='Contains modified Copernicus DEM GLO-90, ESA WorldCover 2021 and Copernicus Climate Change Service ERA5 information')
        copy('stage.tif',dst,driver='COG',compress='DEFLATE',resampling='NEAREST')
        with rio.open(dst) as f:
            assert f.scales[0]==scale and f.nodata==nd and f.descriptions==tuple(desc) and np.array_equal(f.read(),v)
        q[suffix]=hashlib.sha256(v.tobytes()).hexdigest()
    ok=mask==1
    if ok.any():
        q['means']={k:float(v[ok].mean()/50000) for k,v in zip(keys,buf)}
        delta=buf[14,ok].astype('i4')-buf[13,ok]
        q.update(night_higher=int((delta>0).sum()),day_higher=int((delta<0).sum()),mean_z=float(z[ok].mean()))
    (out/(name+'.json')).write_text(json.dumps(q))
    print(q,flush=True)
    return q


if __name__=='__main__':
    clim=load_climatology('acc')
    assert clim.year_bounds==(1991,2020) and clim.coverage_complete
    part=int(sys.argv[1])
    folder=Path('stats')
    folder.mkdir(exist_ok=True)
    for t in json.load(open('config/mci_b04.json'))['tiles'][part::15]:
        name=t['name']
        rec=json.load(open('terrain/'+name+'.json'))
        if rec['mountain']==0:
            rec['status']='no_mountain' if rec['finite'] else 'empty_dem'
        else:
            try:
                rec.update(render(clim,name,'maps'))
                rec['status']='ok' if rec['counts'][1] else 'no_strict'
            except ValueError as e:
                if str(e)!='no classified non-water land':raise
                rec['status']='no_land'
        (folder/(name+'.json')).write_text(json.dumps(rec))
