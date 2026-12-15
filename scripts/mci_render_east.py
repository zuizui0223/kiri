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
    w,s=int(name[4:]),int(name[1:3])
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
    (out/(name+'.json')).write_text(json.dumps(q))
    print(q,flush=True)
    return q

if __name__=='__main__':
    clim=load_climatology('acc')
    assert clim.year_bounds==(1991,2020) and clim.coverage_complete
    part=int(sys.argv[1])
    if part==0:
        for name,strict,support in [
        ('N30E130','4443c89232370555dd89ad88feae6566ae7b200377bac311545c5a0b4af9ccda','22ddfbe6c61d562417fe6bd920263403ad4374adf794e30b6bc499396ccb51d7'),
        ('N23E120','629a68ebcb9504d0797f82ac74d8505f304cc69d2fa8939eaded9792dd981f0c','ef3df12a2dcd4c4e16d2ae45bd9cb485b0b84bb5783dfddacabe354f26522c24')]:
            q=render(clim,name,'test')
            assert (q['strict'],q['support'])==(strict,support)
    names=["N30E129","N30E140","N31E129","N31E131","N32E129","N32E130","N32E131","N32E132","N32E133","N32E139","N33E129","N33E130","N33E131","N33E132","N33E133","N33E134","N33E135","N33E136","N33E139","N34E129","N34E130","N34E131","N34E132","N34E133","N34E134","N34E135","N34E136","N34E137","N34E138","N34E139","N35E129","N35E132","N35E133","N35E134","N35E135","N35E136","N35E137","N35E139","N35E140","N36E129","N36E133","N36E135","N36E136","N36E139","N36E140","N37E129","N37E130","N37E136","N37E137","N37E138","N37E139","N37E140","N38E139","N38E141","N39E139","N39E140","N39E141","N39E142","N40E129","N40E139","N40E140","N40E141","N41E129","N41E139","N41E140","N41E141","N42E129","N42E130","N42E131","N42E132","N42E133","N42E134","N42E139","N42E140","N42E141","N42E142","N42E143","N43E129","N43E130","N43E131","N43E132","N43E133","N43E134","N43E135","N43E140","N43E141","N43E143","N43E144","N43E145","N44E129","N44E130","N44E131","N44E132","N44E133","N44E134","N44E135","N44E136","N44E141","N44E142","N44E143","N44E144","N44E145","N45E129","N45E130","N45E131","N45E132","N45E133","N45E134","N45E135","N45E136","N45E137","N45E140","N45E141","N45E142"]
    failed=[]
    for i,t in enumerate(names[part::19]):
        try:render(clim,t,i)
        except Exception:
            traceback.print_exc()
            failed.append(t)
    if failed:raise RuntimeError(failed)
