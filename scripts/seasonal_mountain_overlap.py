"""Mountain surface seasonal overlap and scale audit for Kiri v2."""
import csv,json,sys
from pathlib import Path
import numpy as np
import rasterio as rio
from affine import Affine
from scipy.ndimage import label

names=['annual_model_cloud_fraction']+['monthly_model_cloud_fraction_%02d'%m for m in range(1,13)]+['day_model_cloud_fraction','night_model_cloud_fraction']
days=np.array([31,28,31,30,31,30,31,31,30,31,30,31])
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def top(x,w,q):
    order=np.argsort(-x)
    cut=x[order[np.searchsorted(np.cumsum(w[order]),q*w.sum())]]
    return x>=cut
def overlap(a,b,w):
    inter=w[a&b].sum()
    return dict(area_a=w[a].sum(),area_b=w[b].sum(),both=inter,union=w[a|b].sum(),jaccard=inter/w[a|b].sum(),retained=inter/w[a].sum())
def build(root,out):
    out.mkdir(exist_ok=True,parents=True)
    compare=[]; stats=[]; check=[]; months=[]
    for tile in ['N38E138','N30E130']:
        p=root/'cloud'/tile
        grid=json.loads((p/'manifest.json').read_text())['grid']
        tr=Affine(*grid['transform'])
        z=np.load(p/'summary.npz')
        mask=z['mountain_class']>0
        lab,_=label(mask,np.ones((3,3)))
        main=lab==np.bincount(lab.ravel())[1:].argmax()+1
        if tile=='N30E130':
            old=np.load(root/'inputs/legacy_cloud/N30E130/summary.npz')
            with rio.open(root/'Kiri_MCI_N30E130_2011-2020_pilot.tif') as ds:
                assert ds.crs.to_epsg()==4326 and ds.transform.almost_equals(tr) and ds.count==15 and ds.nodata==65535
                for i,k in enumerate(names):
                    v=ds.read(i+1)
                    assert np.array_equal(v!=ds.nodata,mask)
                    v=v[mask]*ds.scales[i]+ds.offsets[i]
                    a=abs(v-old[k][mask]); b=abs(v-z[k][mask])
                    check.append(dict(metric=k,n=v.size,max_error_old=a.max(),max_error_v2=b.max(),outside_half_step_v2=int((b>1.001e-5).sum())))
        for domain,m in [('main',main),('tile',mask)]:
            rr,cc=np.where(m)
            w=6371**2*np.radians(tr.a)*(np.sin(np.radians(tr.f+rr*tr.e))-np.sin(np.radians(tr.f+(rr+1)*tr.e)))
            h=z['dsm_height_m'][m]
            annual=z[names[0]][m].astype(float)
            x=np.array([z[k][m] for k in names[1:13]],float)
            assert np.isfinite(x).all() and np.max(abs(np.average(x,axis=0,weights=days)-annual))<1e-6
            winter=np.average(x[[11,0,1]],axis=0,weights=days[[11,0,1]])
            summer=np.average(x[5:8],axis=0,weights=days[5:8])
            for q in [.1,.2,.3]:
                tag=dict(tile=tile,domain=domain,q=q)
                a,d,s=[top(v,w,q) for v in [annual,winter,summer]]
                mm=np.array([top(v,w,q) for v in x])
                count=mm.sum(axis=0)
                for key,i,j in [('DJF_JJA',d,s),('annual_DJF',a,d),('annual_JJA',a,s),('Feb_Jun',mm[1],mm[5]),('Feb_Jul',mm[1],mm[6])]:
                    compare.append(dict(**tag,pair=key,**overlap(i,j,w),height_a=np.average(h[i],weights=w[i]),height_b=np.average(h[j],weights=w[j])))
                stats.append(dict(**tag,area=w.sum(),ever=w[count>0].sum(),all12=w[count==12].sum(),ge9=w[count>=9].sum(),max_months=count.max(),winter_mean=np.average(winter,weights=w),summer_mean=np.average(summer,weights=w)))
                for j,v in enumerate(mm):
                    months.append(dict(**tag,month=j+1,**overlap(v,a,w),mean_height_m=np.average(h[v],weights=w[v]),cf_min=x[j,v].min()))
                if domain=='main' and q==.2:
                    for key,v in [('winter_cf',winter),('summer_cf',summer),('summer_minus_winter',summer-winter),('monthly_top20_count',count),('season_class',d.astype(int)+2*s),('annual_top20',a)]:
                        buf=np.full(m.shape,-9999,dtype='float32')
                        buf[m]=v
                        fp=out/(tile+'_'+key+'.tif')
                        with rio.open(fp,'w',driver='COG',width=m.shape[1],height=m.shape[0],count=1,dtype='float32',crs='EPSG:4326',transform=tr,nodata=-9999,compress='DEFLATE',overview_resampling='nearest') as ds:
                            ds.write(buf,1);ds.set_band_description(1,key)
                            ds.update_tags(period='2011-2020',quantity='Model cloud fraction at DSM, uncalibrated',domain='largest connected mountain patch',classes='season_class only: 0 neither, 1 DJF only, 2 JJA only, 3 both',relative_threshold='top 20 percent by area within patch, ties included')
                        with rio.open(fp) as ds:
                            assert np.array_equal(ds.read(1),buf) and ds.crs.to_epsg()==4326 and ds.transform==tr and ds.tags(ns='IMAGE_STRUCTURE')['LAYOUT']=='COG'
    for n,rows in [('comparisons',compare),('summary',stats),('monthly',months),('pilot_check',check)]:write(out/(n+'.csv'),rows)
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
