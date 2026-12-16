"""Compare seasonal targeting with an elevation-only reconstruction."""
from scripts.seasonal_mountain_overlap import names,days,write,label,np,Path,Affine,json,rio

def select(x,w,q):
    idx=np.argsort(-x)
    cut=x[idx[np.searchsorted(np.cumsum(w[idx]),q*w.sum())]]
    a=(x>cut).astype(float)
    a[x==cut]=(q*w.sum()-w[x>cut].sum())/w[x==cut].sum()
    assert np.isclose(a@w,q*w.sum()) and a.min()>-1e-7 and a.max()<1.0000001
    return a

def reconstruct(h,x,w,block,width):
    b=(h//width).astype(int)
    pred=np.full_like(x,np.nan)
    for group in np.unique(block):
        train=block!=group
        total=np.bincount(b[train],weights=w[train])
        ok=total>0
        def means(v):
            return np.bincount(b[train],weights=(v*w)[train])[ok]/total[ok]
        pred[~train]=np.interp(h[~train],means(h),means(x),left=np.nan,right=np.nan)
    return pred

def run():
    out=Path('selection');out.mkdir(exist_ok=True)
    scores=[];fit=[];monthly=[]
    for tile in ['N38E138','N30E130']:
        p=Path('cloud')/tile
        tr=Affine(*json.loads((p/'manifest.json').read_text())['grid']['transform'])
        z=np.load(p/'summary.npz')
        lab,_=label(z['mountain_class']>0,np.ones((3,3)))
        m=lab==np.bincount(lab.ravel())[1:].argmax()+1
        r,c=np.where(m)
        lat=tr.f+(r+.5)*tr.e;lon=tr.c+(c+.5)*tr.a
        w=6371**2*np.radians(tr.a)*(np.sin(np.radians(lat-.5*tr.e))-np.sin(np.radians(lat+.5*tr.e)))
        h=z['dsm_height_m'][m].astype(float)
        annual=z[names[0]][m].astype(float)
        x=np.array([z[k][m] for k in names[1:13]],float)
        def season(ix):return np.average(x[ix],axis=0,weights=days[ix])
        winter=season([11,0,1]); summer=season([5,6,7])
        assert np.max(abs(annual-season(list(range(12)))))<1e-6
        for q in [.1,.2,.3]:
            a=select(annual,w,q)
            for key,v in [('DJF',winter),('JJA',summer)]+[(str(i+1),v) for i,v in enumerate(x)]:
                target=select(v,w,q)
                base=np.average(v,weights=w*a)
                best=np.average(v,weights=w*target)
                assert best+1e-10>=base
                scores.append(dict(tile=tile,q=q,season=key,area_km2=q*w.sum(),annual_choice=base,season_choice=best,gap=best-base,relative_gap=1-base/best,overlap=(np.minimum(target,a)@w)/(q*w.sum()),domain_mean=np.average(v,weights=w)))
        for scale in [.05,.1]:
            for offset in [0,.5]:
                block=np.floor(lon/scale+offset)*10000+np.floor(lat/scale+offset)
                for width in [25,50,100]:
                    pr=[reconstruct(h,v,w,block,width) for v in [winter,summer]]
                    ok=np.isfinite(pr).all(axis=0)
                    wt=w[ok]
                    for key,v,y in zip(['DJF','JJA'],[winter,summer],pr):
                        obs=v[ok];pred=y[ok]
                        t=select(obs,wt,.2);s=select(pred,wt,.2)
                        rec=dict(tile=tile,season=key,block_deg=scale,offset=offset,band_m=width,blocks=len(np.unique(block)),coverage=wt.sum()/w.sum(),r2=1-np.sum(wt*(obs-pred)**2)/np.sum(wt*(obs-np.average(obs,weights=wt))**2),top20_recall=np.minimum(t,s)@wt/(.2*wt.sum()),mae=np.average(abs(obs-pred),weights=wt))
                        fit.append(rec)
                        if scale==.1 and offset==0 and width==50:
                            buf=np.full(m.shape,-9999,np.float32)
                            buf[r[ok],c[ok]]=obs-pred
                            path=out/(tile+'_'+key+'_residual.tif')
                            with rio.open(path,'w',driver='COG',dtype='float32',width=m.shape[1],height=m.shape[0],transform=tr,crs='EPSG:4326',count=1,nodata=-9999,compress='DEFLATE') as ds:
                                ds.write(buf,1);ds.set_band_description(1,'model CF minus held-block DSM reconstruction')
                                ds.update_tags(period='2011-2020',season=key,block_deg='0.1',band_m='50',unit='fraction')
                            with rio.open(path) as ds:assert np.array_equal(buf,ds.read(1)) and ds.tags(ns='IMAGE_STRUCTURE')['LAYOUT']=='COG'
    write(out/'selection.csv',scores);write(out/'height.csv',fit)
if __name__=='__main__':run()
