"""Survey design only. Do not use clustered satellite estimates as ground truth."""
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio
from pyproj import Transformer
from scipy.ndimage import map_coordinates, uniform_filter
import cloudline as c
from cloudline import POS, POSE

out=Path('obs31')
out.mkdir(exist_ok=True)
proj=Transformer.from_crs(4326,32652,always_xy=True)
inv=Transformer.from_crs(32652,4326,always_xy=True)

def geometry(n,ds):
    # Invert the cloudline camera projection. Distances already include curvature.
    W,H=960,(720 if n in (101,1058) else 540)
    L,z=c.patches(n,W,H)
    d=c.elevation(n,W,H)[1]
    y,x=np.nonzero((z>=600)&(d<8000))
    de,dn,yaw,pit,rol,f=POSE[n]
    u,v=(x+.5-W/2)/W,-(y+.5-H/2)/W
    co,si=np.cos(np.radians(rol)),np.sin(np.radians(rol))
    u,v=co*u-si*v,si*u+co*v
    az=np.radians(yaw+np.degrees(np.arctan2(u,f*np.cos(np.radians(pit))-v*np.sin(np.radians(pit)))))
    la,lo=POS[58 if n==1058 else n]
    east,north=proj.transform(lo+(de+d[y,x]*np.sin(az))/(111320*np.cos(np.radians(la))),la+(dn+d[y,x]*np.cos(az))/111200)

    i,j=rio.transform.rowcol(ds.transform,east,north)
    inside=(i>=0)&(i<ds.height)&(j>=0)&(j<ds.width)
    def count(mask):
        return np.bincount(i[mask]*ds.width+j[mask],minlength=ds.height*ds.width).reshape(ds.shape)
    return count(inside),count(inside&(L[y,x]>0))

sat=np.load('s20/kyushu2026.npz')
q=sat['q']
month,hour=sat['month'],sat['hour']
warm=(month>=5)&(month<=10)
def keys(lat,lon):
    return np.floor((46-lat)*200).astype(int)*10000+np.floor((lon-122)*200).astype(int)

parents=pd.Index(keys(sat['la'],sat['lo']))
assert parents.is_unique and len(q)==36
rows=[]
series=[]
pairs=[]
extra=[]
for n,site in [(58,'Aso'),(59,'Kirishima'),(60,'Yakushima'),(101,'Kuju')]:
    with rio.open('gr/'+site+'.tif') as ds:
        labels,strength,photo,edge=ds.read([1,2,3,6])
        raw,masked=geometry(n,ds)
        old,oldmask=geometry(1058,ds) if n==58 else (raw*0,raw*0)
        i,j=np.indices(labels.shape)
        lon,lat=inv.transform(ds.transform.c+100*j+50,ds.transform.f-100*i-50)
    dem=np.load(c.G1(f'terrain/**/dem{n}.npz'))
    Z=np.where(dem['z']==-9999,np.nan,dem['z']/10.)
    Q=2**14*256
    z=map_coordinates(Z,[(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*Q-int(dem['y0'])*256-.5,(lon+180)/360*Q-int(dem['x0'])*256-.5],order=1,cval=np.nan)
    assert np.all(z[labels>=0]>=600)
    px=parents.get_indexer(keys(lat,lon).ravel()).reshape(z.shape)
    seen=(photo==1)&(labels>=0)
    for k in range(int(labels.max())+1):
        mask=labels==k
        touched=int(seen[mask].sum())
        ids,w=np.unique(px[mask&(px>=0)],return_counts=True)
        a=q[:,:3,ids].astype(float)
        def means(b):
            ok=b[0]>0
            if not ok.any(): return np.nan,np.nan
            return np.average(b[1:,ok]/b[0,ok],axis=1,weights=w[ok])*100
        fog,low=means(a[warm].sum(0))
        for m,h,b in zip(month,hour,a):
            series.append([site,k,m,h,(b[0]>0).sum(),*means(b)])
        def cells(x):
            return int((mask&(x>=10)).sum())
        rows.append([site,k,mask.sum(),touched,cells(raw),cells(masked),cells(old),cells(oldmask),w.sum(),len(ids),fog,low])
        if touched: continue
        # Select a dense interior target with a photographed reference at
        # the same DEM band, preferring a different coarse satellite cell.
        density=uniform_filter(mask.astype(float),5,mode='constant')
        quality=density*strength*(1-.5*(edge>0))
        # Complement existing photo references with two new targets.
        # Within each band retain the densest member of each cluster,
        # then test separation, parent cells and a 10 m elevation caliper.
        for kind in ['frame','new_pair','photo']:
            base=mask&(px>=0)
            if kind=='frame':
                base &= (raw>=10)|(old>=10)
            best=None
            for band in np.unique(z[base]//50):
                bandmask=(z//50==band)&(px>=0)
                ix=np.flatnonzero(base&bandmask)
                refs=bandmask&((photo==1) if kind!='new_pair' else ((labels>=0)&(labels!=k)&(photo==0)))
                if not refs.any(): continue
                # Up to 3 candidates per metre to retain fine height matches.
                pool=[]
                for lev in np.unique(z.flat[ix]//1):
                    part=ix[z.flat[ix]//1==lev]
                    pool.extend(part[np.argsort(-quality.flat[part],kind='stable')[:3]])
                for t in pool:
                    rr=np.flatnonzero(refs&(abs(z-z.flat[t])<=10))
                    if not len(rr): continue
                    dist=np.hypot(i.flat[rr]-i.flat[t],j.flat[rr]-j.flat[t])*100
                    ok=(dist>=500)&(px.flat[rr]!=px.flat[t])
                    if not ok.any(): continue
                    rr,dist=rr[ok],dist[ok]
                    score=quality.flat[t]+.3*strength.flat[rr]-.02*abs(z.flat[rr]-z.flat[t])-.01*dist/1000
                    p=score.argmax()
                    r=rr[p]
                    if best is None or score[p]>best[0]:
                        best=(score[p],[site,k,kind,int(labels.flat[r]),lon.flat[t],lat.flat[t],z.flat[t],lon.flat[r],lat.flat[r],z.flat[r],dist[p],density.flat[t],strength.flat[t],strength.flat[r],int(raw.flat[t]),int(old.flat[t])])
            if best is not None: extra.append(best[1])
        for ref in [seen,photo==1]:
            options=mask&np.isin(z//50,np.unique(z[ref]//50))
            if not options.any(): continue
            cand=np.flatnonzero(options)
            for t in cand[np.argsort(-quality.flat[cand],kind='stable')]:
                rr=np.flatnonzero(ref&(z//50==z.flat[t]//50))
                dist=np.hypot(i.flat[rr]-i.flat[t],j.flat[rr]-j.flat[t])*100
                score=np.abs(z.flat[rr]-z.flat[t])+100*(dist<500)+100*(px.flat[rr]==px.flat[t])
                p=score.argmin()
                r=rr[p]
                pairs.append([site,k,int(labels.flat[r]),lon.flat[t],lat.flat[t],z.flat[t],lon.flat[r],lat.flat[r],z.flat[r],dist[p],density.flat[t],strength.flat[t],int(px.flat[r]>=0 and px.flat[t]>=0 and px.flat[r]!=px.flat[t])])
                break
            break

def save(frame,name):
    frame.to_csv(out/(name+'.csv'),index=False,float_format='%.6f')
ep=pd.DataFrame(extra,columns='site cluster kind ref_cluster lon lat z ref_lon ref_lat ref_z distance_m purity5 strength ref_strength rays old_rays'.split())
assert ((ep.z-ep.ref_z).abs()<=10).all() and (ep.distance_m>=500).all()
save(ep,'strict')
df=pd.DataFrame(rows,columns='site cluster cells photo_cells frame mask old_frame old_mask matched parents fog_pct low_pct'.split())
ts=pd.DataFrame(series,columns='site cluster month jst parents fog_pct low_pct'.split())
ps=pd.DataFrame(pairs,columns='site cluster ref_cluster lon lat z ref_lon ref_lat ref_z distance_m purity5 strength distinct_parents'.split())
assert len(df)==27 and df.cells.sum()==48955 and len(ts)==972
u=df[df.photo_cells==0].copy()
assert len(u)==21
assert ((ps.z//50)==(ps.ref_z//50)).all()
u['route']=np.select([(u['mask']+u.old_mask)>0,(u.frame+u.old_frame)>0],['review_mask','review_frame'],default='new_view')
u=u.merge(ps[['site','cluster','distance_m']],how='left',validate='1:1')
u['paired']=u.distance_m.notna()
u=u.sort_values(['paired','cells'],ascending=False)
u['priority_in_site']=u.groupby('site').cumcount()+1
for frame,name in [(df,'coverage'),(ts,'monthly'),(ps,'targets'),(u,'priority')]: save(frame,name)
print('RESULT',u.route.value_counts().to_dict(),len(ps),df.matched.sum())
