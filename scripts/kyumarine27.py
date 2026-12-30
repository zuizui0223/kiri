"""Marine fetch, moisture transport and cloud-layer exposure Kyushu wind redistribution; observed patch support only."""
import math
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from rasterio.transform import from_origin
from rasterio.warp import reproject,Resampling
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
import cloudline as c, realfog11 as m
from cloudline import POSE,POS
out=Path('audit')
out.mkdir(exist_ok=True)
report=Path('report')
report.mkdir(exist_ok=True)
proj=Transformer.from_crs(4326,32652,always_xy=True)
# Kyushu main island and Yakushima, UTM zone 52N
T=from_origin(440000,3780000,100,100)
shape=(4700,3900)
src=next(Path('v11').rglob('*_fog_by_hour_may-oct.tif'))
base=np.full((3,*shape),65535,np.uint16)
with rio.open(src) as f:
    print('DATA',f.descriptions,f.scales)
    assert np.allclose(f.scales,1e-4)
    for i in range(3):
        reproject(rio.band(f,4+i),base[i],src_nodata=65535,dst_transform=T,dst_crs='EPSG:32652',dst_nodata=65535,resampling=Resampling.nearest)
valid=base[0]!=65535
assert np.all((base!=65535)==valid[None]) and base[:,valid].max()<=10000
def geometry(n):
    # Invert the cloudline camera projection. Distances already include curvature.
    W,H=960,(720 if n in (101,1058) else 540)
    L,z=c.patches(n,W,H)
    d=c.elevation(n,W,H)[1]
    y,x=np.nonzero(L>0)
    de,dn,yaw,pit,rol,f=POSE[n]
    u,v=(x+.5-W/2)/W,-(y+.5-H/2)/W
    co,si=np.cos(np.radians(rol)),np.sin(np.radians(rol))
    u,v=co*u-si*v,si*u+co*v
    az=np.radians(yaw+np.degrees(np.arctan2(u,f*np.cos(np.radians(pit))-v*np.sin(np.radians(pit)))))
    la,lo=POS[58 if n==1058 else n]
    east,north=proj.transform(lo+(de+d[y,x]*np.sin(az))/(111320*np.cos(np.radians(la))),la+(dn+d[y,x]*np.cos(az))/111200)
    i=((T.f-north)/100).astype(int)
    j=((east-T.c)/100).astype(int)
    assert i.min()>10 and j.min()>10 and i.max()<shape[0]-10 and j.max()<shape[1]-10
    take=valid[i,j]&(z[y,x]>=600)
    return pd.DataFrame(dict(i=i[take],j=j[take],pid=L[y,x][take],z=z[y,x][take]))



from scipy.ndimage import gaussian_filter,map_coordinates
from sklearn.linear_model import Ridge
inv=Transformer.from_crs(32652,4326,always_xy=True)
def terrain(n):
    la,lo=POS[n]
    x,y=proj.transform(lo,la)
    a,b=int((T.f-y)/100)-100,int((x-T.c)/100)-100
    i,j=np.mgrid[a:a+201,b:b+201]
    lon,lat=inv.transform(T.c+100*j+50,T.f-100*i-50)
    dem=np.load(c.G1(f'terrain/**/dem{n}.npz'))
    z=dem['z'].astype(float)/10
    z[dem['z']==-9999]=np.nan
    q=2**14*256
    z=map_coordinates(z,[(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*q-int(dem['y0'])*256-.5,(lon+180)/360*q-int(dem['x0'])*256-.5],order=1,cval=np.nan)
    def smooth(sd):
        return gaussian_filter(np.nan_to_num(z),sd)/np.maximum(gaussian_filter(np.isfinite(z).astype(float),sd),1e-6)
    gy,gx=np.gradient(smooth(1),100)

    Z=smooth(1)
    G=geometry(n)
    i0,j0=G.i.values-a,G.j.values-b
    assert np.isfinite(z[i0,j0]).all()
    features=[]
    for sector in range(16):
        # wind travels east and north, positive upslope velocity
        e,north=np.cos(sector*np.pi/8),np.sin(sector*np.pi/8)
        lift=np.maximum(0,e*gx[i0,j0]-north*gy[i0,j0])
        def horizon(de, dn):
            slopes=[]
            for r in (3,6,12,20):
                coords=[i0+r*dn,j0-r*de]
                upstream=map_coordinates(Z,coords,order=1,cval=np.nan)
                support=map_coordinates(np.isfinite(z).astype(float),coords,order=1)
                slopes.append(np.where(support>.9,(upstream-Z[i0,j0])/(100*r),np.nan))
            values=np.stack(slopes)
            assert np.isfinite(values).any(axis=0).all()
            return np.maximum(0,np.nanmax(values,axis=0))
        barrier=horizon(e,north)
        valley=np.minimum(horizon(-north,e),horizon(north,-e))
        f=G.assign(lift=lift,barrier=barrier,valley=valley).groupby("pid")[cols].mean()
        features.append(f)
    return np.stack([f.values for f in features]),features[0].index

cols=["lift","barrier","valley"]
X=pd.read_csv("docs/kyurank21/predictions.csv")
P=pd.read_csv("docs/kyurank21/rank.csv")[["site","h","a","b","days","purity","obs","v11_diff","v11"]]
M=pd.read_pickle(c.G1("r14/**/ten.pkl"))
M=M[M.t0.dt.month.between(5,10)&M.t0.dt.hour.isin([9,12,15])].copy()
M["hour"]=M.t0.dt.hour
assert len(X)==330 and len(P)==31
keys=["cam","pid","h","hour"]
means=M.groupby(keys).seen.mean()
assert np.allclose(means.reindex(pd.MultiIndex.from_frame(X[keys])),X.seen,atol=1e-6)

from scipy.special import expit
q=np.load(c.G1('m3/**/msm3.npz'))
dates=pd.DatetimeIndex(q['t'])+pd.Timedelta(hours=9)

from global_land_mask import globe
times=dates[(dates.year==2026)&(dates.month>=5)&(dates.month<=10)&dates.hour.isin([9,12,15])]
assert len(times)==552
locations=pd.read_csv("docs/kyushu02/patch.csv").groupby(["cam","pid"])[["row","col"]].mean()
keys=['cam','h','hour']
index=['cam','pid','hour']
def archived(tag,label):
    d=pd.read_csv('docs/'+tag+'/predictions.csv').set_index(index).reindex(pd.MultiIndex.from_frame(X[index]))
    assert np.allclose(d.v11,X.v11)
    return d[label].to_numpy()

X['fixed']=archived('kyuswitch26','no_cold')
def preserve(base,score):
    lo,hi=-max(score)-1,1-min(score)
    for _ in range(60):
        t=(lo+hi)/2
        if np.clip(score+t,0,1).mean()<base.mean():lo=t
        else:hi=t
    return np.clip(score+t,0,1)





variants=['fixed','marine','no_flux','no_fetch','no_layer','base_only']
profiles=[]
PRES=np.array([1000,975,950,925,900,850,800,700,600,500],float)
def layers(a,zs):
    # Interpolate RH crossings; allow separated cloud decks.
    boundaries=[]
    flux=[]
    for t,row in zip(times,a):
        rh,temp,z,_,u,v=row.astype(float)
        z=z*10
        assert (np.diff(z)>0).all()
        es=6.112*np.exp(17.67*temp/(243.5+temp))
        e=es*np.clip(rh,0,100)/100
        qv=.622*e/(PRES-.378*e)
        ps=np.interp(zs,z,PRES)
        p=np.r_[700.,PRES[(PRES>700)&(PRES<ps)][::-1],ps]
        assert ps>700
        vec=[np.trapezoid(np.interp(p,PRES[::-1],(qv*wind)[::-1]),p*100)/9.80665 for wind in [u,v]]
        flux.append(vec)
        low=rh>=90
        start=np.flatnonzero(low & ~np.r_[False,low[:-1]])
        end=np.flatnonzero(low & ~np.r_[low[1:],False])
        def cross(i):
            return z[i]+(z[i+1]-z[i])*(90-rh[i])/(rh[i+1]-rh[i])
        decks=[]
        for i,j in zip(start,end):
            base=z[i] if i==0 else cross(i-1)
            top=z[j] if j==len(z)-1 else cross(j)
            if base<=3000 and top>=zs:
                decks.append((max(zs,base),top))
        boundaries.append(decks)
        for base,top in decks or [(np.nan,np.nan)]:
            profiles.append([cam,t,base,top,*vec])
    return boundaries,np.array(flux)

for cam,g in X.groupby("cam"):
    ids=np.sort(g.pid.unique())
    xy=locations.loc[cam].loc[ids]
    height=g.groupby("pid").h.first().loc[ids].values
    F,pids=terrain(cam)
    k=list(q['name']).index(str(cam) if cam!=101 else '九重山')
    field=np.full((552,len(ids),7),np.nan)
    for h in np.unique(height):
        mask=dates.isin(times)
        a=q['x'][mask,k].astype(float)
        s=q['s'][mask,k].astype(float)
        def interp(v):
            out=[]
            for z,x in zip(10*a[:,2],a[:,v]):
                ok=np.isfinite(z+x)
                out.append(np.interp(h,z[ok],x[ok],left=np.nan,right=np.nan) if ok.sum()>3 else np.nan)
            return np.array(out)
        rh,u,v=map(interp,[0,4,5])
        T0=s[:,0]
        gamma=np.log(np.clip(s[:,1],1,100)/100)+17.625*T0/(243.04+T0)
        lcl=q['zs'][k]+125*(T0-243.04*gamma/(17.625-gamma))
        ok=np.isfinite(rh+u+v+lcl)

        assert ok.all()
        speed=np.hypot(u,v)
        sector=np.rint(np.arctan2(v,u)*8/np.pi).astype(int)%16
        j=np.where(height==h)[0]
        idx=pids.get_indexer(ids[j])
        assert min(idx)>=0
        lift,bar,val=F[sector[:,None],idx[None,:]].transpose(2,0,1)
        field[:,j,:4]=np.stack([rh/100,(h-lcl)/1000,u,v],axis=1)[:,None,:]
        field[:,j,4]=speed[:,None]*lift*np.exp(-4*bar)
        field[:,j,5]=speed[:,None]*np.exp(-4*bar)
        field[:,j,6]=1-np.exp(-4*val)
    assert np.isfinite(field).all()
    rh,gap,u,v,rise,vent,shelter=field.transpose(2,0,1)

    decks,flux=layers(a,q['zs'][k])
    speed=np.hypot(u,v)
    east=u/np.maximum(.01,speed)
    north=v/np.maximum(.01,speed)
    ivt=np.maximum(0,flux[:,0,None]*east+flux[:,1,None]*north)
    lon,lat=inv.transform(T.c+100*xy.col.values+50,T.f-100*xy.row.values-50)
    fetch=np.zeros_like(speed)
    for d in np.arange(1,200,2):
        fetch+=2*globe.is_ocean(lat[None,:]-d*north/111.2,
            lon[None,:]-d*east/(111.32*np.cos(np.radians(lat))))
    fetch[speed<.1]=0
    ocean=1-np.exp(-fetch/80)
    transport=ivt*ocean
    inside=np.zeros_like(speed)
    above=np.zeros_like(speed)
    for i,ds in enumerate(decks):
        for base,top in ds:
            bottom=expit((height-base)/75)
            inside[i]=np.maximum(inside[i],bottom*expit((top-height)/75))
            above[i]=np.maximum(above[i],bottom)
    # Bounded windward exposure. No parameters estimated from any photograph.
    exposure=np.tanh(rise/1.5)
    wetflux=1-np.exp(-transport/150)
    forcing={'marine':wetflux*inside,'no_flux':ocean*inside,
             'no_fetch':(1-np.exp(-ivt/150))*inside,'no_layer':wetflux,
             'base_only':wetflux*above}
    for (h,hr),b in g.groupby(['h','hour']):
        j=np.searchsorted(ids,b.pid)
        mask=times.hour==hr
        for name,val in [('fetch_km',fetch),('ivt',ivt),('marine_ivt',transport),('in_layer',inside),('exposure',exposure)]:
            X.loc[b.index,name]=val[mask][:,j].mean(0)
        for name,val in forcing.items():
            score=(val[mask][:,j]*exposure[mask][:,j]).mean(0)
            pred=b.fixed.to_numpy()+.10*(score-score.mean())
            X.loc[b.index,name]=preserve(b.v11.to_numpy(),pred)
pd.DataFrame(profiles,columns=['cam','jst','base_m','top_m','ivt_e','ivt_n']).to_csv(out/'layers.csv',index=False)
def score(X,P,J,out26,matched):
    for label in variants:
        error=abs(X.groupby(keys)[label].mean()-X.groupby(keys).v11.mean()).max()
        assert error<1e-10 and X[label].between(0,1).all()
        print("DATA",label,"max mean drift",error)
    X.to_csv(out26/"predictions.csv",index=False)
    X.groupby(keys)[["v11",*variants]].mean().to_csv(out26/"means.csv")
    pairs26=[]
    for site,g in X.groupby("site"):
        raw=J[J.cam==g.cam.iloc[0]].pivot_table(index="t0",columns="pid",values="seen")
        for i,p in P[P.site==site].iterrows():
            y=raw[[p.a,p.b]].dropna()
            days=y.index.normalize().nunique()
            if not matched:assert days==p.days and abs((y[p.a]-y[p.b]).mean()-p.obs)<1e-6
            if days<30:continue
            delta=(y[p.a]-y[p.b]).mean()
            if abs(delta)<1e-10:continue
            P.loc[i,"obs"]=delta
            P.loc[i,"days"]=days
            pairs26.append(i)
            for label in ["v11",*variants]:
                v=g.pivot(index="hour",columns="pid",values=label)
                d=(v[p.a]-v[p.b]).reindex(y.index.hour).mean()
                
                P.loc[i,label+"_diff"]=d
                P.loc[i,label]=.5 if abs(d)<1e-10 else float(d*delta>0)
    P=P.loc[pairs26]
    if not matched:assert len(P)==31
    P.to_csv(out26/"pairs.csv",index=False)
    rows=[]
    for limit in (0,.5):
        for name,g in X[X.purity>=limit].groupby("site"):
            p=P[(P.site==name)&(P.purity>=limit)]
            for label in ["v11",*variants]:
                rows.append(dict(site=name,purity=limit,model=label,n=len(p),mae=100*(g[label]-g.seen).abs().mean(),rank=p[label].mean(),score=p[label].sum(),gap_mae=100*(p[label+"_diff"]-p.obs).abs().mean()))
    R=pd.DataFrame(rows)
    R.to_csv(out26/"scores.csv",index=False)
    print("RESULT",R.groupby(["purity","model"])[["mae","rank","gap_mae"]].mean().to_string())
    
    
score(X.copy(),P.copy(),M,out,False)
# Same-year evaluation subset, predictions remain fixed.
J=M[M.t0.dt.year==2026].copy()
J=J[J.cam.isin(X.cam)]
print('DATA 2026',J.groupby('cam').t0.nunique().to_dict())
out26=out/'sameyear'
out26.mkdir(exist_ok=True)
X=X[X.cam.isin(J.cam.unique())].copy()
X["seen"]=J.groupby(["cam","pid","h","hour"]).seen.mean().reindex(pd.MultiIndex.from_frame(X[["cam","pid","h","hour"]])).values
assert X.seen.notna().all() and X.cam.nunique()==3
score(X.copy(),P.copy(),J,out26,True)
