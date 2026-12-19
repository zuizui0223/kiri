from crest_air import times,Path,np,pd
from crest_dem import grid
import rasterio,sys
d=pd.read_csv('crest_sites.csv',dtype={'id':str}).query('valid').reset_index(drop=True)
def terrain(s):
    y,x=grid(s.lat,s.lon)
    z=np.full(len(y),np.nan)
    tiles=np.floor(y).astype(int)*1000+np.floor(x).astype(int)
    for code in np.unique(tiles):
        a,b=divmod(code,1000)
        sel=tiles==code
        with rasterio.open(f'dem/Copernicus_DSM_COG_30_N{a:02d}_00_E{b:03d}_00_DEM.tif') as f:
            rr,cc=rasterio.transform.rowcol(f.transform,x[sel],y[sel])
            z[sel]=f.read(1)[np.clip(rr,0,f.height-1),np.clip(cc,0,f.width-1)]
    assert abs(z[1:].mean()-s.avg3)<.01
    return z[1:].reshape(72,12)[:,3:].mean(1)
rel=np.stack([terrain(s) for s in d.itertuples()])
def extract(t,km):
    idx=int((t-pd.Timestamp('1900-01-01'))/pd.Timedelta('1h'))
    def field(v):
        return np.concatenate([np.load(f'eu/{idx}_{k}_{v}.npy')[:11 if k==7 else 18] for k in ([5,6,7] if v in (0,2) else [6,7])])[::-1].astype(float)
    H=field(0)/9.80665
    T,U,V,Q=map(field,[2,3,4,5])
    lon,lat=d.lon.values,d.lat.values
    def sample(x,y):
        i=(90-y)*4-144;j=x*4-12
        assert min(i)>=0 and max(i)<44 and min(j)>=0 and max(j)<84
        r=i.astype(int);c=j.astype(int)
        def interp(f):
            return sum(f[:,r+a,c+b]*(1-abs(i-r-a))*(1-abs(j-c-b)) for a in [0,1] for b in [0,1]).T
        h=interp(H)
        assert (np.diff(h)>0).all()
        def layer(f):
            return np.array([np.interp(np.arange(100,601,100),height[:29]-height[0]+10,val).mean() for height,val in zip(h,interp(f))])
        return h,interp(T),layer(U),layer(V),layer(Q)
    h,temp,u,v,q=sample(lon,lat)
    sp=np.hypot(u,v);ex=-u/sp;ny=-v/sp
    _,_,up,vp,qp=sample(lon+km*ex/(111.2*np.cos(np.deg2rad(lat))),lat+km*ny/111.2)
    adv=1000*qp*np.maximum(0,-up*ex-vp*ny)
    alpha=np.arctan2(ny,ex)
    sector=np.cos(np.deg2rad(np.arange(0,360,5))[None,:]-alpha[:,None])>=np.cos(np.pi/6)
    land=(sector*rel).sum(1)/sector.sum(1)
    rise=(d.z.values-land)/2000
    rows=[]
    for j,r in d.iterrows():
        # first continuous temperature increase >=1 K within 2.5 km of model ground
        z=np.arange(0,2501,50)
        assert h[j,-1]-h[j,0]>2500
        tempj=np.interp(z,h[j]-h[j,0],temp[j])
        l,k=np.where(np.diff(np.r_[0,(np.diff(tempj)>0)*1,0])!=0)[0].reshape(-1,2).T
        ids=np.flatnonzero(tempj[k]-tempj[l]>=1)
        gap=np.nan;strength=0;cap=False
        if len(ids):
            m=ids[0];gap=r.z-(h[j,0]+z[k[m]])
            strength=tempj[k[m]]-tempj[l[m]]
            cap=k[m]==len(z)-1
        rows.append([r.id,t,km,ex[j],ny[j],sp[j],(np.degrees(alpha[j])*-1+90)%360,rise[j],(rel[j].mean()-land[j])/2000,adv[j],adv[j]*max(0,rise[j]),q[j]*sp[j]*1000,gap,strength,cap])
    return rows
rows=[]
for t in times:
 try:
    for km in [50,25,100]:rows.extend(extract(t,km))
 except FileNotFoundError:
    if '--trial' not in sys.argv:raise
x=pd.DataFrame(rows,columns='id slot km east north speed bearing rise exposure supply moist_lift local_flux gap strength capped'.split())
print(x.shape,x.gap.notna().mean(),x.capped.sum(),flush=True)
if '--trial' not in sys.argv:
 assert len(x)==40*48*3
 x.to_csv('crest_flow_local.csv.gz',index=False)
