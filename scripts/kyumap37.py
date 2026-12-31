"""Fixed stage 36 model on the Kyushu highlands. No regional retraining."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from rasterio.warp import reproject,Resampling
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter,map_coordinates,label
from scipy.spatial import cKDTree
from pyproj import Transformer
from scipy.special import expit
from itertools import product
out=Path('map37')
out.mkdir(exist_ok=True)
T=from_origin(440000,3780000,100,100)
z=np.load('input37/terrain.npz')['z']
Z=gaussian_filter(np.nan_to_num(z),1)/np.maximum(gaussian_filter(np.isfinite(z).astype('f'),1),1e-6)
gy,gx=np.gradient(Z,100)
inv=Transformer.from_crs(32652,4326,always_xy=True)
r,c=np.where(z>=600)
lon,lat=inv.transform(T.c+c*100+50,T.f-r*100-50)
q=(lat>29.3)&(lat<34)&(lon>129.3)&(lon<132.2)&~((lat>33.85)&(lon>131))&~((lat>32.5)&(lon>132.05))
land=np.zeros(z.shape,bool)
land[r[q],c[q]]=True
regions,_=label(land,np.ones((3,3)))
regions+=10
names=['Aso','Kirishima','Yakushima','Kuju']
for k,site in enumerate(names,1):
    with rio.open('gr/'+site+'.tif') as g:
        top,left=round((T.f-g.transform.f)/100),round((g.transform.c-T.c)/100)
        regions[top:top+201,left:left+201]=k
B=np.full(z.shape,np.nan,dtype='f')
with rio.open(next(Path('v12').rglob('*_fog_by_hour_may-oct.tif'))) as src:
    assert np.allclose(src.scales,1e-4) and src.crs.to_epsg()==4326
    # Exact centre lookup, independent of GDAL warp tile size.
    iy,ix=rio.transform.rowcol(src.transform,lon[q],lat[q])
    assert min(iy)>=0 and min(ix)>=0 and max(iy)<src.height and max(ix)<src.width
    values=np.stack([src.read(j)[iy,ix] for j in (4,5,6)])
    good=(values<=10000).all(0)
    B[r[q][good],c[q][good]]=values[:,good].mean(0)*1e-4
r,c=np.where(land&np.isfinite(B))
lon,lat=inv.transform(T.c+c*100+50,T.f-r*100-50)
base=B[r,c].astype(float)
h=z[r,c]
reg=regions[r,c]
np.savez_compressed(out/'coords.npz',row=r,col=c)
print('DATA terrain',land.sum(),len(r),np.unique(reg).size,flush=True)
X=np.load('input37/upper.npz')
S=np.load('input37/surface.npz')
assert np.array_equal(X['hours'],S['hours'])
U=X['x']
surface=S['s']
zs=S['z']
hours=pd.to_datetime(X['hours'],unit='h')+pd.Timedelta(hours=9)
assert len(hours)==552 and np.all(hours.hour==np.tile([9,12,15],184))
# Day-level complete-case screen for any incomplete regional weather.
valid=np.isfinite(U).all((1,2,3,4))&np.isfinite(surface).all((1,2,3))
use=np.repeat(valid.reshape(-1,3).all(1),3)
print('DATA usable',use.sum(),flush=True)
assert use.sum()>=450
hours=hours[use]
U=U[use]
surface=surface[use]
sat=np.load(next(Path('sat').rglob('s_2026.npz')))
st=pd.DatetimeIndex(sat['t'])+pd.Timedelta(hours=9)
A=sat['a']
W=pd.read_pickle(next(Path('sat').rglob('win.pkl')))
xy=Transformer.from_crs(4326,32652,always_xy=True)
tree=cKDTree(np.column_stack(xy.transform(W.lo.to_numpy(),W.la.to_numpy())))
dist,ix=tree.query(np.column_stack((T.c+c*100+50,T.f-r*100-50)))
satfeat=np.full((len(hours),len(W)),np.nan,np.float32)
for hr in [9,12,15]:
    hh=8 if hr==9 else hr
    pool=np.flatnonzero((st.hour==hh)&(st.minute==0)&(st.month>=5)&(st.month<=10))
    raw=A[pool].astype('f')
    raw[raw>=251]=np.nan
    baseline=np.nanpercentile(raw,12,axis=0)
    lookup={st[n].date():j for j,n in enumerate(pool)}
    for l in np.flatnonzero(hours.hour==hr):
        if hours[l].date() in lookup:
            satfeat[l]=np.clip((raw[lookup[hours[l].date()]]-baseline)/50,0,2)
del A
coef=pd.read_csv('ref36/coefficients.csv')
def params(site,model):
    v=coef[coef['1']==model].set_index('0').drop(columns='1').dropna(axis=1)
    return (v.loc[site] if site in v.index else v.mean()).to_numpy()
paths=np.array(list(product([0.,1.],repeat=3)))
prev=np.column_stack([np.zeros(8),paths[:,:2]])
birth=(1-prev)*paths
stay=prev*paths
loss=prev*(1-paths)
def forecast(E,a,b):
    f=E@a[:8]
    p=E@a[8:]
    # Same unnormalised path weights as prior() plus features() in stage 36.
    rh,gap,lift,dry,shelter,cloud,missing=E[:,:,1:].transpose(2,0,1)
    change=np.diff(cloud,axis=1,prepend=cloud[:,:1])
    reward=(rh*b[0]+lift*b[1]+change*b[4])@birth.T
    reward+=(shelter*b[2]+cloud*b[6]+b[8])@stay.T
    reward+=(-dry*b[3]-change*b[5])@loss.T+(missing*b[7])@paths.T
    reward+=f@birth.T+p@stay.T+(np.logaddexp(0,f)-np.logaddexp(0,p))@prev.T
    P=np.exp(reward-reward.max(1,keepdims=True))
    return (P@paths.mean(1))/P.sum(1)
def met(k):
    # Bilinear pressure levels, nearest MSM surface, as in stage 36.
    y=(lat[k]-29.1)*10
    x=(lon[k]-129)*8
    i,j=y.astype(int),x.astype(int)
    fy,fx=y-i,x-j
    M=sum(U[:,:,:,i+di,j+dj]*weight.astype('f') for di,dj,weight in
        [(0,0,(1-fy)*(1-fx)),(1,0,fy*(1-fx)),(0,1,(1-fy)*fx),(1,1,fy*fx)])
    HH=M[:,1]*10
    level=np.clip((HH<h[k]).sum(1)-1,0,HH.shape[1]-2)
    t=np.arange(len(hours))[:,None]
    l=np.arange(len(k))
    H0=HH[t,level,l]
    frac=np.clip((h[k]-H0)/np.maximum(HH[t,level+1,l]-H0,1),0,1)
    rh,Vx,Vy=[(1-frac)*M[t,b,level,l]+frac*M[t,b,level+1,l] for b in [0,2,3]]
    i,j=np.rint(2*y).astype(int),np.rint(2*x).astype(int)
    temp=surface[:,0,i,j]
    gam=np.log(np.clip(surface[:,1,i,j],1,100)/100)+17.625*temp/(243.04+temp)
    lcl=zs[i,j]+125*(temp-243.04*gam/(17.625-gam))
    gap=(h[k]-lcl)/500
    speed=np.hypot(Vx,Vy)
    e,n=Vx/np.maximum(speed,.01),Vy/np.maximum(speed,.01)
    rr,cc=r[k],c[k]
    barrier=np.maximum.reduce([np.maximum(0,(map_coordinates(Z,[rr+n*j,cc-e*j],order=1,mode='nearest')-Z[rr,cc])/(100*j)) for j in [3,6,12,20]])
    access=np.exp(-4*barrier)
    lift=np.maximum(0,Vx*gx[rr,cc]-Vy*gy[rr,cc])*access
    wet=expit((rh-90)/4)*expit(gap*5)
    dry=expit((80-rh)/5)*expit(-gap*5)
    sat=satfeat[:,ix[k]]
    sat[:,dist[k]>1200]=np.nan
    F=np.stack([np.ones_like(rh),np.clip((rh-85)/10,-3,2),np.clip(gap,-2,2),wet*lift,-dry*speed*access/5,1-access,np.nan_to_num(sat),np.isnan(sat)],axis=-1)
    assert np.isfinite(F).all()
    return F.transpose(1,0,2).reshape(-1,3,8).astype(float)

from concurrent.futures import ThreadPoolExecutor
def chunk(k):
    name=names[reg[k[0]]-1] if reg[k[0]]<=3 else 'average'
    a,b=params(name,'M2_sat'),params(name,'M3_maxent')
    y=forecast(met(k),a,b).reshape(len(k),-1).mean(1)
    return k,y
raw=np.empty(len(r))
fold=np.where(reg<4,reg,4)
chunks=[]
for f in np.unique(fold):
    k=np.flatnonzero(fold==f)
    chunks.extend(np.array_split(k,int(np.ceil(len(k)/256))))
with ThreadPoolExecutor(3) as pool:
    for j,(k,y) in enumerate(pool.map(chunk,chunks)):
        raw[k]=y
        if j%200==0:print('DATA grid',j,len(chunks),flush=True)
assert np.isfinite(raw).all()
level=(h//50).astype(int)
group=reg*100+level
index=np.argsort(group)
cuts=np.flatnonzero(np.diff(group[index]))+1
result=np.full(len(h),np.nan)
audit=[]
for k in np.split(index,cuts):
    mu=base[k].mean()
    d=raw[k]-raw[k].mean()
    scale=min(1,mu/max(-d.min(),1e-12),(1-mu)/max(d.max(),1e-12))
    result[k]=mu+d*scale
    audit.append([reg[k[0]],level[k[0]]*50,len(k),mu,result[k].mean(),scale])
table=pd.DataFrame(audit,columns='region level n base corrected scale'.split())
assert abs(table.base-table.corrected).max()<1e-10
assert result.min()>=-1e-10 and result.max()<=1+1e-10
table.to_csv(out/'bands.csv',index=False)
with rio.open(out/'kyushu37.tif','w',driver='GTiff',width=z.shape[1],height=z.shape[0],transform=T,crs='EPSG:32652',dtype='float32',count=6,tiled=True,compress='deflate',nodata=-9999) as dst:
    for j,(name,values) in enumerate([('anchored',result),('v12',base),('raw',raw),('elevation_m',h),('region',reg),('sat_distance_m',dist)],1):
        A=np.full(z.shape,-9999,'f')
        A[r,c]=values
        dst.write(A,j)
        dst.set_band_description(j,name)
pd.DataFrame(dict(days=[len(hours)//3],pixels=[len(h)],terrain=[land.sum()],regions=[len(np.unique(reg))],sat_outside=[(dist>1200).sum()],mean_v12=[base.mean()],mean_map=[result.mean()],max_drift=[abs(table.base-table.corrected).max()])).to_csv(out/'domain.csv',index=False)
print('RESULT',len(h),base.mean(),result.mean(),flush=True)
