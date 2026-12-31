"""Fixed 400–800 m transition. Neither archived predictions nor held labels enter fitting."""
import numpy as np, pandas as pd
from pathlib import Path
from itertools import combinations
from sklearn.ensemble import HistGradientBoostingClassifier
import realfog7 as r, realfog_fit2 as f
out=Path('map42');out.mkdir(exist_ok=True)
g=pd.read_pickle('t7/st.pkl')
D=pd.read_pickle('g9/pred.pkl')[['s','t','b','hold','fog']].copy()
D['t']=D.t.astype('datetime64[ns]')
assert D.loc[D.hold,'s'].nunique()==46 and D.groupby('b').hold.nunique().max()==1
K=g[[f'k{i}' for i in range(18)]].to_numpy(float)
z=g.e.to_numpy(float)
common='dpd ws rain sun'.split()
low=common+' skin dt6 dd6 inv blh sstd sea10 coast basin rad marine'.split()
high=common+' rh rh_hi cc lw cbz lclz lift rise contact upslope'.split()
frames=[]
lowmet=[]
fits={}
for file in sorted(Path('e7').rglob('st_*.npz')):
    X=dict(np.load(file))
    assert (X['s']==g.s.values).all()
    F=f.era(X,z[None])
    F['zs']=r.zsurf(X)
    F.update(r.met(X,F,z,g.lat.to_numpy(float),g.lon.to_numpy(float),X['t']))
    F.update({k:np.asarray(v) for k,v in r.shape(g,z).items()})
    F['lift'],F['rise']=f.wind(F['u'],F['v'],np.broadcast_to(K[:,:16],(*F['u'].shape,16)),K[:,16],K[:,17],z)
    pos=lambda x:np.maximum(0,x)
    F['rad']=pos(-F['skin'])*pos(-F['dt6'])/(1+F['ws'])
    F['basin']=pos(F['enc_mean'])*pos(F['inv'])/(1+F['ws'])
    F['marine']=F['sea10']*pos(F['sstd'])*np.exp(-pos(F['dpd'])/3)
    F['contact']=F['cc']*np.exp(-pos(F['cbz'])*5)
    F['upslope']=pos(F['lift'])*np.clip((F['rh']-75)/20,0,1)
    q=pd.DataFrame({k:np.broadcast_to(F[k],F['u'].shape).astype('f').ravel() for k in dict.fromkeys(low+high)})
    q['s']=np.tile(g.s,len(X['t']))
    q['t']=np.repeat(X['t'].astype('datetime64[ns]'),len(g))
    frames.append(q)
    dates=pd.DatetimeIndex(X['t'])
    take=(dates.year>=2007)&(dates.year<=2014)&(dates.month>=5)&(dates.month<=10)&(dates.hour<=6)
    lowmet.append(q.loc[np.repeat(take,len(g)),['s','t','inv','sstd']+low[:4]+['skin','dt6','dd6','blh','rad']].copy())
A=pd.concat(frames,ignore_index=True).merge(D,on=['s','t'],validate='1:1').merge(g[['s','lat','lon','e','name']],on='s')
assert len(A)==len(D)
del frames,D
S=A.drop_duplicates('s')[['s','b','hold','lat','lon','e','name']].copy()
S['ky']=S.lat.between(30,33.99)&S.lon.between(128,132.1)&~((S.lat>=33.85)&(S.lon>=131))
kb=set(S.loc[S.ky,'b'])
print('DATA',len(A),len(S),S.ky.sum(),flush=True)
print(S[S.e.between(400,800)|S.ky][['name','e','hold','ky']].to_string(index=False))
x=np.clip((A.e-400)/400,0,1)
w=x*x*(3-2*x)
# Keep all Kyushu blocks together. Other development blocks in five disjoint folds.
rest=sorted(set(S.loc[~S.hold,'b'])-kb)
fold={b:i%5 for i,b in enumerate(np.random.default_rng(39).permutation(rest))}
A['fold']=A.b.map(fold).fillna(-1).astype(int)
for num in [-1]:
    test=(A.fold==num)&(~A.hold if num>=0 else True)
    train=~A.hold & ~A.b.isin(A.loc[test,'b'])
    assert not set(A.loc[train,'b'])&set(A.loc[test,'b'])
    for key,cols in [('low',low),('high',high)]:
        fit=HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=15,min_samples_leaf=120,learning_rate=.1,l2_regularization=2,early_stopping=False,random_state=39)
        fit.fit(A.loc[train,cols],A.loc[train,'fog'])
        fits[key]=fit
        A.loc[test,key]=fit.predict_proba(A.loc[test,cols])[:,1]
ref=pd.read_csv('redis40/stations.csv',dtype={'s':str}).set_index('s')
check=A.loc[test].groupby('s')[['low','high']].mean()
assert np.allclose(check,ref.loc[check.index,['low','high']],atol=1e-7)
print('DATA reproduced',len(check))
del A,check,ref
from scipy.ndimage import gaussian_filter
from scipy.special import expit
from scipy.spatial import cKDTree
from pyproj import Transformer
import rasterio as rio
from rasterio.windows import Window
from threadpoolctl import threadpool_limits
import gc
def sun(q,la,lo): dy = q.dayofyear.to_numpy() - 1 + (q.hour.to_numpy() - 12) / 24; g = 2 * np.pi / 365 * dy; de = .006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g); eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g)); ha = np.radians(((q.hour.to_numpy() * 60 + eq)[:, None] + 4 * lo[None]) / 4 - 180); p = np.radians(la)[None]; return np.sin(p) * np.sin(de)[:, None] + np.cos(p) * np.cos(de)[:, None] * np.cos(ha)
M=pd.concat(lowmet)
del lowmet
def predict(key,df):
    with threadpool_limits(limits=1):
        return fits[key].predict_proba(df[low if key=='low' else high])[:,1]
G=pd.read_pickle(next(Path('land').rglob('jp.pkl'))).reset_index(drop=True)
t7=pd.read_pickle('t7/land7.pkl').reset_index(drop=True)
sel=G.la.between(29.8,34)&G.lo.between(129,132.5)
G,t7=G[sel].reset_index(drop=True),t7[sel].reset_index(drop=True)
tree=cKDTree(np.c_[G.la,G.lo*.85])
inv=Transformer.from_crs(32652,4326,always_xy=True)
terrain=np.load('input37/terrain.npz')['z']
# One shared archived ERA5 grid, then extract only 2007-2014 summer daytime.
parts=[]
for path in sorted(Path('era').rglob('box_*.npz')):
    with np.load(path) as x:
        la,lo=x['la'],x['lo']
        dt=pd.DatetimeIndex(pd.to_datetime(x['t'].astype(str)))
        use=(dt.year>=2007)&(dt.year<=2014)&(dt.month>=5)&(dt.month<=10)&(dt.hour<=6)
        if not use.any():continue
        parts.append({**{k:x[k][use] for k in x.files if k.startswith('e_')},'t':dt[use].to_numpy()})
order=np.argsort(np.concatenate([q['t'] for q in parts]))
weather={k:np.concatenate([q[k] for q in parts])[order] for k in parts[0]}
del parts
time=pd.DatetimeIndex(weather.pop('t'))
assert np.array_equal(time.hour,np.tile([0,3,6],len(time)//3)) and time.is_unique
assert len(time)>1000
print('DATA weather',len(time))
audit=[]
for num,site in enumerate(['Aso','Kirishima','Yakushima','Kuju'],1):
    with rio.open('gr/'+site+'.tif') as grid,rio.open('test37/kyushu37.tif') as ds:
        T=grid.transform
        top,left=round((ds.transform.f-T.f)/100),round((T.c-ds.transform.c)/100)
        reg=ds.read(5,window=Window(left,top,201,201))
    i,j=np.where(reg==num)
    h=terrain[top+i,left+j].astype(float)
    assert (h>=600).all()
    lon,lat=inv.transform(T.c+100*j+50,T.f-100*i-50)
    idx=tree.query(np.c_[lat,lon*.85])[1]
    K=G.iloc[idx][[f'k{t}' for t in range(18)]].to_numpy(float)
    Z=terrain[top-15:top+216,left-15:left+216]
    sm=gaussian_filter(np.nan_to_num(Z),1.5)/np.maximum(gaussian_filter(np.isfinite(Z).astype(float),1.5),1e-8)
    gy,gx=np.gradient(sm,100)
    east,north=gx[i+15,j+15],-gy[i+15,j+15]
    # The low branch uses the closest available ERA5 station column with lagged fields.
    station=np.argmin((g.lat-lat.mean())**2+(.85*(g.lon-lon.mean()))**2)
    met=M[M.s==g.s.iloc[station]].sort_values('t')
    assert len(met)>600
    lp=np.zeros(len(h))
    sub=np.where(h<800)[0]
    for l in range(0,len(sub),512):
        k=sub[l:l+512]
        X=met.iloc[np.tile(np.arange(len(met)),len(k))].reset_index(drop=True)
        V=t7.iloc[idx[k]]
        X['sea10']=np.repeat(V.sea10.values,len(met))
        X['coast']=np.repeat(np.log1p(V.coast.values),len(met))
        X['basin']=np.repeat(pos((V.smean.values-h[k])/1000),len(met))*pos(X.inv)/(1+X.ws)
        X['marine']=X.sea10*pos(X.sstd)*np.exp(-pos(X.dpd)/3)
        lp[k]=predict('low',X).reshape(len(k),-1).mean(1)
    print('DATA low',site,len(i),g.name.iloc[station],len(met))
    yi=np.rint((la[0]-lat)*4).astype(int)
    xi=np.rint((lon-lo[0])*4).astype(int)
    assert min(yi)>=0 and min(xi)>=0 and max(yi)<len(la) and max(xi)<len(lo)
    hp,onset,allwind,moist=np.zeros((4,len(h)))
    for code in np.unique(yi*100+xi):
        y,x=divmod(int(code),100)
        ix=np.where(yi*100+xi==code)[0]
        col={k:v[...,y,x] for k,v in weather.items()}
        fields=f.era({k:v[:,None,...] for k,v in col.items()},np.arange(0,2601,5)[None,:])
        U,V=col['e_u10'][:,None],col['e_v10'][:,None]
        # Evaluate the archived mountain classifier at each terrain height (nearest 5 m).
        for start in range(0,len(ix),384):
            k=ix[start:start+384]
            H=np.rint(h[k]/5).astype(int)
            F={q:fields[q][:,H] for q in ['rh','rh_hi','cc','lw','cbz','lclz']}
            F['dpd']=(col['e_t2m']-col['e_d2m'])[:,None]
            F['ws'],F['rain']=fields['ws'],fields['rain']
            F['sun']=sun(time,lat[k],lon[k])
            F['lift'],F['rise']=f.wind(np.broadcast_to(U,F['rh'].shape),np.broadcast_to(V,F['rh'].shape),np.broadcast_to(K[k,:16],(*F['rh'].shape,16)),K[k,16],K[k,17],h[k])
            F['contact']=F['cc']*np.exp(-pos(F['cbz'])*5)
            F['upslope']=pos(F['lift'])*np.clip((F['rh']-75)/20,0,1)
            df=pd.DataFrame({q:np.broadcast_to(F[q],F['rh'].shape).astype('f').ravel() for q in high})
            hp[k]=predict('high',df).reshape(len(time),-1).mean(0)
            wet=expit((F['rh']-90)/4)*expit(-F['lclz']*5)
            lift=pos(U*east[k]+V*north[k])
            strength=lift/(.5+lift)
            W=wet.reshape(-1,3,len(k))
            change=pos(np.diff(W,axis=1))
            up=strength.reshape(-1,3,len(k))[:,1:]
            onset[k]=(change*up).mean((0,1))
            allwind[k]=up.mean((0,1))
            moist[k]=change.mean((0,1))
    x=np.clip((h-400)/400,0,1)
    w=x*x*(3-2*x)
    base=(1-w)*lp+w*hp
    assert np.isfinite(base+onset+allwind+moist).all()
    maps={'blend':base}
    for name,score in [('formation',onset),('wind',allwind),('humidity',moist)]:
        pred=base.copy()
        for level in np.unique(h//50):
            k=np.flatnonzero(h//50==level)
            order=k[np.argsort(score[k],kind='stable')]
            if np.ptp(score[k])>0:pred[order]=np.sort(base[k])
            audit.append([site,name,level*50,len(k),base[k].mean(),pred[k].mean()])
            assert abs(base[k].mean()-pred[k].mean())<1e-10
        maps[name]=pred
    with rio.open(out/(site+'.tif'),'w',driver='GTiff',height=201,width=201,count=5,dtype='float32',transform=T,crs='EPSG:32652',nodata=-9999,compress='deflate') as dst:
        for n,(key,v) in enumerate({**maps,'elevation':h}.items(),1):
            B=np.full((201,201),-9999,'f')
            B[i,j]=v
            dst.write(B,n)
            dst.set_band_description(n,key)
    print('DATA mapped',site,base.mean(),flush=True)
pd.DataFrame(audit,columns='site model band n base pred'.split()).to_csv(out/'bands.csv',index=False)
