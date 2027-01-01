from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from pyproj import Transformer
from scipy.special import expit
from scipy.ndimage import gaussian_filter
import realfog_fit2 as f
out=Path('feat51');out.mkdir(exist_ok=True)
inv=Transformer.from_crs(32652,4326,always_xy=True)
terrain=np.load('input37/terrain.npz')['z']

# One shared archived ERA5 grid, then extract only 2007-2014 summer daytime.
parts=[]
for path in sorted(Path('era').rglob('box_*.npz')):
    with np.load(path) as x:
        la,lo=x['la'],x['lo']
        dt=pd.DatetimeIndex(pd.to_datetime(x['t'].astype(str)))
        use=dt.year.isin([2007,2008,2009,2014])&(dt.month>=5)&(dt.month<=10)&(dt.hour<=6)
        if not use.any():continue
        parts.append({**{k:x[k][use] for k in x.files if k.startswith('e_')},'t':dt[use].to_numpy()})
order=np.argsort(np.concatenate([q['t'] for q in parts]))
weather={k:np.concatenate([q[k] for q in parts])[order] for k in parts[0]}
del parts
time=pd.DatetimeIndex(weather.pop('t'))
assert np.array_equal(time.hour,np.tile([0,3,6],len(time)//3)) and time.is_unique
print('DATA monthly',pd.Series(time.year).groupby([time.year,time.month]).size().to_dict())
assert all(set(time[time.year==y].month)==set(range(5,11)) for y in set(time.year))
print('DATA weather',len(time))

assert set(time.year)=={2007,2008,2009,2014}
pd.Series(time).to_csv(out/'times.csv',index=False)
with rio.open(next(Path('candidate').glob('*.tif'))) as ds:
    for w in pd.read_csv('candidate/windows.csv').itertuples():
        win=rio.windows.Window(w.col,w.row,201,201)
        reg,z=ds.read([3,4],window=win)
        i,j=np.where(reg==w.id)
        h=z[i,j].astype(float)
        assert np.allclose(h,terrain[w.row+i,w.col+j])
        T=ds.window_transform(win)
        lon,lat=inv.transform(T.c+100*j+50,T.f-100*i-50)
        Z=terrain[w.row-55:w.row+256,w.col-55:w.col+256].astype(float)
        Z[Z< -500]=np.nan
        def smooth(s):
            return gaussian_filter(np.nan_to_num(Z),s)/np.maximum(gaussian_filter(np.isfinite(Z).astype(float),s),1e-8)
        k=(i+55,j+55)
        gy,gx=np.gradient(smooth(1.5),100)
        E,N=gx[k],-gy[k]
        topo=[h,E,N,np.hypot(E,N),h-smooth(5)[k],h-smooth(15)[k]]
        yi=np.rint((la[0]-lat)*4).astype(int)
        xi=np.rint((lon-lo[0])*4).astype(int)
        assert min(yi)>=0 and min(xi)>=0 and max(yi)<len(la) and max(xi)<len(lo)
        values=np.zeros((len(i),6))
        for code in np.unique(yi*100+xi):
            y,x=divmod(int(code),100)
            ix=np.where(yi*100+xi==code)[0]
            col={k:v[...,y,x] for k,v in weather.items()}
            F=f.era({k:v[:,None,...] for k,v in col.items()},np.arange(0,2601,5)[None,:])
            U,V=col['e_u10'][:,None],col['e_v10'][:,None]
            for start in range(0,len(ix),512):
                p=ix[start:start+512];H=np.rint(h[p]/5).astype(int)
                rh=F['rh'][:,H]
                sat=expit((rh-90)/4)*expit(-F['lclz'][:,H]*5)
                lift=U*E[p]+V*N[p]
                up=np.maximum(lift,0);down=np.maximum(-lift,0)
                values[p]=np.stack([up.mean(0),down.mean(0),rh.mean(0),sat.mean(0),(sat*up).mean(0),((1-sat)*down).mean(0)],1)
        X=np.c_[np.stack(topo,1),values]
        assert np.isfinite(X).all()
        np.savez_compressed(out/(w.site+'.npz'),cell=i*201+j,X=X)
        print('DATA',w.site,X.shape,flush=True)
