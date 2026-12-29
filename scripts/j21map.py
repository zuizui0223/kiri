"""National extension of winter100.kmap and summer with fixed V2.1 weights."""
from pathlib import Path
import sys, os, glob, joblib, numpy as np, pandas as pd, rasterio as rio
from rasterio.windows import Window
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
import winter100 as w, winter_dry as wd
from contextlib import ExitStack

def region(i,j,h,b):
    w.KH,w.KW=h,b
    w.RN,w.RW=46-i/1000,122+j/1000
    w.RE,w.RS=w.RW+b/1000,w.RN-h/1000
    w.f.RG['x']=('x',w.RW,w.RS,w.RE,w.RN)
def window(a,i,j,h,b):
    # Integer offset and aligned 500 m source window, plus interpolation support.
    r,c=max(i//5-2,0),max(j//5-2,0)
    z=np.full((h,b),np.nan,np.float32)
    reproject(a[r:(i+h)//5+2,c:(j+b)//5+2],z,src_transform=from_origin(122+c*.005,46-r*.005,.005,.005),src_crs='EPSG:4326',src_nodata=np.nan,dst_transform=from_origin(122+j*.001,46-i*.001,.001,.001),dst_crs='EPSG:4326',dst_nodata=np.nan,resampling=Resampling.bilinear)
    return z
def sources(folder):
    return {(int(round((45.5-float(Path(f).stem.split('_')[1]))*1000)),int(round((float(Path(f).stem.split('_')[2])-122)*1000))):f for f in glob.glob(folder+'/**/t_*.npz',recursive=True)}
def readtiles(files,i,j,h,b,names):
    a={k:np.full((h,b),np.nan,np.float32) for k in names}
    for r in range(i//500*500,i+h,500):
        for c in range(j//500*500,j+b,500):
            if (r,c) not in files:continue
            u,v=max(r,i),max(c,j)
            x,y=min(i+h,r+500),min(j+b,c+500)
            with np.load(files[r,c]) as t:
                for k in names:a[k][u-i:x-i,v-j:y-j]=t[k][u-r:x-r,v-c:y-c]
    return a
def encode(x):
    return np.where(np.isfinite(x),np.rint(np.clip(x,0,1)*10000),65535).astype('uint16')
def cold(B,A,S,M):
    Y=dict(p10=B[0],p3=B[1],s2=A['s2w'],s100=S,modis=A['modis'])
    Z=A['g_z']
    land=(Z>0)&(A['water']<.5)
    base=land&np.isfinite(sum(B))
    forest=base&(A['tree']>=.8)
    full=forest&(Z>100)&np.isfinite(Y['s2']+S+Y['modis'])
    kind=np.zeros(Z.shape,'uint8')
    O=[np.full_like(Z,np.nan) for _ in B]
    for mask,q,c,mod in [(base,2,M['c2'],M['m2']),(forest,3,M['c2'],M['m2']),(full,1,M['c'],M['m'])]:
        if not mask.any():continue
        z=Y if q==1 else dict(Y,s2=B[1],s100=B[1],modis=B[1])
        D=w.feats({'g_z':Z},z,mask)
        ok=mask&np.isfinite(D['hm']+D['hm3']+(D['mc7']+D['sc7']+D['sm'] if q==1 else 0))
        if not ok.any():continue
        X=np.stack([(A if k.startswith('g_') else D)[k][ok] for k in c],1).astype('float32')
        v=mod.predict(X)
        kind[ok]=q
        for k in range(3):O[k][ok]=np.clip(w.f.box(B[k],mask)[ok]+v*(1 if k==0 else w.DAY),0,1)
    kind[forest&(kind==2)]=3
    rest=land&(kind==0)&np.isfinite(sum(B))
    kind[rest]=4
    for x,y in zip(O,B):x[rest]=y[rest]
    return O,kind
def main(season):
    win=season=='winter'
    part='nov_apr' if win else 'may_oct'
    prefix='kiri_slope_cloud_100m_kyushu_'+part
    base='kiri_slope_cloud_500m_nov_apr_day'
    B=[w.full1030(),wd.v20(base,'day_low_nov_apr'),wd.v20(base,'day_total_nov_apr')] if win else [wd.v20('kiri_slope_cloud_500m','warm'),wd.v20('kiri_slope_cloud_500m_total_estimate','total_low_cloud_estimate')]
    files=sources('kt' if win else 'terrain')
    assert files
    if win:
        import j21source
        assert len(files)==len(j21source.tiles()),(len(files),len(j21source.tiles()))
        M=joblib.load('model/w100.joblib')
        print('frozen model',M['v'],len(files))
        names=set(['s2w','water','tree','g_z']+[k for k in M['c'] if k.startswith('g_')])
    with np.load('p/px.npz') as p:
        z5=np.zeros_like(B[0]);z5[p['i'],p['j']]=p['z']
    root=Path('output');root.mkdir(exist_ok=True)
    def path(x):return 'z20/'+x+'.tif'
    with ExitStack() as stack:
        op=lambda x:stack.enter_context(rio.open(path(x)))
        summer=op('kiri_slope_cloud_100m')
        quality=op('kiri_slope_cloud_100m_quality')
        if win:modis=stack.enter_context(rio.open('kf/modis.tif'))
        else:pm=op('kiri_slope_cloud_250m_early_afternoon')
        ky=[op(prefix+t) for t in ('','_quality','_equal_elevation_difference')]
        outs=[]
        for k,src in enumerate(ky):
            ds=stack.enter_context(rio.open(root/(season+['','_quality','_diff'][k]+'.tif'),'w',driver='GTiff',width=25000,height=22000,count=src.count,transform=from_origin(122,46,.001,.001),crs='EPSG:4326',dtype=src.dtypes[0],nodata=src.nodata,tiled=True,blockxsize=256,blockysize=256,compress='deflate',predictor=2,SPARSE_OK='TRUE',BIGTIFF='YES'))
            ds.descriptions=src.descriptions;ds.scales=src.scales;outs.append(ds)
        for r in range(0,22000,1000):
            for c in range(0,25000,1000):
                if not np.isfinite(B[-1][r//5:r//5+200,c//5:c//5+200]).any():continue
                if 11000<=r<19000 and 6500<=c and c+1000<=10500:continue
                i,j=max(0,r-30),max(0,c-30)
                h,b=min(22000,r+1030)-i,min(25000,c+1030)-j
                region(i,j,h,b)
                W=Window(j,i,b,h)
                S=summer.read(1,window=W,masked=True).astype('float32').filled(np.nan)*1e-4
                G=[window(x,i,j,h,b) for x in B]
                if win:
                    A=readtiles(files,i,j,h,b,names)
                    A['modis']=modis.read(1,window=W,masked=True).astype('float32').filled(np.nan)
                    Z=A['g_z']
                    O,K=cold(G,A,S,M)
                else:
                    Z=readtiles(files,i,j,h,b,['z'])['z']
                    K=quality.read(1,window=W)
                    P=np.full_like(S,np.nan)
                    reproject(rio.band(pm,1),P,dst_transform=summer.window_transform(W),dst_crs='EPSG:4326',src_nodata=pm.nodata,dst_nodata=np.nan,resampling=Resampling.bilinear)
                    P*=1e-4
                    land=(K>0)&np.isfinite(sum(G))
                    m=land&np.isfinite(P+S)
                    box=lambda x:w.f.box(x,m)
                    v=.40*(S-box(S))+.44*(P-box(P))
                    ok=m&np.isfinite(v)
                    O=[np.where(ok,np.clip(box(x)+v,0,1),np.where(land,x,np.nan)) for x in G]
                    K=np.where(ok,K,np.where(land,4,0)).astype('uint8')
                # Respect native seasonal support and never fill gaps with zero.
                native=np.repeat(np.repeat(np.isfinite(B[-1][i//5:(i+h)//5,j//5:(j+b)//5]),5,0),5,1)
                K[~native]=0
                low=np.where(K>0,np.round(O[-2]*1e4)/1e4,np.nan)
                D=w.diff100(low,np.nan_to_num(Z),B[-2],z5)
                crop=np.s_[r-i:r-i+1000,c-j:c-j+1000]
                dst=Window(c,r,1000,1000)
                for idx,x in enumerate(O,1):outs[0].write(encode(np.where(K>0,x,np.nan)[crop]),idx,window=dst)
                outs[1].write(K[crop],1,window=dst)
                outs[2].write(np.where(np.isfinite(D),np.round(D*1e4),-32768).astype('int16')[crop],1,window=dst)
            print('completed latitude',46-r/1000,flush=True)
        for src,dst in zip(ky,outs):
            for _,u in src.block_windows(1):
                dst.write(src.read(window=u),window=Window(6500+u.col_off,11000+u.row_off,u.width,u.height))
    stats=[]
    with rio.open(root/(season+'.tif')) as a,rio.open(root/(season+'_quality.tif')) as q:
        for r in range(0,22000,500):
            W=Window(0,r,25000,500)
            k=q.read(1,window=W)
            x=a.read(window=W)
            assert np.all((x<65535)==(k>0)) and np.all(x[:,k>0]<=10000)
            assert np.all(x[-1]>=x[-2])
            stats.append(dict(north=46-r/1000,**{'q'+str(i):int((k==i).sum()) for i in range(1,5)}))
        for src,idx in [(prefix,0),(prefix+'_quality',1)]:
            with rio.open(path(src)) as k:
                assert np.array_equal(k.read(),[a,q][idx].read(window=Window(6500,11000,4000,8000)))
    pd.DataFrame(stats).to_csv(root/(season+'_coverage.csv'),index=False)
    print(pd.DataFrame(stats).sum())
if __name__=='__main__':main(sys.argv[1])
