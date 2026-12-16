"""Replay selected target/launch combinations from raw columns without gridded caches."""
from pathlib import Path
import numpy as np
import rasterio as rio
from scripts.mountain_runs import write
from scripts.mountain_horizon import load_grid
from scripts.parcel_lcl import bolton

def interp(z,fields,ids,x,y,alt):
    x=x*4;y=(90+y)*4
    result=np.zeros(len(fields))
    for row in [int(y),int(y)+1]:
        for col in [int(x),int(x)+1]:
            j=ids.index(1440*row+col)
            w=(1-abs(col-x))*(1-abs(row-y))
            for i,a in enumerate(fields):
                result[i]+=w*np.interp(alt,z[j,::-1],a[j,::-1],left=np.nan,right=np.nan)
    return result

def verify():
    rows=[]
    for m in (2,7):
        def get(path):
            a=[dict(np.load(f'{path}/{m:02d}_{p}.npz')) for p in range(4)]
            return a[0],lambda key: np.concatenate([d[key] for d in a])
        raw,col=get('raw');_,wind=get('wind');source,sky=get('sourceair')
        ids=list(raw['ids']);halo=list(source['ids'])
        z,u,v=col('height_gpm'),wind('u'),wind('v')
        A,B=source['pv']
        P=(A[1:]+A[:-1]+(B[1:]+B[:-1])*sky('sp')[...,None])/2
        high=sky('z');T=sky('T');q=sky('q');cf=sky('cf')
        for tile in ['N30E130','N38E138']:
            d=load_grid(tile);h=np.load('cloud/'+tile+'/summary.npz')['dsm_height_m']
            with rio.open(f'lift/{tile}_{m:02d}.tif') as f:
                vout=f.read()
                rr,cc=np.where(vout[0]>=0)
                for k in np.linspace(0,len(rr)-1,12,dtype=int):
                    r,c=rr[k],cc[k];x,y=f.xy(r,c)
                    counts=np.zeros(7)
                    for t in range(168):
                        east,north=interp(z[t],[u[t],v[t]],ids,x,y,h[r,c]).astype('f4')
                        s=np.hypot(east,north)
                        if s<1:continue
                        s=np.hypot(float(east),float(north))
                        distances=np.arange(100,5001,100)
                        lat=y-distances*north/s/111132
                        lon=x-distances*east/s/(111320*np.cos(np.radians(y)))
                        rc=(lat-f.transform.f)/f.transform.e-.5
                        co=(lon-f.transform.c)/f.transform.a-.5
                        a=rc.astype(int);b=co.astype(int)
                        i=rc-a;j=co-b
                        height=(1-i)*((1-j)*d[a,b]+j*d[a,b+1])+i*((1-j)*d[a+1,b]+j*d[a+1,b+1])
                        p,temp,q0,cloud=interp(high[t],[P[t],T[t],q[t],cf[t]],halo,lon[-1],lat[-1],height[-1]+100)
                        if not np.isfinite(p+temp+q0+cloud) or q0<=0:continue
                        counts[0]+=1
                        if cloud>=.05:counts[1]+=1;continue
                        D=bolton(p,temp,q0)
                        if D==0:counts[2]+=1;continue
                        counts[3]+=1
                        if h[r,c]>=height[-1]+D:counts[6]+=1
                        elif height.max()>=height[-1]+D:counts[5]+=1
                        else:counts[4]+=1
                    err=np.max(abs(counts-vout[:7,r,c]))
                    rows.append(dict(tile=tile,month=m,row=r,col=c,max_count_error=err))
    write('lift/verification.csv',rows)
    assert len(rows)==48 and max(row['max_count_error'] for row in rows)==0
if __name__=='__main__':verify()
