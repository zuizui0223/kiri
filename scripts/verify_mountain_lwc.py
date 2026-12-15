"""Point replay with scalar pressure and interpolation calculations."""
import numpy as np
import rasterio
import glob
import csv
from scripts.mountain_runs import write

def main():
    checks=[]
    for path in sorted(glob.glob('liquid/*.tif')):
        tile,m=path.split('/')[1].split('.')[0].split('_')
        raw=[np.load(f'raw/{m}_{i}.npz') for i in range(4)]
        thermo=[np.load(f'thermo/{m}_{i}.npz') for i in range(4)]
        ids=list(raw[0]['ids'])
        A,B=thermo[0]['pv']
        z,l=[np.concatenate([a[k] for a in raw]).astype(float) for k in ('height_gpm','clwc_kgkg')]
        t,q,sp=[np.concatenate([a[k] for a in thermo]).astype(float) for k in ('T','q','sp')]
        with rasterio.open(path) as f,rasterio.open(f'hourly/{tile}_2020{m}.tif') as old:
            v=f.read()
            assert f.transform==old.transform
            assert np.array_equal(v[5],old.read(8)) and np.array_equal(v[6],old.read(9))
            assert np.array_equal(v[7]==-9999,v[5]<=0)
            r,c=np.where(v[0]>=0)
            d=np.load(f'cloud/{tile}/summary.npz')['dsm_height_m']
            errors=[]
            for ix in np.linspace(0,len(r)-1,16,dtype=int):
                i,j=r[ix],c[ix];h=d[i,j]
                x,y=f.xy(i,j);x*=4;y=(y+90)*4
                arr=np.zeros(168)
                for sy in [0,1]:
                    for sx in [0,1]:
                        u=ids.index((int(y)+sy)*1440+int(x)+sx)
                        w=(1-abs(x-int(x)-sx))*(1-abs(y-int(y)-sy))
                        for a in range(168):
                            k=np.searchsorted(-z[a,u],-h)
                            assert 0<k<47
                            for b in [k-1,k]:
                                pressure=(A[b]+A[b+1]+(B[b]+B[b+1])*sp[a,u])/2
                                rho=pressure/(287.05+.6077*287.05*q[a,u,b])/t[a,u,b]
                                frac=abs(h-z[a,u,2*k-1-b])/(z[a,u,k-1]-z[a,u,k])
                                arr[a]+=frac*w*l[a,u,b]*1000*rho
                errors.append(np.max(np.abs([arr.mean(),np.percentile(arr,95),arr.max()]-v[:3,i,j])))
            assert max(errors)<1e-6
            checks.append(dict(tile=tile,month=m,points=len(errors),max_difference_g_m3=max(errors)))
    assert len(checks)==4
    write('liquid/replay.csv',checks)
if __name__=='__main__':main()
