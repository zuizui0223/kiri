from pathlib import Path
import numpy as np
import rasterio as rio
from scripts.mountain_lwc import inputs
from scripts.mountain_runs import write

def main():
    _,lwc,_=inputs();rows=[]
    for p in sorted(Path('flux').glob('*.tif')):
        tile,m=p.stem.split('_')
        wind=[np.load(f'wind/{m}_{k}.npz') for k in range(4)]
        u,v=[np.concatenate([a[key] for a in wind]) for key in ('u','v')]
        z=np.concatenate([np.load(f'raw/{m}_{k}.npz')['height_gpm'] for k in range(4)])
        ids=list(wind[0]['ids'])
        dsm=np.load(f'cloud/{tile}/summary.npz')['dsm_height_m'].astype(float)
        L=lwc[:168] if m=='02' else lwc[168:]
        with rio.open(p) as f:
            def band(k):return f.read(f.descriptions.index(k)+1)
            H=band('horizontal');F=band('slope_flux_1')
            assert (F<=H+1e-6).all()
            assert np.all(np.hypot(band('east')[H>=0],band('north')[H>=0])<=H[H>=0]+1e-6)
            r,c=np.where(F>=0);errors=[]
            for n in np.linspace(0,len(r)-1,20,dtype=int):
                i,j=r[n],c[n]
                lon,lat=f.xy(i,j);x=lon*4;y=(90+lat)*4
                series=np.zeros((3,168))
                for sy in (0,1):
                    for sx in (0,1):
                        ix=ids.index((int(y)+sy)*1440+int(x)+sx)
                        w=(1-abs(x-int(x)-sx))*(1-abs(y-int(y)-sy))
                        for t in range(168):
                            k=np.searchsorted(-z[t,ix],-dsm[i,j]);assert 0<k<47
                            b=(dsm[i,j]-z[t,ix,k])/(z[t,ix,k-1]-z[t,ix,k])
                            for a,arr in enumerate([L,u,v]):
                                series[a,t]+=w*(b*arr[t,ix,k-1]+(1-b)*arr[t,ix,k])
                l,ue,vn=series
                tangent_x=[2*111320*f.transform.a*np.cos(np.radians(lat)),0,dsm[i,j+1]-dsm[i,j-1]]
                tangent_y=[0,-2*111132*f.transform.e,dsm[i-1,j]-dsm[i+1,j]]
                norm=np.cross(tangent_x,tangent_y);norm/=np.linalg.norm(norm)
                projected=np.maximum(0,-norm[0]*ue-norm[1]*vn)
                errors.extend([abs((l*np.hypot(ue,vn)).mean()-H[i,j]),abs((l*projected).mean()-F[i,j])])
            assert max(errors)<1e-6
            rows.append(dict(tile=tile,month=m,points=len(errors)//2,max_error=max(errors)))
    assert len(rows)==4
    write('flux/verify.csv',rows)
if __name__=='__main__':main()
