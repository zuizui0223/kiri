"""Find matched terrain candidates using a high-flux subset."""
import numpy as np
import rasterio as rio
from scipy.spatial import cKDTree
from scripts.mountain_runs import write

def main():
    tile='N30E130'
    with rio.open('horizon/N30E130_07.tif') as f,rio.open('flux/N30E130_07.tif') as old:
        v=f.read();T=f.transform
        def band(name):return old.read(old.descriptions.index(name)+1)
        h=np.load('cloud/'+tile+'/summary.npz')['dsm_height_m']
        slope=band('slope_deg');aspect=(band('upslope_azimuth')+180)%360
        a,b=v[0],v[6]
        assert f.descriptions[6]=='share_5km'
        sel=(h>=600)&(h<800)&(aspect>=202.5)&(aspect<247.5)&(a>=.05)
        r,c=np.where(sel)
        X=np.column_stack([x[r,c]/scale for x,scale in zip([h,slope,aspect,a],[10,2,5,.01])])
        tree=cKDTree(X)
        pairs=[]
        for j in np.where(b[r,c]>=.7)[0]:
            for k in tree.query_ball_point(X[j],1,p=np.inf):
                if 0<=b[r[k],c[k]]<=.1 and np.hypot(r[j]-r[k],c[j]-c[k])>=5:
                    pairs.append((np.linalg.norm(X[j]-X[k]),j,k))
        rows=[];used=set()
        for score,j,k in sorted(pairs):
            if j in used or k in used:continue
            used.update([j,k])
            for ix in (j,k):
                i,l=r[ix],c[ix]
                lon,lat=T*(l+.5,i+.5)
                rows.append(dict(pair=len(used)//2,row=i,col=l,lon=lon,lat=lat,dsm=h[i,l],slope=slope[i,l],aspect=aspect[i,l],flux=a[i,l],share=b[i,l],angle=v[5,i,l]))
        print(len(r),len(pairs),len(rows)//2)
        if rows:write('horizon/pairs.csv',rows)
if __name__=='__main__':main()
