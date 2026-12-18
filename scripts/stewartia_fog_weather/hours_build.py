from hours_grid import *
from pyproj import Transformer
tr=Transformer.from_crs(4326,6933,always_xy=True)
H=np.load('mtn_era/2020060100_geopotential_at_surface.npy')/9.80665
slope=np.load('moe_slope.npy')
def make(k,y,a,m):
 s=S[k];lon,lat,z=R[s]
 x0,y0=tr.transform(lon,lat)
 b=int(x0//150000)*100+int(y0//150000)
 h=H[round((90-lat)*4)-195,round(lon*4)-510]
 t,month,hour,r,prior,fog,vpd,vis=a.T
 ix=np.flatnonzero(r==0)
 onset=(ix>0)&(t[ix]-t[ix-1]==1)&(vis[ix-1]>=1000)
 j=t[ix].astype(int)-(dt.datetime(y,5,27)-dt.datetime(y,1,1)).days*24-1
 assert (j>=6).all()
 T,D,C,w,az=m.T
 gap=125*np.maximum(0,T-D)+h-z
 lift=w*slope[k,((az+5)//10).astype(int)%36]/4500
 phase=hour[ix]*np.pi/12
 # No observations or future weather enter the feature matrix.
 X=np.column_stack([np.sin(phase),np.cos(phase),month[ix],0*j+z,T[j],T[j]-D[j],w[j],lift[j],
        C[j],gap[j],C[j]*np.maximum(lift[j],0)/(1+np.exp(gap[j].clip(-3000,3000)/100))])
 A=np.column_stack([k+0*j,y+0*j,b+0*j,t[ix],fog[ix],onset,prior[ix]])
 return np.c_[A,X]
if __name__=='__main__':
 ans=[]
 for path,ys in [('summer_obs.npz',years),('hours_extra.npz',extra)]:
    obs=np.load(path)
    for y in ys:
        for l,s in enumerate(sites):
            a=obs[f'{s}_{y}']
            if len(a)==0:continue
            raw=np.load(f'hr{y}_{l//8*8}.npz')[s]
            ans.append(make(S.index(s),y,a,raw))
 A=np.vstack(ans)
 assert np.isfinite(A).all()
 assert (A[:,5].sum()==700550+np.isin(A[:,1],extra).astype(float)@A[:,5])
 np.save('hours',A)
 for y in sorted(years+extra):
    v=A[A[:,1]==y]
    print(y,len(np.unique(v[:,0])),len(v),v[:,4].sum(),v[:,5].sum(),v[:,4]@v[:,5])
