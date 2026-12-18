from hours_grid import *
from fusion_features import terrain
def wind():
 A=np.load('hours.npy',mmap_mode='r')
 out=np.full((len(A),3),np.nan,dtype='f')
 for l,s in enumerate(sites):
    k=S.index(s)
    _,_,sky=terrain(*R[s][:2])
    idx=np.flatnonzero(A[:,0]==k)
    for y in years+extra:
        j=idx[A[idx,1]==y]
        start=(dt.datetime(y,5,27)-dt.datetime(y,1,1)).days*24
        h=A[j,3].astype(int)-start-1
        raw=np.load(f'hr{y}_{l//8*8}.npz')[s]
        T,D,low,w,az=raw.T
        assert np.allclose(T[h],A[j,11])
        angle=sky[((az+5)//10).astype(int)%36]
        vapor=6.112*np.exp(17.67*D/(D+243.5))
        transport=w*vapor*np.exp(-angle/.1)
        out[j]=np.c_[angle[h],transport[h],transport[h[:,None]-np.arange(6)].mean(1)]
 assert np.isfinite(out).all()
 np.save('spatial_wind',out)
if __name__=='__main__':wind()
