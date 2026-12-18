from seq_weather import *
from pyproj import Transformer
obs=np.load('summer_obs.npz')
dem=np.load('fusion.npz')
assert list(dem['ids'])==S
tr=Transformer.from_crs(4326,6933,always_xy=True)
def roll(a,n):
 c=np.r_[0,np.cumsum(a,dtype=float)]
 return c[1:]-c[np.maximum(0,np.arange(len(a))+1-n)]
def series(a,k):
 t,d,w,low,cloud,sw,ts,soil,p=a.T
 z,relief,sky=dem['X'][k,0,[0,4,6]]
 h=(np.arange(len(a))+9)%24
 night=((h>=19)|(h<=5))*(sw<10)
 clear=night*(1-cloud/100)
 cool=(np.roll(t,3)-t)*night
 pool=np.maximum(0,-relief)*night/(1+w)
 return np.column_stack([t,t-d,w,low/100,cloud/100,np.sin(h*np.pi/12),np.cos(h*np.pi/12),z+0*h,
    clear,cool,(t-ts)*night,roll(clear,6),
    pool,roll(pool,6),sky*night/(1+w),
    soil,soil-np.roll(soil,24),
    *[np.log1p(roll(p,n)) for n in (6,24,72)]]).astype('f')
def cases(s,y,k):
 a=obs[f'{s}_{y}']
 t,mo,h,r,prior,fog,vpd,vis=a.T
 i=np.where((np.diff(t)==1)&(vis[:-1]>=1000)&(r[1:]==0))[0]+1
 length=np.zeros(len(i))
 for j in np.where(fog[i]==1)[0]:
    b=i[j]
    length[j]=-1
    if b+5<len(a) and t[b+5]==t[b]+5 and not r[b:b+6].any():
        length[j]=np.cumprod(fog[b:b+6]).sum()
 x,ycoord=tr.transform(*R[s][:2])
 block=int(x//150000)*100+int(ycoord//150000)
 start=(dt.datetime(y,5,27)-dt.datetime(y,1,1))//dt.timedelta(hours=1)
 return np.column_stack([0*i+k,0*i+y,0*i+block,t[i]-start,fog[i],length,prior[i],np.log1p(vis[i-1]),np.nan_to_num(vpd[i-1],nan=-1)])
if __name__=='__main__':
 A=[];B=[]
 for y in years:
    for k,s in enumerate(S):
        b=cases(s,y,k)
        assert np.all(b[:,3]>=84)
        b[:,3]+=len(B)*2328
        A.append(b)
        B.append(series(np.load(f'seq{y}_{k//8*8}.npz')[s],k))
 X=np.vstack(B);Y=np.vstack(A)
 assert np.isfinite(X).all() and X.shape==(513*2328,20)
 np.save('seq_x',X);np.save('seq_y',Y)
