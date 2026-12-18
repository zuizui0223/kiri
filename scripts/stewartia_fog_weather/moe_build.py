from moe_era import *
from fusion_features import terrain
from scipy.special import expit
def topography():
 p=Path('moe_slope.npy')
 if not p.exists():
    out=[]
    for s in S:
        z,far,sky=terrain(*R[s][:2])
        out.append(z-far)
    np.save(p,out)
 return np.load(p)
def column(y,v):
 f=first(y)
 a=np.vstack([np.load(folder/f'{k}{v}.npy') for k in range(f//8,(f+387)//8+1)])
 return a[f%8:f%8+388]
def fields(y,base,slope):
 t=column(y,'t');q=column(y,'s')
 dates=[dt.date(y,5,26)+dt.timedelta(days=i) for i in range(98)]
 sat=np.stack([np.load(f'moe_sat/{d}.npy') for d in dates])
 h=np.arange(2328)
 # Daily Terra Japan daytime scene is admitted only from 12 UTC (21 JST).
 latest=np.maximum.accumulate(np.where(sat[:,:,2].sum(1)>0,np.arange(98),-1))
 assert latest[1]>=0
 day=latest[(h+12)//24]
 # Initial hours cannot enter JJA forecast windows.
 day=np.maximum(day,0)
 assert np.all(day*24-12<=h)
 out=[]
 for k,s in enumerate(S):
    x,lat,z=R[s]
    a,b=x/1.5-84,(90+lat)/1.5-78
    i,j=int(a),int(b)
    u,v=a-i,b-j
    def interp(arr):
        return (1-u)*((1-v)*arr[:,:,i,j]+v*arr[:,:,i,j+1])+u*((1-v)*arr[:,:,i+1,j]+v*arr[:,:,i+1,j+1])
    temp=interp(t);hum=interp(q)
    pressure=np.array([700,850,925,1000])
    tc=temp-273.15
    rh=(hum*pressure/(.622+.378*hum)/(6.112*np.exp(17.67*tc/(tc+243.5)))).clip(0,1.2)
    # Lower of two levels is chosen by site height. Coarse levels may intersect actual terrain.
    lo=2 if z<600 else 1
    inversion=temp[:,lo-1]-temp[:,lo]
    wet=rh[:,lo]
    direction=np.load(f'moew{y}_{k//8*8}.npz')[s][:,0]
    wind=base[k,:,2]
    lift=wind*slope[k,((direction+5)//10).astype(int)%36]/4500
    dqdx=(q[:,lo,i+1,j]-q[:,lo,i-1,j])/(333*np.cos(np.deg2rad(lat)))
    dqdy=(q[:,lo,i,j+1]-q[:,lo,i,j-1])/333
    angle=np.deg2rad(direction)
    adv=wind*3600*(dqdx[h//6]*np.sin(angle)+dqdy[h//6]*np.cos(angle))
    vert=np.c_[inversion,wet,rh[:,lo-1],tc[:,lo],hum[:,lo]*1000][h//6]
    raw=base[k]
    night=((h+9)%24>=19)|((h+9)%24<=5)
    calm=np.exp(-(wind/2)**2)
    moist=expit((wet[h//6]-.8)*10)
    rad=night*(calm+raw[:,8])+.7*expit((inversion[h//6]+2)/2)+.4*np.tanh(raw[:,9])
    move=(1-calm)+.8*moist+.7*np.tanh(adv/.2)
    hill=1.6*np.tanh(np.maximum(lift,0)/.04)+.8*raw[:,3]+.5*moist
    prior=np.c_[rad,move,hill]
    # 20 surface, 7 atmospheric/flow, 3 process scores, 5 satellite.
    out.append(np.c_[raw,vert,lift,adv,prior,sat[day,k],h+12-day*24])
 return np.array(out,dtype='f')
if __name__=='__main__':
 slope=topography()
 base=np.load('seq_x.npy',mmap_mode='r').reshape(9,57,2328,20)
 x=np.lib.format.open_memmap('moe_x.npy','w+',dtype='f',shape=(9,57,2328,35))
 for i,y in enumerate(years):
    x[i]=fields(y,base[i],slope)
    assert np.isfinite(x[i]).all()
    print(y,x[i,:,:,20:27].mean((0,1)),flush=True)
