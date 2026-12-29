import numpy as np
import pandas as pd
from leafbalance import episodes

CAP=.1
def fluxes(frame,weather,times):
    # Midpoints of hourly radiation accumulation intervals
    t=times-pd.Timedelta(minutes=30)
    a=2*np.pi/365*(t.dayofyear.to_numpy()-1)
    eq=229.18*(.000075+.001868*np.cos(a)-.032077*np.sin(a)-.014615*np.cos(2*a)-.040849*np.sin(2*a))
    dec=(.006918-.399912*np.cos(a)+.070257*np.sin(a)-.006758*np.cos(2*a)+.000907*np.sin(2*a)-.002697*np.cos(3*a)+.00148*np.sin(3*a))[:,None]
    lat=np.radians(frame.lat.values)
    ha=np.radians(((t.hour.to_numpy()*60+30+eq-720)/4)[:,None]+frame.lon.values-135)
    up=np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha)
    east=-np.cos(dec)*np.sin(ha)
    north=np.cos(lat)*np.sin(dec)-np.sin(lat)*np.cos(dec)*np.cos(ha)
    az=np.arctan2(east,north)*16/np.pi%32
    k=az.astype(int)%32
    H=frame[['h'+str(i) for i in range(32)]].values
    ix=np.arange(len(frame))
    horizon=H[ix,k]*(1-az%1)+H[ix,(k+1)%32]*(az%1)
    visible=(up>0)&(np.arcsin(np.clip(up,-1,1))>horizon)
    cover=np.clip(frame.cover.values,0,1)
    sky=np.mean(np.cos(np.maximum(0,H))**2,axis=1)
    gap=(1-.85*cover)*sky
    T,Td,pr,sw,lw=[weather[:,:,i,:] for i in range(5)]
    T=T-273.15;Td=Td-273.15
    # Effective horizontal understory surface. Sky longwave exchange is attenuated by canopy/terrain.
    sw=np.maximum(0,sw/3600)*(.35*sky+.65*visible.reshape(T.shape))*(1-.85*cover)*.75
    lw=.97*gap*(lw/3600-5.670374419e-8*(T+273.15)**4)
    def es(t):return .6108*np.exp(17.27*t/(237.3+t))
    delta=4098*es(T)/(T+237.3)**2
    deficit=np.maximum(0,es(T)-es(Td))
    # Linearized wet-surface energy balance. Fixed heat transfer coefficient, 12 W/m2/K.
    def flux(net):
        latent=(delta*net+12*deficit)/(delta+.066)
        leaf=T+(net-latent)/12
        return np.maximum(latent,0)*3600/2450000,np.maximum(-latent,0)*3600/2450000*(leaf>0)
    evap,dew=flux(sw+lw)
    rain=np.maximum(pr*1000,0)*(T>0)*(1-.5*cover)

    return rain,dew,evap,T

def films(rain,dew,evap,fog):
    # Time first; independent runs on the remaining axes.
    film=np.zeros_like(fog[0],dtype=float)
    wet=np.empty(fog.shape,bool)
    for h in range(len(rain)):
        film=np.maximum(0,np.minimum(CAP,film+rain[h]+dew[h]+fog[h])-evap[h])
        wet[h]=film>=.01
    return wet

def windows(frame,weather,times,prob):
    rain,dew,evap,T=fluxes(frame,weather,times)
    rr=[]
    for state in [0,1]:
        dep=np.zeros_like(T);dep[:,12]=state*.05*(T[:,12]>0)
        wet=films(*[z.swapaxes(0,1) for z in (rain,dew,evap,dep)]).swapaxes(0,1)
        n,l,_,_=episodes(wet)
        dn,dl,c,_=episodes(~wet)
        longest=np.zeros_like(n);current=n*0
        for h in range(6,48):
            current=np.where(wet[:,h],0,current+1)
            longest=np.maximum(longest,current)
        rr.append([n,l,dn,dl,c,longest])
    result={}
    for j in [0,1]:
        k=times[::48].month.isin(range(5,11))==j
        a,b,n,d,c,v=[((1-prob)*u+prob*y)[k].sum(0) for u,y in zip(*rr)]
        assert (a>0).all() and (n>0).all()
        result.update({f'{key}{j}':val for key,val in dict(ref=b/a,shortMax=v/k.sum(),shortRate=720*a/(18*k.sum()),shortRec=d/n,shortCens=c/n).items()})
    return pd.DataFrame(result,index=frame.index)

def metrics(wet,start,end):
    # [start,end) is the focal season. Count new events by onset.
    assert start>=1 and end+168<=len(wet)
    run=np.zeros(wet.shape[1:],np.int32)
    peak=run.copy()
    for h in range(start,end):
        run=np.where(wet[h],0,run+1)
        peak=np.maximum(peak,run)
    # Backwards lengths include the following week for end-of-season events.
    tail=run*0
    sums=np.zeros((6,*run.shape),np.int32)
    for h in range(end+167,start-1,-1):
        tail=np.where(wet[h]==wet[h+1],tail+1,1) if h<end+167 else np.ones_like(run)
        if h>=end:continue
        begin=wet[h]&~wet[h-1]
        dry=~wet[h]&wet[h-1]
        sums[0]+=begin
        sums[1]+=begin*np.minimum(tail,24)
        sums[2]+=dry
        sums[3]+=dry*np.minimum(tail,168)
        sums[4]+=dry&(tail>168)
        sums[5]+=dry*np.minimum(tail,24)
    n,w,d,r,c,z=sums.sum(1)
    assert (n>0).all() and (d>0).all()
    return dict(maxDry=peak.mean(0),rate=n*720/(end-start)/wet.shape[1],
                recover=r/d,trunc=c/d,lwd=w/n,rec24=z/d)

def annual(frame,weather,times,prob):
    rain,dew,evap,T=fluxes(frame,weather,times)
    # Stratified common draws at 18 JST; no artificial differences in neighboring sites.
    rng=np.random.default_rng(20261229)
    draws=32
    u=(np.arange(draws)+rng.random((380,draws)))/draws
    u=rng.permuted(u,axis=1)
    dep=np.zeros((len(times),draws,len(frame)),np.float32)
    dep[18::24]=.05*(u[:,:,None]<prob[:,None,:])*(T[:,18,None,:]>0)
    wet=films(*[x.reshape(len(times),1,len(frame)) for x in (rain,dew,evap)],dep)
    idx=times.get_indexer(pd.to_datetime(['2023-11-01','2024-05-01','2024-11-01']))
    assert (idx==np.array([168,4536,8952])).all()
    result={}
    for j in [0,1]:
        for key,v in metrics(wet,idx[j],idx[j+1]).items():result[key+str(j)]=v
    return pd.DataFrame(result,index=frame.index)
