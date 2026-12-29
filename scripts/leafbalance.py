"""Exploratory wet leaf model. Water in mm; hourly fluxes in mm per hour."""
import numpy as np
import pandas as pd

def episodes(wet,hist=None):
    # 06 JST origin. Count new wettings from noon to 05 JST only.
    # Follow through a dry observation even if a later day is needed.
    length=np.zeros_like(wet[:,0],dtype=int)
    count=length.copy(); total=count.copy(); capped=count.copy(); short=count.copy()
    for h in range(47,5,-1):
        length=np.where(wet[:,h],length+1,0)
        if h<24:
            onset=wet[:,h]&~wet[:,h-1]
            total+=onset*np.minimum(length,24)
            short+=onset*np.minimum(length,12)
            capped+=onset&(length>24)
            if hist is not None:
                for j in range(24):hist[j]+=onset&(length>j)
            count+=onset
    return count,total,capped,short

def storage(rain,evap,dew,deposit,capacity=.2,initial=0.,hist=None):
    film=np.full_like(rain[:,0],initial,dtype=float)
    wet=np.zeros_like(rain,dtype=bool)
    for h in range(48):
        film=np.minimum(capacity,film+rain[:,h]+dew[:,h]+(deposit if h==12 else 0))
        film=np.maximum(0,film-evap[:,h])
        wet[:,h]=film>=.01
    return episodes(wet,hist)

def exposure(frame,weather,times,prob):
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
    fog=.05*(T[:,12]>0)
    # Integrate over the two possible 18 JST states rather than wet every leaf by p*deposit.
    result={}
    warm=times[::48].month.isin(range(5,11))
    for key,cap,ev,de,init in [('lwd',.2,evap,dew,0),('noDew',.2,evap,dew*0,0),
                              ('noSun',.2,flux(lw)[0],dew,0),('small',.1,evap,dew,0),
                              ('large',.4,evap,dew,0),('startWet',.2,evap,dew,.2)]:
        shape=(24,)+prob.shape
        h0=np.zeros(shape,int) if key=='lwd' else None
        h1=np.zeros(shape,int) if key=='lwd' else None
        off=storage(rain,ev,de,0,cap,init,h0)
        on=storage(rain,ev,de,fog,cap,init,h1)
        for w in (0,1):
            m=warm==w
            def aggregate(q):
                return [((1-q)*x+q*y)[m].sum(0) for x,y in zip(off,on)]
            n,d,c,s=aggregate(prob)
            def ratio(x,y):return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)
            suffix=str(w)
            result[key+suffix]=ratio(d,n)
            if key=='lwd':
                curve=((1-prob)*h0+prob*h1)[:,m].sum(1)
                assert np.allclose(curve.sum(0),d) and np.allclose(curve[0],n)
                for j in range(24):result[f'survive{j+1}_'+suffix]=ratio(curve[j],n)
                result['rate'+suffix]=n/m.sum()
                result['trunc'+suffix]=ratio(c,n)
                result['short'+suffix]=ratio(s,n)
                result['noFog'+suffix]=ratio(off[1][m].sum(0),off[0][m].sum(0))
                n0,d0,_,_=aggregate(prob*(pr[:,12]*1000<.1))
                result['dryFog'+suffix]=ratio(d0,n0)
    return pd.DataFrame(result,index=frame.index)
