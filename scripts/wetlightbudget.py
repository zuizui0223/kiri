import numpy as np
import pandas as pd
from numba import njit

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
    rain=np.maximum(pr*1000,0)*(T>0)*(1-.5*cover)
    return rain,sw+lw,delta,deficit,T,sw/.75*2.3


from droughtbudget import events
keys=['amHours','amMol']
audit=['hotDry','dryByNoon','reachLight','lightHours','lightMol','hours5','mol5','hours20','mol20','yrHours','yrMol','rewet24','nRecover','hotT','highVPD']

@njit
def overlap(wet,season,temp,vpd,light,leaf):
    hot=np.quantile(temp[168:-168],.9)
    high=np.quantile(vpd[168:-168],.9)
    x=np.zeros(13)
    nr=0
    for k in range(wet.shape[1]):
        dry=0
        for t in range(len(wet)):
            if not wet[t,k]:
                dry+=1
                continue
            if season[t]>=0:
                if light[t]>=10 and leaf[t]>0:
                    x[11]+=1
                    x[12]+=light[t]*.0036
                if dry>=48:
                    nr+=1
                    # Hourly interval end stamps 06..12 cover 05:00..12:00 JST.
                    begin=(t//24+1)*24+6
                    end=begin+7
                    stop=t+1
                    while stop<end and wet[stop,k]:stop+=1
                    if stop<end:
                        x[3]+=1
                        if temp[stop]>=hot and vpd[stop]>=high:x[2]+=1
                    seen=False
                    for j in range(begin,end):
                        q=light[j]
                        if q>=10 and leaf[j]>0:
                            x[5]+=1
                            x[6]+=q*.0036
                        if j>=stop or leaf[j]<=0:continue
                        if q>=5:
                            x[7]+=1
                            x[8]+=q*.0036
                        if q>=10:
                            x[0]+=1
                            x[1]+=q*.0036
                            seen=True
                        if q>=20:
                            x[9]+=1
                            x[10]+=q*.0036
                    if seen:x[4]+=1
            dry=0
    assert nr>0
    x[:11]/=nr
    x[11:]/=3*wet.shape[1]
    return x,hot,high

@njit
def budget(rain,dew,evap,temp,p,u,season,weights,vpd,light,leaf):
    film=np.zeros(u.shape[1])
    wet=np.empty((len(rain),len(film)),np.bool_)
    reservoir=np.zeros(3)
    capacity=(.2,.6,1.5)
    release=(.08,.025,.009)
    for t in range(len(rain)):
        supply=0.
        for j in range(3):
            store=min(capacity[j],reservoir[j]+rain[t])
            store=max(0.,store-.15*evap[t])
            transfer=store*release[j] if temp[t]>0 else 0.
            reservoir[j]=store-transfer
            supply+=weights[j]*transfer
        water=rain[t]+dew[t]+supply
        evening=t%24==18 and temp[t]>0
        for k in range(len(film)):
            fog=.05 if evening and u[t//24,k]<p[t//24] else 0.
            prev=film[k]
            film[k]=max(0.,min(CAP,prev+water+fog)-evap[t])
            wet[t,k]=film[k]>=.01
    a=events(wet,season)
    x,hot,high=overlap(wet,season,temp,vpd,light,leaf)
    return np.concatenate((a[:2],x,np.array([a[7],a[-1],hot,high])))

def multi(frame,weather,times,prob):
    rain,net,delta,deficit,T,ppfd=fluxes(frame,weather,times)
    speed=np.hypot(weather[:,:,5],weather[:,:,6])
    cover=frame.cover.values
    wet=1-(1-frame.stream.values)*(1-frame.seep.values)
    rock=np.clip(np.tan(frame.slope.values),0,1)
    bark=cover
    moss=cover*(.5+.5*wet)
    weights=.5*np.column_stack([rock,bark,moss])/3
    assert np.isfinite(weights).all() and np.isfinite(prob).all()
    season=times.month.isin(range(5,11)).astype('i')
    season[:168]=-1
    season[-168:]=-1
    def draws(days,seed):
        rng=np.random.default_rng(seed)
        return rng.permuted((np.arange(32)+rng.random((days,32)))/32,axis=1)
    u=np.vstack([draws(730,20261230),draws(380,20261229)])
    def flat(q):return np.ascontiguousarray(q.reshape(len(times),-1).T)
    r,temp=flat(rain),flat(T)
    result={}
    for met in ('HW',):
        h=12.
        if 'W' in met or 'O' in met:
            local=speed*(np.exp(-2*cover) if 'W' in met else 1.)
            h=6+4*np.sqrt(local)
        v=deficit*(1-.4*wet) if 'H' in met else deficit
        latent=(delta*net+h*v)/(delta+.066)
        leaf=T+(net-latent)/h
        evap=flat(np.maximum(latent,0)*3600/2450000)
        dew=flat(np.maximum(-latent,0)*3600/2450000*(leaf>0))
        vp,li,lt=flat(v),flat(ppfd),flat(leaf)
        vals=np.array([budget(r[i],dew[i],evap[i],temp[i],prob[:,i],u,season,weights[i],vp[i],li[i],lt[i]) for i in range(len(frame))])
        for j,key in enumerate(['Full0','Full1']+keys+audit):result[key]=vals[:,j]
    return pd.DataFrame(result,index=frame.index)
