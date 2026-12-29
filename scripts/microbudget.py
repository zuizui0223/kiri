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
    return rain,sw+lw,delta,deficit,T

# S: stored water. H: local humidity. W: wind response with canopy drag.
# O: same wind law without drag. Split sources are diagnostics only.
scenarios={'Base3':'','Storage':'S','Humidity':'H','Wind':'W','Open':'O',
           'NoStorage':'HW','NoHumidity':'SW','NoWind':'SH','OpenFull':'SHO',
           'Rock':'RHW','Bark':'BHW','Moss':'MHW','Full':'SHW'}

@njit
def budget(rain,dew,evap,temp,p,u,season,weights):
    film=np.zeros(u.shape[1])
    start=np.full(len(film),-1)
    n=np.zeros(2)
    dur=np.zeros(2)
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
            film[k]=max(0.,min(CAP,film[k]+water+fog)-evap[t])
            if film[k]>=.01:
                if start[k]<0:start[k]=t
            elif start[k]>=0:
                s=season[start[k]]
                if s>=0:
                    n[s]+=1
                    dur[s]+=min(24,t-start[k])
                start[k]=-1
    for t0 in start:
        if t0>=0 and season[t0]>=0:
            n[season[t0]]+=1
            dur[season[t0]]+=min(24,len(rain)-t0)
    assert n.min()>0
    return dur/n

def multi(frame,weather,times,prob):
    rain,net,delta,deficit,T=fluxes(frame,weather,times)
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
    for met in ('','H','W','HW','O','HO'):
        h=12.
        if 'W' in met or 'O' in met:
            local=speed*(np.exp(-2*cover) if 'W' in met else 1.)
            h=6+4*np.sqrt(local)
        v=deficit*(1-.4*wet) if 'H' in met else deficit
        latent=(delta*net+h*v)/(delta+.066)
        leaf=T+(net-latent)/h
        evap=flat(np.maximum(latent,0)*3600/2450000)
        dew=flat(np.maximum(-latent,0)*3600/2450000*(leaf>0))
        for name,flags in scenarios.items():
            if ''.join(c for c in flags if c in 'HWO')!=met:continue
            mask=np.array([float('S' in flags or j in flags) for j in 'RBM'])
            vals=np.array([budget(r[i],dew[i],evap[i],temp[i],prob[:,i],u,season,weights[i]*mask) for i in range(len(frame))])
            for j in range(2):result[name+str(j)]=vals[:,j]
    assert len(result)==len(scenarios)*2
    return pd.DataFrame(result,index=frame.index)
