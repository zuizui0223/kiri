from wetlightbudget import fluxes,overlap,CAP,events
from numba import njit
import numpy as np
import pandas as pd
keys=['gross','net']
audit=['resp','instant','instantNet','fast','fastNet','slow','slowNet','shade','shadeNet','openGross','openNet','lowSat','lowSatNet','highSat','highSatNet','dryNet','amHours','rewet24']

@njit
def carbon(wet,season,light,leaf,temp):
    # Integrate recovery within each wet hour. Fraction of activity remaining
    # after drying falls exponentially, so a short interruption is not a reset.
    factor=np.empty((3,2))
    for j,tau in enumerate((2.,.5,6.)):
        factor[j,0]=np.exp(-1/tau)
        factor[j,1]=tau*(1-factor[j,0])
    state=np.ones((wet.shape[1],3))
    total=np.zeros(11)
    for t in range(len(wet)):
        gross=0.
        if leaf[t]>0:
            gross=.9*(1-np.exp(-2.995732273554*light[t]/32.55))
        rd=.05*2**((leaf[t]-20)/10)
        alt1=1.18*(1-np.exp(-2.995732273554*light[t]/24.6)) if leaf[t]>0 else 0.
        alt2=.62*(1-np.exp(-2.995732273554*light[t]/40.5)) if leaf[t]>0 else 0.
        low=.9*(1-np.exp(-2.995732273554*light[t]/24.6)) if leaf[t]>0 else 0.
        high=.9*(1-np.exp(-2.995732273554*light[t]/120)) if leaf[t]>0 else 0.
        for k in range(wet.shape[1]):
            if not wet[t,k]:
                for j in range(3):state[k,j]*=.9200444146293233 # exp(-1/12)
                if season[t]>=0:total[10]+=.1*.05*2**((temp[t]-20)/10)
                continue
            for j in range(3):
                avg=1-(1-state[k,j])*factor[j,1]
                state[k,j]=1-(1-state[k,j])*factor[j,0]
                if season[t]>=0:
                    total[j]+=avg*gross
                    if j==0:
                        total[3]+=rd
                        total[4]+=gross
                        total[5]+=avg*alt1
                        total[6]+=avg*alt2
                        total[7]+=avg*low
                        total[8]+=avg*high
    # micromol CO2 / m2 / s to g C / m2 leaf / yr, averaged across draws
    a,b,c,r,g,d,e,f,h,_,z=total*(3600*12.011e-6/(3*wet.shape[1]))
    return np.array([a,a-r,r,g,g-r,b,b-r,c,c-r,d,d-.4*r,e,e-1.6*r,f,f-r,h,h-r,a-r-z])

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
    y=carbon(wet,season,light,leaf,temp)
    return np.concatenate((a[:2],y,np.array([x[0],a[7]])))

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
