from microbudget import fluxes,CAP
from numba import njit
import numpy as np
import pandas as pd
keys=['dry30','freq48','freq72','freq120','hotLoss','rewet24']
audit=['hours30','empty30','hotThreshold','nRecover']
@njit
def events(wet,season):
    n=np.zeros(2)
    dur=np.zeros(2)
    daily=np.zeros(len(wet)//24)
    counts=daily.copy()
    lengths=daily.copy()
    freq=np.zeros(3)
    recover=0.
    nr=0
    for k in range(wet.shape[1]):
        last=0
        for t in range(1,len(wet)):
            if wet[t,k]:daily[t//24]+=1
            if wet[t,k]==wet[t-1,k]:continue
            span=t-last
            s=season[last]
            if wet[t,k]:
                if span>=48 and season[t]>=0:
                    nr+=1
                    recover+=wet[t:t+24,k].sum()
                if s>=0:
                    freq[0]+=span>=48
                    freq[1]+=span>=72
                    freq[2]+=span>=120
            elif s>=0:
                n[s]+=1
                dur[s]+=min(span,24)
                counts[last//24]+=1
                lengths[last//24]+=min(span,24)
            last=t
        if season[last]>=0:
            if wet[last,k]:
                s=season[last]
                n[s]+=1
                dur[s]+=24
                counts[last//24]+=1
                lengths[last//24]+=24
            else:freq+=1 # trailing buffer is longer than 120 h
    assert n.min()>0 and nr>0
    dry=0.
    hrs=0.
    empty=0.
    edges=(7,372,737,1103)
    for y in range(3):
        low=1e20
        chosen=-1
        for day in range(edges[y],edges[y+1]-29):
            total=daily[day:day+30].sum()
            if total<low:
                low=total
                chosen=day
        hrs+=low/wet.shape[1]
        number=counts[chosen:chosen+30].sum()
        if number>0:dry+=lengths[chosen:chosen+30].sum()/number
        else:empty+=1
    freq/=3*wet.shape[1]
    return np.array([dur[0]/n[0],dur[1]/n[1],dry/3,freq[0],freq[1],freq[2],0.,recover/nr,hrs/3,empty,0.,nr/wet.shape[1]])

@njit
def budget(rain,dew,evap,temp,p,u,season,weights):
    film=np.zeros(u.shape[1])
    wet=np.empty((len(rain),len(film)),np.bool_)
    hot=np.quantile(temp[168:-168],.9)
    loss=0.
    hours=0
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
            if season[t]>=0 and temp[t]>=hot and prev>=.01:
                hours+=1
                loss+=max(0.,prev-film[k])
    ans=events(wet,season)
    assert hours>0
    ans[6]=loss/hours
    ans[10]=hot
    return ans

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
        vals=np.array([budget(r[i],dew[i],evap[i],temp[i],prob[:,i],u,season,weights[i]) for i in range(len(frame))])
        for j,key in enumerate(['Full0','Full1']+keys+audit):result[key]=vals[:,j]
    return pd.DataFrame(result,index=frame.index)
