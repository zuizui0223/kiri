"""Leave one station out across both years. Frequencies in input are percentages."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from pathlib import Path

out = Path('results/station_count')
out.mkdir(exist_ok=True)
data = pd.read_csv('results/transfer_ht/sites.csv')
data = data[(data['sample']=='all') & data.year.isin([2012,2014]) &
            (((data.reg=='JP') & (data.target=='fog')) | ((data.reg=='TW') & (data.target=='humid')))].copy()
assert len(data)==24
data['observed']=100*np.rint(data.times*data.observed/100)/data.times
def logits(values):
    return logit(np.clip(values/100, 1e-6, 1-1e-6))
data['offset'] = logits(data.raw)

from itertools import combinations
def intercept(train, region):
    stations = list(train.station.unique())
    regions = list(train.reg.unique())
    X = np.column_stack([np.ones(len(train)),np.zeros(len(train)),
                         *[train.reg.eq(r) for r in regions],*[train.station.eq(s) for s in stations]])
    trials=train.times.to_numpy()
    events=np.rint(trials*train.observed/100)
    penalty=np.r_[.01,1.,np.ones(len(regions)+len(stations))]
    def objective(b):
        eta=train.offset.to_numpy()+X@b
        return (sum(trials*np.logaddexp(0,eta)-events*eta)+sum(penalty*b*b)/2,
                X.T@(trials*expit(eta)-events)+penalty*b)
    fit=minimize(objective,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-13,'maxiter':1000})
    assert fit.success,fit.message

    return fit.x[0]+(fit.x[2+regions.index(region)] if region in regions else 0.)

from scipy.spatial.distance import cdist
features=pd.read_csv('results/station_coverage/features.csv').set_index('station')
targets=['Nikko','Yushan']
for target in targets:
    region=features.loc[target,'reg']
    loc=features[features.reg==region][['elev','mci']].sort_index()
    scaled=(loc-loc.min())/(loc.max()-loc.min())
    dist=pd.DataFrame(cdist(scaled,scaled),index=loc.index,columns=loc.index)
    candidates=loc.index.drop(target)
    # Existing-network diagnostic: always include the highest available calibration site.
    high=loc.loc[candidates,'elev'].idxmax()
    scores=[]
    for chosen in combinations(candidates,3):
        train=data[~data.station.isin(targets)&((data.reg!=region)|data.station.isin(chosen))]
        assert not set(targets)&set(train.station)
        test=data[data.station==target]
        estimate=100*expit(test.offset+intercept(train,region))
        obs,pred=np.average(np.column_stack([test.observed,estimate]),weights=test.times,axis=0)
        nearest=dist[list(chosen)].min(axis=1)
        edges=(scaled.loc[list(chosen)].min()**2+(1-scaled.loc[list(chosen)].max())**2).sum()
        scores.append(dict(chosen='+'.join(chosen),high=high in chosen,worst=nearest.max(),mean=nearest.mean(),edges=edges,error=abs(obs-pred),observed=obs,predicted=pred))
    df=pd.DataFrame(scores)
    subset=df[df.high].sort_values(['worst','mean','edges','chosen'])
    print('FIXED',target,high,subset.iloc[0].to_dict(),'random',df.error.mean(),'conditional',subset.error.mean(),'sizes',len(df),len(subset))
    df.to_csv(target+'.csv',index=False)
