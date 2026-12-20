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

rows=[]
for region, panel in data.groupby('reg'):
    stations=sorted(panel.station.unique())
    for count in [0,1,2,3]:
        for chosen in combinations(stations,count):
            train=data[(data.reg!=region)|data.station.isin(chosen)]
            test=panel[~panel.station.isin(chosen)].copy()
            correction=intercept(train,region)
            test['estimate']=100*expit(test.offset+correction)
            for year,g in test.groupby('year'):
                assert np.array_equal(g.raw.argsort(),g.estimate.argsort())
            for name,g in test.groupby('station'):
                obs,pred=np.average(g[['observed','estimate']],axis=0,weights=g.times)
                rows.append([region,count,'+'.join(chosen) or 'none',name,obs,pred,abs(obs-pred)])
errors=pd.DataFrame(rows,columns='region count chosen test observed prediction error'.split())
errors.to_csv(out/'errors.csv',index=False)
panels=errors.groupby(['region','count','chosen']).error.mean().rename('mae').reset_index()
panels.to_csv(out/'panels.csv',index=False)
summary=panels.groupby(['region','count']).mae.agg(['size','mean','median','min','max']).reset_index()
print('BEGIN')
print(summary.to_csv(index=False))
print('END')
summary.to_csv(out/'summary.csv',index=False)
# Matched comparisons: add one calibrator and compare on exactly the same remaining sites.
gains=[]
for (region,count,chosen),small in errors.groupby(['region','count','chosen']):
    if count==3:continue
    old=set() if count==0 else set(chosen.split('+'))
    for extra in small.test:
        key='+'.join(sorted(old|{extra}))
        large=errors[(errors.region==region)&(errors.chosen==key)]
        paired=small.merge(large,on='test',validate='1:1')
        gains.append([region,count,chosen,extra,(paired.error_x-paired.error_y).mean()])
gain=pd.DataFrame(gains,columns='region start chosen added gain'.split())
gain.to_csv(out/'increments.csv',index=False)
print('GAIN');print(gain.groupby(['region','start']).gain.agg(['mean',lambda s:(s>0).mean()]).to_csv());print('ENDGAIN')
for name,table in [('PANELS',panels),('ERRORS',errors)]:
    print('BEGIN'+name);print(table.to_csv(index=False));print('END'+name)
