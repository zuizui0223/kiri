"""Leave one station out across both years. Frequencies in input are percentages."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from pathlib import Path

out = Path('results/rank_calibration')
out.mkdir(exist_ok=True)
data = pd.read_csv('results/transfer_ht/sites.csv')
data = data[(data['sample']=='all') & data.year.isin([2012,2014]) &
            (((data.reg=='JP') & (data.target=='fog')) | ((data.reg=='TW') & (data.target=='humid')))].copy()
assert len(data)==24
data['observed']=100*np.rint(data.times*data.observed/100)/data.times
def logits(values):
    return logit(np.clip(values/100, 1e-6, 1-1e-6))
data['offset'] = logits(data.raw)
# Increment attributable to adding the four net-height/LCL terms to cumulative ascent.
data['local'] = logits(data.netAll)-logits(data.ascAll)
rows=[]
for transfer in ['station','region']:
 for group in data.station.unique() if transfer=='station' else data.reg.unique():
    hold = data.station.eq(group) if transfer=='station' else data.reg.eq(group)
    train = data[~hold]
    for local in [False,True]:
        # Gaussian region and station intercepts, fixed prior SD=1 log odds.
        stations = list(train.station.unique())
        regions = list(train.reg.unique())
        X = np.column_stack([np.ones(len(train)),train.local*local,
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
        for (region,year),panel in data.groupby(['reg','year']):
            panel=panel.sort_values('offset').copy()
            if not hold.loc[panel.index].any():continue
            intercept=fit.x[0]+(fit.x[2+regions.index(region)] if region in regions else 0.)
            base=panel.offset.to_numpy()
            # Keep each correction strictly inside the midpoints to adjacent MCI scores.
            gaps=np.diff(base)
            radius=.49*np.minimum(np.r_[np.inf,gaps],np.r_[gaps,np.inf])
            delta=np.clip(fit.x[1]*panel.local.to_numpy(),-radius,radius)
            pred=100*expit(intercept+base+delta)
            assert np.all(np.diff(pred)>=0)
            for pos,(_,r) in enumerate(panel.iterrows()):
                if not hold[r.name]:continue
                rows.append([transfer,local,r.reg,r.year,r.station,r.times,r.observed,r.raw,r.MCI,pred[pos],delta[pos]])
pred=pd.DataFrame(rows,columns='transfer local reg year station times observed raw MCI pred delta'.split())
pred.to_csv(out/'predictions.csv',index=False)
scores=[]
for (mode,local,reg),panel in pred.groupby(['transfer','local','reg']):
 pooled=panel.assign(**{c:panel[c]*panel.times for c in ['observed','raw','MCI','pred']}).groupby('station').sum(numeric_only=True)
 for c in ['observed','raw','MCI','pred']:pooled[c]/=pooled.times
 for year,g in [(0,pooled),*list(panel.groupby('year'))]:
    for c in ['raw','MCI','pred']:
        scores.append([mode,local,reg,year,c,len(g),abs(g[c]-g.observed).mean(),spearmanr(g[c].round(6),g.observed.round(6)).statistic])
scores=pd.DataFrame(scores,columns='transfer local reg year model stations mae rho'.split())
scores.to_csv(out/'scores.csv',index=False)
print('BEGIN');print(scores.to_csv(index=False));print('END')
print('BEGINP');print(pred.to_csv(index=False));print('ENDP')
