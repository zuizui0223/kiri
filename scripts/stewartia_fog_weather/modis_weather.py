from modis_residual import *
from international import R,S,target
from stations import mesh
from buffer_net import km
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
P=load('eu_projection');V=load('satellite')
keys=[mesh(*R[s][:2]) for s in S]
a=np.array([V[k] for k in keys])
x=np.array([P[k][:3] for k in keys])
labels=['eu','relief','height','raw','sat_resid','thin','thick','day','night','Terra','Aqua','coverage']
Z=np.c_[x,a[:,0],a[:,8:]]
train=[load(f'y{y}') for y in [2012,2016,2019]]
n,k,_=np.stack([sum(t[s].sum(0) for t in train) for s in S]).T
y=np.log((k+.5)/(n+1))
preds=[]
for i,s in enumerate(S):
    tr=np.array([km(s,j)>150 for j in S])
    test=[]
    base=np.c_[x[:,2],x[:,2]**2,np.log(x[:,1]),np.log(x[:,0])]
    for b in [base,np.c_[base,a[:,8]],np.c_[base,a[:,15],a[:,8]]]:
        model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(b[tr],y[tr])
        test.append(np.exp(model.predict(b[i:i+1])[0]))
    preds.append(test)
preds=np.array(preds)
years=[2018,2020,2021,2022]
obs=[]
for sy in years:
    d=load('y'+str(sy));obs.append([d[s][:,1].sum()/d[s][:,0].sum() if s in d else np.nan for s in S])
obs=np.array(obs)
with open('modis_weather.csv','w') as f:
 w=csv.writer(f);w.writerow('period subset n predictor rho mae_pp'.split())
 for sy,o in zip(['mean',*years],[np.nanmean(obs,0),*obs]):
    for name,mask in [('all',np.ones(len(S),bool)),('high',np.isin(S,target))]:
        h=mask&np.isfinite(o)
        for j,label in enumerate(labels):
            if sy!='mean' and label!='sat_resid':continue
            w.writerow([sy,name,h.sum(),label,spearmanr(o[h],Z[h,j]).statistic,''])
        for j,label in enumerate(['base','plus_sat','plus_coverage_sat']):
            w.writerow([sy,name,h.sum(),label,spearmanr(o[h],preds[h,j]).statistic,100*abs(o[h]-preds[h,j]).mean()])
