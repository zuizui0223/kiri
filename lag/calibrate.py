from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score
out=Path('cal_out');out.mkdir(exist_ok=True)
d=pd.read_csv('gh_sat/features.csv')
assert len(d)==1144 and not d.duplicated(['id','utc']).any()
d['y']=(d.vis<1).astype(int)
d['month']=pd.to_datetime(d.date).dt.month
d['day']=d.hour.between(6,17)
sites=[466910,467530,467650]
g=d[(d.year==2026)&d.id.isin(sites)&(d.rain==0)].copy()
assert len(g)==414 and g.y.sum()==21
base='z hour era0 era250 era500 era1000 below RH LCL RH500 lapse lapse1 wide wnear whigh top local near high gap'.split()
extra='deficit skinGap approach soil evap inflow speed250 liftMargin liftContact'.split()
original=pd.read_csv('gh_sat/predictions.csv').query("mode=='transfer'").set_index(['id','utc'])
scores={}
for site in sites:
 tr=d[(d.year==2025)&(d.id!=site)]
 for name,C in [('reference',base),('withoutR',base+extra)]:
  fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(tr[C],tr.y)
  scores[site,name]=pd.Series(fit.decision_function(g[C]),index=g.index)
  sub=g[g.id==site]
  prev=original.loc[pd.MultiIndex.from_frame(sub[['id','utc']]),name].values
  assert np.allclose(expit(scores[site,name].loc[sub.index]),prev,atol=1e-6)
rng=np.random.default_rng(1812)
dates,ix=np.unique(g.date,return_inverse=True)
W=rng.multinomial(len(dates),np.ones(len(dates))/len(dates),3000)
rows=[];gain=[];pred=[];audit=[]
def shift(x,y):
 # Unit normal prior on log odds offset. No change in within-fold ordering.
 b=0.
 for _ in range(15):
  p=expit(x+b)
  b+=np.clip(((y-p).sum()-b)/(1+(p*(1-p)).sum()),-1,1)
 return b
def compare(label,h,keys):
 y=h.y.to_numpy()
 if len(h)==0:return
 sel=np.searchsorted(dates,h.date)
 den=W@np.bincount(sel,minlength=len(dates))
 losses={}
 for k in keys:
  p=h[k].values
  assert np.isfinite(p).all()
  err=(y-p)**2
  rows.append([label,k,len(h),sum(y),h.date.nunique(),y.mean(),p.mean(),p.mean()-y.mean(),err.mean(),roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,average_precision_score(y,p) if y.sum() else np.nan])
  with np.errstate(invalid='ignore'):losses[k]=W@np.bincount(sel,err,minlength=len(dates))/den
 for k,j in [('offset','raw'),('diel','raw'),('offset','refOffset'),('offset','climate'),('raw','reference')]:
  delta=losses[k]-losses[j]
  gain.append([label,k,j,np.mean((h[k]-h.y)**2-(h[j]-h.y)**2),*np.nanquantile(delta,[.025,.975])])
for scheme in ['otherMonths','past']:
 e=g[g.month>=(2 if scheme=='past' else 1)].copy()
 for (site,m),h in e.groupby(['id','month']):
  c=g[(g.id!=site)&((g.month<m) if scheme=='past' else (g.month!=m))]
  assert len(c) and site not in c.id.values and not set(h.date)&set(c.date)
  e.loc[h.index,'climate']=(c.y.sum()+.5)/(len(c)+1)
  for model,raw,adj in [('reference','reference','refOffset'),('withoutR','raw','offset')]:
   a=scores[site,model];b=shift(a.loc[c.index].values,c.y.values)
   e.loc[h.index,raw]=expit(a.loc[h.index])
   e.loc[h.index,adj]=expit(a.loc[h.index]+b)
   audit.append([scheme,site,m,model,len(c),c.y.sum(),b,len(h)])
   if model=='withoutR':
    for day,hh in h.groupby('day'):
     f=c[c.day==day]
     e.loc[hh.index,'diel']=expit(a.loc[hh.index]+shift(a.loc[f.index].values,f.y.values))
 keys=['reference','refOffset','raw','offset','diel','climate']
 pred.append(e[['id','date','utc','day','y']+keys].assign(scheme=scheme))
 for k,h in [('all',e),('day',e[e.day]),('night',e[~e.day]),*e.groupby('id')]:
  compare(scheme+'_'+str(k),h,keys)
 # Spatial differences on identical dry station-hours.
 common=e.groupby('utc').id.transform('nunique')==3
 for i,h in e[common].groupby('id'):compare(scheme+'_common_'+str(i),h,keys)
pd.concat(pred).to_csv(out/'predictions.csv',index=False)
pd.DataFrame(audit,columns='scheme excluded_site month model calibration_n calibration_cases shift test_n'.split()).to_csv(out/'folds.csv',index=False)
r=pd.DataFrame(rows,columns='panel model n cases days observed predicted bias brier auc ap'.split())
r.to_csv(out/'metrics.csv',index=False)
pd.DataFrame(gain,columns='panel model ref brier_delta lo hi'.split()).to_csv(out/'bounds.csv',index=False)
print(r[r.panel.str.endswith('_all')].round(5).to_string(index=False))
