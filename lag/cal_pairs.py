from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score
out=Path('paircal_out');out.mkdir(exist_ok=True)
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
from itertools import combinations
rng=np.random.default_rng(188)
rows=[];pred=[]
for left,right in combinations(sites,2):
 a=g[g.id==left].set_index('utc');b=g[g.id==right].set_index('utc')
 ix=a.index.intersection(b.index)
 a=a.loc[ix];b=b.loc[ix]
 y=(a.y-b.y).values
 dates,j=np.unique(a.date,return_inverse=True);n=len(dates)
 w=rng.multinomial(n,np.ones(n)/n,3000)[:,j]
 for mode in ['excluded','shared']:
  tr=d[(d.year==2025)&(~d.id.isin([left,right]) if mode=='excluded' else True)]
  for name,C in [('reference',base),('withoutR',base+extra)]:
   fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(tr[C],tr.y)
   p,q=[fit.predict_proba(f[C])[:,1] for f in [a,b]]
   score=np.where(y!=0,.5+.5*np.sign(y*(p-q)),0)
   with np.errstate(invalid='ignore'):v=(w@score)/(w@(y!=0))
   rows.append([left,right,mode,name,len(tr),len(ix),n,a.y.mean(),b.y.mean(),p.mean(),q.mean(),(y!=0).sum(),score.sum(),score.sum()/(y!=0).sum(),*np.nanquantile(v,[.025,.975])])
   pred.append(pd.DataFrame(dict(left=left,right=right,mode=mode,model=name,utc=ix,date=a.date.values,y1=a.y.values,y2=b.y.values,p1=p,p2=q)))
r=pd.DataFrame(rows,columns='left right mode model train n days obs1 obs2 pred1 pred2 discordant wins acc lo hi'.split())
r.to_csv(out/'pairs.csv',index=False);print(r.round(3).to_string(index=False))
pd.concat(pred).to_csv(out/'pair_predictions.csv',index=False)
h=pd.concat(pred)
h=h[h.y1!=h.y2].copy()
h['score']=.5+.5*np.sign((h.y1-h.y2)*(h.p1-h.p2))
outrows=[]
for mode,t in h.groupby('mode'):
 s=t.pivot_table(index=['date','utc','left','right'],columns='model',values='score')
 dates,j=np.unique(s.index.get_level_values('date'),return_inverse=True)
 n=len(dates);w=rng.multinomial(n,np.ones(n)/n,5000)[:,j]
 for key,x in [('reference',s.reference),('withoutR',s.withoutR),('delta',s.withoutR-s.reference)]:
  vals=(w@x.values)/w.sum(1)
  outrows.append([mode,key,n,t.utc.nunique(),len(x),x.sum(),x.mean(),*np.quantile(vals,[.025,.975])])
u=pd.DataFrame(outrows,columns='mode model days times pairs wins mean lo hi'.split())
print(u);u.to_csv(out/'aggregate.csv',index=False)
