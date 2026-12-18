from pathlib import Path
import pandas as pd,numpy as np
from scipy.special import expit,logit
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
out=Path('spatial_out');out.mkdir(exist_ok=True)
d=pd.read_csv('lag/spatial_input.csv',dtype={'STATION':str})
assert d.STATION.nunique()==54 and d.query("phase=='both'").n.sum()==9537
clim='z rh lcl speed night humid stable'.split()
ref=clim+['mci']
terrain='valley shelter broad relief uplift'.split()
models={'height':['z'],'climate':clim,'reference':ref,'terrain':ref+terrain,'combined':ref+terrain+['pool','moistRise','windRidge']}
for c in ['pool','moistRise','windRidge']:
 models['omit_'+c]=[x for x in models['combined'] if x!=c]
rows=[];metrics=[];intervals=[]
rng=np.random.default_rng(20261218)
def rho(x,y):
 return spearmanr(x,y).statistic if min(len(np.unique(x)),len(np.unique(y)))>1 else np.nan
for phase in ['both','day','night']:
 for run,lam in [('main',10),('weak',1),('strong',50),('trim',10),('sameYear',10)]:
  if phase!='both' and run!='main':continue
  a=d[d.phase==phase].copy()
  if run=='trim':a=a[a.STATION!='72613014755']
  a['obs']=a.cases/a.n
  for region in a.region.unique():
   tr=a[(a.region!=region)&(a.year==(2024 if run=='sameYear' else 2023))]
   g=a[(a.region==region)&(a.year==2024)].copy()
   assert not set(tr.STATION)&set(g.STATION)
   for k,C in models.items():
    y=logit((tr.cases+.5)/(tr.n+1))
    fit=make_pipeline(StandardScaler(),Ridge(alpha=lam)).fit(tr[C],y)
    g[k]=expit(fit.predict(g[C]))
   rows.append(g.assign(run=run))
r=pd.concat(rows,ignore_index=True)
r.to_csv(out/'predictions.csv',index=False)
for (phase,run),a in r.groupby(['phase','run']):
 for region,g in [('pooled',a),*a.groupby('region')]:
  for k in [*models,'mci']:
   e=100*(g[k]-g.obs)
   metrics.append([phase,run,region,k,len(g),g.cases.sum(),g.n.sum(),rho(g.obs,g[k]),e.abs().mean(),e.mean(),100*g.obs.mean(),100*g[k].mean()])
 # Resample stations within regions keeping predictions fixed.
 idx=np.hstack([rng.choice(x.index,(5000,len(x))) for _,x in a.groupby('region')])
 for k,j in [('combined','reference'),('terrain','reference'),('combined','terrain'),('reference','climate')]:
  diff=100*((r[k]-r.obs).abs()-(r[j]-r.obs).abs())
  intervals.append([phase,run,k,j,diff.loc[a.index].mean(),*np.quantile(diff.values[idx].mean(1),[.025,.975])])
m=pd.DataFrame(metrics,columns='phase run region model sites cases n rho mae_pp bias_pp obs_pct pred_pct'.split())
m.to_csv(out/'metrics.csv',index=False)
pd.DataFrame(intervals,columns='phase run model ref delta_mae_pp lo hi'.split()).to_csv(out/'bounds.csv',index=False)
repeat=[]
for phase,g in d.groupby('phase'):
 t=g.assign(rate=g.cases/g.n).pivot(index=['region','STATION'],columns='year',values='rate').dropna()
 for region,q in [('pooled',t),*t.groupby(level=0)]:
  repeat.append([phase,region,len(q),rho(q[2023],q[2024]),100*(q[2023]-q[2024]).abs().mean()])
pd.DataFrame(repeat,columns='phase region n rho mae_pp'.split()).to_csv(out/'repeat.csv',index=False)
print(m.query("phase=='both' and run=='main' and (region=='pooled' or model in ['reference','combined'])").round(4).to_string(index=False))
q=r.query("phase=='both' and run=='main'").copy()
q['gain']=100*((q.reference-q.obs).abs()-(q.combined-q.obs).abs())
q.sort_values('gain',ascending=False).to_csv(out/'influence.csv',index=False)
print(q.nlargest(3,'gain')[['STATION','cases','n','gain','obs','combined','omit_pool','omit_moistRise','omit_windRidge']].to_string(index=False))
diagnostics=[]
for label,a in [('all',q),('exceptPeak',q[q.STATION!='72613014755']),('west',q[q.region!='Appalachia'])]:
 for k in [*models,'mci']:
  e=100*(a[k]-a.obs).abs()
  diagnostics.append([label,k,len(a),e.mean(),e.median(),rho(a.obs,a[k]),(e<100*(a.reference-a.obs).abs()).sum()])
pd.DataFrame(diagnostics,columns='subset model sites mae_pp medae_pp rho better_than_reference'.split()).to_csv(out/'diagnostics.csv',index=False)
