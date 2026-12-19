from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr
out=Path('out');out.mkdir(exist_ok=True)
r=pd.read_csv('results/thermal_sites.csv',dtype={'key':str})
r=r[r.period=='all'].set_index('key').sort_index()
assert len(r)==27 and r.area.nunique()==4
def inputs():
 if Path('results/cv_inputs.csv').exists():
  return pd.read_csv('results/cv_inputs.csv',dtype={'key':str})
 d=pd.read_csv('diag/event_diagnostics.csv.gz',dtype={'key':str})
 h=pd.read_csv('obs/annual.csv',dtype={'id':str})
 assert len(d)==1458
 frames=[]
 for tag in ['main','outside','humid',*sorted(h.year.unique())]:
  if isinstance(tag,str):
   y=r.humid if tag=='humid' else r.fog
   b=d[~d.year.isin([2023,2024])] if tag=='outside' else d
  else:
   y=h[h.year==tag].set_index('id').fog
   b=d[d.year!=tag]
  z=r[['base','area']].copy()
  z['y']=y
  z['period']=str(tag)
  g=b.groupby('key')
  z['dates']=g.usable.sum()
  z['mass']=m=g.weight.sum()
  z['delta']=z.base*g.eff.sum()/(5+m)
  z['neff']=(m**2/(b.weight**2).groupby(b.key).sum()).fillna(0)
  z['season']=(m**2/(4*(b.groupby(['key','season']).weight.sum()**2).groupby(level=0).sum())).fillna(0)
  z['vertical']=((b.weight*b.has*b.resolved).groupby(b.key).sum()/m).fillna(0)
  z=z[z.y.notna()&(z.dates>=10)]
  if tag=='main':
   assert np.allclose(z.base+z.delta,r.thermal,atol=1e-7)
  frames.append(z.reset_index())
 return pd.concat(frames,ignore_index=True)
a=inputs()
a.to_csv(out/'inputs.csv',index=False)
assert a[['vertical','season']].max().max()<1.00001
assert a.notna().all().all()
K=[np.inf,50,20,10,5,2,0]
def candidates(df,method):
 n=df.neff.to_numpy()
 if method in ('base','full','common'):
  pars={'base':[0],'full':[1],'common':np.linspace(0,1,21)}[method]
  return np.asarray(pars),np.tile(pars,(len(df),1))
 pars=np.array([5] if method=='fixed5' else K)
 f=n[:,None]/np.maximum(n[:,None]+pars,1e-12)
 if method in ['adaptive','fixed5','no_vertical']: f*=df.season.to_numpy()[:,None]
 if method in ['adaptive','fixed5','no_season']: f*=df.vertical.to_numpy()[:,None]
 return pars,f
rows=[];sites=[]
for tag,b in a.groupby('period'):
 b=b.reset_index(drop=True)
 groups={area:np.asarray(ix) for area,ix in b.groupby('area').indices.items() if len(ix)>=3}
 assert len(groups)==4
 y=b.y.to_numpy()*100
 for method in ['base','full','common','adaptive','ess','fixed5','no_season','no_vertical']:
  pars,W=candidates(b,method)
  P=(b.base.to_numpy()[:,None]+W*b.delta.to_numpy()[:,None])*100
  for area,ix in groups.items():
   train=[(P[j]-y[j,None]).std(axis=0) for reg,j in groups.items() if reg!=area]
   losses=np.mean(train,axis=0)
   k=np.flatnonzero(losses<=losses.min()+1e-12)[0]
   p=P[ix,k];v=y[ix]
   i,j=np.triu_indices(len(ix),1)
   win=(p[i]-p[j])*(v[i]-v[j])
   win=win[v[i]!=v[j]]
   rows.append([tag,area,method,len(ix),pars[k],losses[k],W[ix,k].mean(),(p-v).std(),spearmanr(p,v).statistic,((win>0)+.5*(win==0)).sum(),len(win)])
   if tag=='main':
    for l,pred in zip(ix,p):sites.append([area,b.key[l],method,W[l,k],y[l],pred])
s=pd.DataFrame(rows,columns='period area model n parameter training_rmse mean_lambda rmse rho correct pairs'.split())
s.to_csv(out/'folds.csv',index=False,float_format='%.8f')
pd.DataFrame(sites,columns='area key model lambda observed_pp predicted_pp'.split()).to_csv(out/'predictions.csv',index=False,float_format='%.8f')
u=s.groupby(['period','model']).agg(n=('n','sum'),rmse=('rmse','mean'),rho=('rho','mean'),correct=('correct','sum'),pairs=('pairs','sum'),mean_lambda=('mean_lambda','mean')).reset_index()
u.to_csv(out/'summary.csv',index=False,float_format='%.8f')

if Path('results/cv_summary.csv').exists():
 for file in ['summary','folds','predictions']:
  expected=pd.read_csv('results/cv_'+file+'.csv')
  actual=pd.read_csv(out/(file+'.csv'))
  pd.testing.assert_frame_equal(expected,actual,rtol=1e-7,atol=1e-7)
 print('Verified archived station predictions, folds and summaries')
