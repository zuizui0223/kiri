from pathlib import Path
import pandas as pd,numpy as np,io,base64,zlib
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
out=Path('moe_out');out.mkdir(exist_ok=True)
s=[Path('lag/moe_part%d.txt'%i).read_text().strip() for i in range(8)]
b=['']*sum(map(len,s))
for j,t in enumerate(s):b[j::8]=t
d=pd.read_csv(io.BytesIO(zlib.decompress(base64.b64decode(''.join(b)))),dtype={'STATION':str})
d['year']=d.slot.str[:4].astype(int)
assert len(d)==9537 and d.STATION.nunique()==54
peak='72613014755'
# Gate weights are fixed before fitting. No event labels or station IDs.
d['rise']=np.maximum(0,d.slope)*d.speed*np.exp(-d.lcl/250)
d['ridge']=expit(-d.v3/30)*np.tanh(d.rise/.1)
d['pool']=d.night*expit(d.v3/30)*expit((4-d.speed)/1.5)*expit(d.nd2/.0001)
d['cloud']=.08+d.mci.clip(0,1)
G=['ridge','pool','cloud']
d[G]=d[G].div(d[G].sum(axis=1),axis=0)
assert np.allclose(d[G].sum(axis=1),1)
d['windRidge']=-np.arcsinh(d.v3/50)*(d.speed>=7)*d.rh
for c in ['v1','v3','v10']:d[c]=np.arcsinh(d[c]/50)
C='z v1 v3 v10 relief night speed slope rh lcl nd2 mci sin cos rise windRidge ridge pool cloud'.split()
pred=[];audit=[]
for run,pen in [('main',.1),('trim',.1),('strong',.01),('weak',1),('clip',.1)]:
 a=d[d.STATION!=peak] if run=='trim' else d
 for region in a.region.unique():
  tr=a[(a.year==2023)&(a.region!=region)]
  te=a[(a.year==2024)&(a.region==region)].copy()
  assert not set(tr.STATION)&set(te.STATION)
  scale=StandardScaler()
  X=scale.fit_transform(tr[C]);Z=scale.transform(te[C])
  if run=='clip':Z=Z.clip(X.min(0),X.max(0))
  def predict(w):
   return LogisticRegression(C=pen,max_iter=1500,tol=1e-8).fit(X,tr.fog,sample_weight=w).predict_proba(Z)[:,1]
  te['single']=predict(np.ones(len(tr)))
  for k in G:
   w=tr[k].values
   audit.append([run,region,k,w.sum(),np.dot(w,tr.fog),te[k].mean()])
   te[k+'_p']=predict(w/w.mean())
  te['moe']=sum(te[k]*te[k+'_p'] for k in G)
  te['equal']=sum(te[k+'_p'] for k in G)/3
  pred.append(te.assign(run=run))
r=pd.concat(pred,ignore_index=True)
r.to_csv(out/'events.csv.gz',index=False)
pd.DataFrame(audit,columns='run region expert mass positive_mass mean_test_weight'.split()).to_csv(out/'experts.csv',index=False)
keys=['single','moe','equal','mci']
rows=[];bounds=[];sites=[];rng=np.random.default_rng(54)
for run,a in r.groupby('run'):
 for phase,h in [('both',a),('day',a[a.night==0]),('night',a[a.night==1])]:
  if run!='main' and phase!='both':continue
  q=h.groupby(['region','STATION'])[['fog']+keys].mean().reset_index()
  q['n']=h.groupby(['region','STATION']).size().values
  sites.append(q.assign(run=run,phase=phase))
  for region,g in [('all',q),*q.groupby('region')]:
   v=h[h.STATION.isin(g.STATION)]
   for k in keys:
    err=100*(g[k]-g.fog)
    ok=v.fog.nunique()==2
    rows.append([run,phase,region,k,len(g),len(v),v.fog.sum(),err.abs().mean(),err.abs().median(),err.mean(),spearmanr(g.fog,g[k]).statistic,roc_auc_score(v.fog,v[k]) if ok else np.nan,average_precision_score(v.fog,v[k]) if ok else np.nan,((v.fog-v[k])**2).mean()])
  for subset,t in [('all',q),('exceptPeak',q[q.STATION!=peak])]:
   idx=np.hstack([rng.choice(g.index,(5000,len(g))) for _,g in t.groupby('region')])
   for ref in ['single','equal']:
    x=100*((q.moe-q.fog).abs()-(q[ref]-q.fog).abs())
    bounds.append([run,phase,subset,ref,len(t),sum(x[t.index]<0),x[t.index].mean(),*np.quantile(x.values[idx].mean(1),[.025,.975])])
m=pd.DataFrame(rows,columns='run phase region model sites n cases mae median bias rho auc ap brier'.split())
m.to_csv(out/'metrics.csv',index=False)
pd.concat(sites).to_csv(out/'sites.csv',index=False)
pd.DataFrame(bounds,columns='run phase subset reference n improved delta_mae lo hi'.split()).to_csv(out/'bounds.csv',index=False)
print(m.query("region=='all' and model in ['single','moe']").round(4).to_string(index=False))
