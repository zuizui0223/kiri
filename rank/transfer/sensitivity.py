import numpy as np,pandas as pd,json
from scipy.stats import spearmanr
s=pd.read_csv('external.csv',dtype={'STATION':str})
d=pd.read_csv('panel.csv.gz',dtype={'STATION':str})
key=['STATION','year']
p=json.load(open('ridge.json'))['flow9']
t=d.groupby(key)[p['cols']].mean()
t['unfiltered']=(np.exp(((t.values-p['mean'])/p['scale']).clip(-4,4)@p['beta']+p['bias'])*p['smear']-.001).clip(0,1)
s=s.join(t.unfiltered,on=key).join(d.groupby(key).mci.mean().rename('all_mci'),on=key)
d['mount']=(d.relief>=500)&((d.dem-d.z).abs()<=100)
s=s.join(d.groupby(key).mount.min(),on=key)
u=s.groupby(['STATION','region']).mean(numeric_only=True).reset_index()
rows=[]
for label,g in [('all',u),('mount',u[u.mount==1])]+[('omit_'+r,u[u.region!=r]) for r in u.region.unique()]:
 row=dict(scope=label,n=len(g))
 for m in ['mci','flow9','all_mci','unfiltered']:
    row[m]=spearmanr(g[m],g.observed).statistic
 rows.append(row)
print(pd.DataFrame(rows).round(3))
pd.DataFrame(rows).to_csv('sensitivity.csv',index=False)
print(s.known.sum())
from scipy.stats import rankdata
rng=np.random.default_rng(1218)
def rho(x):
 z=rankdata(x,axis=1)
 z-=z.mean(1,keepdims=True)
 z/=np.linalg.norm(z,axis=1,keepdims=True)
 return (z[:,:,:1]*z[:,:,1:]).sum(1)
res=[]
for label,g in [('all',u),('mount',u[u.mount==1])]:
 print(g.groupby('region').size())
 x=g[['observed','mci','flow9','met']].values
 ids=np.hstack([rng.choice(i,size=(4000,len(i))) for i in g.groupby('region').indices.values()])
 b=rho(x[ids])
 for name,v in [('gain',b[:,1]-b[:,0]),('over_met',b[:,1]-b[:,2])]:
    res.append([label,name,*np.quantile(v,[.025,.975])])
u['scaled']=np.nan
for reg in u.region.unique():
 a=u.region!=reg
 u.loc[~a,'scaled']=u.loc[~a,'flow9']*u.loc[a,'observed'].mean()/u.loc[a,'flow9'].mean()
print(res)
pd.DataFrame(res,columns=['scope','difference','lo','hi']).to_csv('intervals.csv',index=False)
print(u.scaled.mean(),(u.scaled-u.observed).abs().mean())
u[['STATION','region','mount','observed','mci','flow9','unfiltered','scaled']].to_csv('station.csv',index=False)
