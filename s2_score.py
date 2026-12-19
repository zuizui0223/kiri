import pandas as pd,numpy as np,os,glob
from scipy.stats import spearmanr
from scipy.special import expit
os.makedirs('out',exist_ok=True)
sites=pd.read_csv('in/sites.csv',dtype={'key':str}).set_index('key')
if not os.path.exists('results/dense_sites.csv'):
 rows=[]
 events=[]
 for file in sorted(glob.glob('raw/**/*.npz',recursive=True)):
  key=os.path.basename(file)[:-4]
  s=sites.loc[key]
  with np.load(file) as p:
   z=p['dem'].astype(float)
   h=z[150,150]
   med=np.median(z)
   data=[]
   for date in sorted(k for k in p.files if k.startswith('20')):
    q=p[date]
    valid=np.isin(q,[4,5,6,8,9])
    cloud=np.isin(q,[8,9])
    if valid.mean()<.6:continue
    # 5x5 cells = 100 m. Retain direct clear/cloud adjacencies on the 20 m mask.
    cuts=[]
    blocks=[]
    for axis in [0,1]:
     i,j=np.where((np.diff(cloud.astype(int),axis=axis)!=0)&(np.diff(valid.astype(int),axis=axis)==0))
     a,b=i+(axis==0),j+(axis==1)
     f=(z[a,b]-z[i,j])*(cloud[a,b].astype(int)-cloud[i,j].astype(int))
     keep=f>1
     cuts.extend(((z[i,j]+z[a,b])/2)[keep])
     blocks.extend(((i//5)*100+j//5)[keep])
    level=np.nan
    if len(set(blocks))>=10:
     level=pd.Series(cuts).groupby(blocks).median().median()
    # fallback to fixed relative height for obscured or unidentifiable margins
    w=cloud.sum()/valid.sum()
    base=med if not np.isfinite(level) else level
    contrast=lambda v:expit((h-v)/150)-expit((z-v)/150).mean()
    data.append([date,w,level,contrast(base),w*contrast(base),w*contrast(med)])
    events.append([key]+data[-1])
   a=pd.DataFrame(data,columns=['date','cover','height','edge','weighted','static'])
   if a.empty:continue
   rows.append([key,h,float(p['original']),len(a),a.date.str[:7].nunique(),a.height.count(),med,contrast(med),a.edge.mean(),a.weighted.mean(),a.static.mean(),a.cover.mean()])
 d=sites.join(pd.DataFrame(rows,columns='key h original dates months edges median relative edge weighted static cover'.split()).set_index('key'))
 d.to_csv('out/sites.csv')
 pd.DataFrame(events,columns='key date cover height edge weighted static'.split()).to_csv('out/events.csv',index=False)
else:
 d=pd.read_csv('results/dense_sites.csv',dtype={'key':str}).set_index('key')
print('SITES')
print(d.to_csv())
print('END-SITES')
us=d.source.eq('OurAirports')
for k in [us,~us]:
 t=d[k]
 print('AUDIT',len(t),t.source.value_counts().to_dict(),(t.original-t.z).abs().median(),(t.h-t.z).abs().median(),t.edges.sum(),t.dates.sum())
print('ERR',d.assign(err=abs(d.z-d.h)).groupby('area').agg({'err':['median','max'],'months':'median','edges':'median'}))
records=[]
for limit in [100,50,150]:
 a=d[(d.source!='ISD')&(abs(d.h-d.z)<=limit)&(d.months>=8)&(d.dates>=12)].copy()
 a=a[a.groupby('area').z.transform('size')>=3]
 a['alt']=a.z/1000
 for area,g in a.groupby('area'):
  external=g.source.iloc[0]=='OurAirports'
  train=a[(a.area!=area)&(a.source!='OurAirports')]
  if train.area.nunique()<2:continue
  for model,cols in [('relative_only',['relative']),('with_boundary',['relative','edge']),('rel',['alt','relative']),('edge',['alt','edge']),('plus',['alt','relative','edge']),('static',['alt','relative','static']),('dynamic',['alt','relative','weighted'])]:
   def center(b):
    x=b[cols+['fog']]
    return (x-x.groupby(b.area).transform('mean')).values
   X=center(train)
   B=center(g)
   # Fixed ridge, centered within ranges. No test outcomes in fitting.
   scale=np.maximum(X[:,:-1].std(0),1e-6)
   x=X[:,:-1]/scale
   coef=np.linalg.solve(x.T@x+np.eye(len(cols)),x.T@X[:,-1])
   pred=B[:,:-1]/scale@coef
   y=B[:,-1]
   i,j=np.triu_indices(len(y),1)
   v=(pred[i]-pred[j])*(y[i]-y[j])
   ok=y[i]!=y[j]
   records.append([limit,'US' if external else 'EU',area,len(g),model,100*np.std(pred-y),spearmanr(y,pred).statistic,np.sum(v>0)+.5*np.sum((v==0)&ok),ok.sum()])
r=pd.DataFrame(records,columns='limit panel area n model rmse rho wins pairs'.split())
print('METRICS')
print(r.to_csv(index=False,float_format='%.7f'))
print('END-METRICS')
print(r.groupby(['limit','panel','model']).agg({'area':'size','n':'sum','rmse':'mean','rho':'mean','wins':'sum','pairs':'sum'}).to_string())
r.to_csv('out/scores.csv',index=False)
assert (r.panel=='US').any()
