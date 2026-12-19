from gate import *
files=glob.glob('era/*/prof*.npz')
assert len(files)==15
db={}
for f in files:
 with np.load(f) as p:
  cols={int(y*1440+x):i for i,(y,x) in enumerate(p['col'])}
  for t,v in zip(p['t'],p['val'],strict=True):db[pd.Timestamp(t)]=(v,cols)
d=pd.read_csv('in/index.csv',dtype={'key':str},parse_dates=['utc'])
r=pd.read_csv('in/sites.csv',dtype={'key':str}).set_index('key')
assert set(d.utc)==set(db)
logs=pd.concat([pd.read_csv(f) for f in glob.glob('tiles/*/log*.csv')]).set_index('i')
assert sorted(logs.index)==list(d.index)
d['flag']=logs.flag
print('counts',d.flag.value_counts().to_dict(),len(db))
d['year']=d.utc.dt.year
d['month']=d.utc.dt.month
for key,a in d.groupby('key'):
 site=r.loc[[key]]
 for j,utc in zip(a.index,a.utc):
  v,cols=db[utc]
  cf,up,den=contact(v[:2],cols,site)
  temp=contact(v[[0,2]],cols,site)[0][0]
  d.loc[j,['contact','upper','resolved','temp']]=[cf[0],up[0],den[0],temp]
d['w']=d.contact.clip(0,1).fillna(0)*(1-d.upper.clip(0,1))
def contrast(x,n):
 a=np.where(n>=5,x.sum((1,2))/np.maximum(n,1),np.nan)
 return a[0]-np.nanmean(a[1:])
for f in glob.glob('tiles/*/tiles*.npz'):
 with np.load(f) as arr:
  for j in arr.files:
   i=int(j)
   q,t=arr[j]
   n=(q>=0).sum((1,2))
   b=(q==1)
   assert np.isfinite(t[b]).all()
   ref=d.loc[i,'temp']
   dt=np.nan_to_num(ref-t,nan=0)
   d.loc[i,'optical']=contrast(b,n)
   if b.any():
    d.loc[i,'tb']=np.nanmean(t)
    d.loc[i,'ncloud']=b.sum()
   for name,offset,scale in [('thermal',5,8),('tight',3,5),('wide',8,12)]:
    attenuation=np.exp(-.5*(np.maximum(0,dt-offset)/scale)**2)
    d.loc[i,name]=contrast(b*attenuation,n)
    if name=='thermal':
     d.loc[i,'share']=np.mean(attenuation[b]) if b.any() else 1.
d['uniform']=d.optical*d.share
assert (d.thermal.notna()==d.flag.eq('ok')).all()
assert d.loc[d.w>0,'temp'].between(190,340).all()
d.drop(columns=['href','trad','mtl']).to_csv('out/events.csv.gz',index=False)
print('cloudy',d.tb.count(),d.tb.quantile([.05,.5,.95]).values,'used',sum((d.w>0)&d.thermal.notna()),'changed',sum((d.w>0)&((d.thermal-d.optical).abs()>1e-6)))
import pandas as pd,numpy as np
from scipy.stats import spearmanr
def summarize(a,y,k):
 p=a[k].to_numpy()*100
 v=a[y].to_numpy()*100
 rmse=(p-v).std()
 rho=spearmanr(v,p).statistic if v.std()>0 and p.std()>0 else np.nan
 i,j=np.triu_indices(len(p),1)
 take=v[i]!=v[j]
 win=np.sign((v[i]-v[j])*(p[i]-p[j]))*.5+.5
 X,Y=np.radians(a.x.to_numpy()),np.radians(a.y.to_numpy())
 km=12742*np.arcsin(np.sqrt(np.sin((Y[i]-Y[j])/2)**2+np.cos(Y[i])*np.cos(Y[j])*np.sin((X[i]-X[j])/2)**2))
 local=take&(km<=125)
 return [rmse,rho,win[take].sum(),take.sum(),win[local].sum(),local.sum()]
def report(r,d):
 rows=[];sites=[]
 for label,subset in [('all',d),('outside',d[~d.year.isin([2023,2024])]),('early',d[d.year<=2021]),('late',d[d.year>2021])]:
  a=r.copy()
  b=subset[subset.flag=='ok'].copy()
  g=b.groupby('key')
  a['dates']=g.size()
  a['mass']=g.w.sum()
  a['cloudy']=g.tb.count()
  a['base']=a.cif_day
  for k in ['optical','thermal','tight','wide','uniform']:
   a[k]=a.base*(1+(b[k]*b.w).groupby(b.key).sum()/(5+a.mass))
  a=a[a.dates>=10].copy()
  a=a[a.groupby('area').base.transform('size')>=3]
  sites.append(a.assign(period=label))
  for y in ['fog','humid','low']:
   for name,f in a.groupby('area'):
    for k in ['base','optical','thermal','tight','wide','uniform']:
     rows.append([label,y,name,k,len(f),*summarize(f,y,k)])
 out=pd.DataFrame(rows,columns='period target area model n rmse rho correct pairs near_correct near_pairs'.split())
 out.to_csv('out/metrics.csv',index=False,float_format='%.7f')
 pd.concat(sites).to_csv('out/sites.csv',float_format='%.8f')
 z=out.groupby(['period','target','model']).agg(n=('n','sum'),areas=('area','size'),rmse=('rmse','mean'),rho=('rho','mean'),correct=('correct','sum'),pairs=('pairs','sum'),near=('near_correct','sum'),total=('near_pairs','sum')).reset_index()
 z.to_csv('out/summary.csv',index=False,float_format='%.7f')
 for k in ['base','optical']:
  for v in ['rmse','rho']:
   f=out[(out.period=='all')&(out.target=='fog')].pivot(index='area',columns='model',values=v)
   x=(f.thermal-f[k]).dropna().values
   signs=2*((np.arange(2**len(x))[:,None]>>np.arange(len(x)))&1)-1
   print('regions',k,v,x.mean(),(abs(signs@x)>=abs(x.sum())-1e-10).mean(),[round(float(np.delete(x,i).mean()),5) for i in range(len(x))])
report(r,d)

obs=pd.read_csv('annual/annual.csv',dtype={'key':str})
yearly=[]
for year,f in obs.groupby('year'):
 a=r[['area','cif_day','x','y']].join(f.set_index('key')[['fog','humid']],how='inner')
 b=d[(d.year!=year)&(d.flag=='ok')]
 a['base']=a.cif_day
 for k in ['optical','thermal']:
  a[k]=a.base*(1+(b[k]*b.w).groupby(b.key).sum()/(5+b.groupby('key').w.sum()))
 a=a[b.groupby('key').size().reindex(a.index,fill_value=0)>=10]
 for area,u in a.groupby('area'):
  if len(u)<3:continue
  for target in ['fog','humid']:
   for k in ['base','optical','thermal']:
    yearly.append([year,area,len(u),target,k,*summarize(u,target,k)])
yr=pd.DataFrame(yearly,columns='year area n target model rmse rho correct pairs near_correct near_pairs'.split())
yr.to_csv('out/byyear.csv',index=False,float_format='%.7f')
print('annual',yr[yr.target=='fog'].groupby(['year','model'])[['rmse','rho']].mean().round(4).to_string())
