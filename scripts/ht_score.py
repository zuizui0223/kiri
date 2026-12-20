import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
out=Path('out');out.mkdir(exist_ok=True)
d=pd.read_csv('pred/frozen.csv.gz',parse_dates=['utc'])
records=[]
for code in d.loc[d.reg=='JP','code'].unique():
 for year in [2012,2014]:
  a=pd.read_csv(f'obs/{int(code)}-{year}.csv',low_memory=False)
  a=a[(a.REPORT_TYPE=='FM-12')&a.DATE.str[11:16].isin(['00:00','06:00'])]
  vis=a.VIS.str.split(',')
  aw=a.AW1.str.split(',')
  m=pd.to_numeric(vis.str[0],errors='coerce')
  valid=m.lt(999999)&~vis.str[1].isin(['2','3','6','7'])
  ww=pd.to_numeric(aw.str[0],errors='coerce')
  fog=ww.between(30,35)&~aw.str[1].isin(['2','3','6','7'])
  records.append(pd.DataFrame(dict(code=code,utc=pd.to_datetime(a.DATE),
   fog=np.where(valid&(m<1000)&fog,1.,np.where(valid&(m>=1000)&~fog,0.,np.nan)),
   low=np.where(valid,(m<1000).astype(float),np.nan))))
tw=pd.read_csv('tw/obs.csv.gz',parse_dates=['local'])
tw['utc']=tw.local-pd.Timedelta(hours=8)
tw['code']=tw.station//10
ok=tw.vis.between(0,100)&tw.rh.between(0,100)
tw['low']=np.where(tw.vis.between(0,100),(tw.vis<1).astype(float),np.nan)
tw['humid']=np.where(ok,((tw.vis<1)&(tw.rh>=95)).astype(float),np.nan)
tw['dryhumid']=tw.humid.where(tw.rain.eq(0))
tw['humid90']=np.where(ok,((tw.vis<1)&(tw.rh>=90)).astype(float),np.nan)
records.append(tw[['utc','code','low','humid','dryhumid','humid90']])
q=d.merge(pd.concat(records),on=['code','utc'],how='left',validate='1:1')
q['year']=q.utc.dt.year
q["primary"]=q.fog.fillna(q.humid)
q.to_csv(out/'paired.csv.gz',index=False)
models=['MCI','weather','logOnly','ascAll','netAll']
def export(name,t):
 t.to_csv(out/(name+'.csv'),index=False)
 print('BEGIN'+name);print(t.to_csv(index=False,float_format='%.7g'));print('END'+name)
export('coverage',q.groupby(['reg','station','year']).agg(z=('z','first'),elev=('elev','first'),below=('below','mean'),n=('primary','count'),events=('primary','sum'),nv=('low','count'),low=('low','sum')).reset_index())
def rho(a,b):
 return spearmanr(a,b).statistic if a.nunique()>1 and b.nunique()>1 else np.nan
rows=[];metrics=[];checks=[]
for reg,t in q.groupby('reg'):
 for target in (['fog','low'] if reg=='JP' else ['humid','low','dryhumid','humid90']):
  for panel,sub in [('all',t),('upper',t[t.elev>=800]),('covered',t[t.station.isin(t.groupby(['year','station'])[target].count().unstack().min().loc[lambda x:x>=100].index)]),('subregion',t[t.station.isin(['Alishan','Yushan','SunMoonLake'] if reg=='TW' else ['Karuizawa','Suwa','Iida','Matsumoto'])])]:
   locs=sub.station.unique()
   if len(locs)<2:continue
   a=sub.dropna(subset=[target]).copy()
   a=a[a.groupby('utc').station.transform('size')==len(locs)]
   if a.empty:continue
   a['obs']=a[target]
   for yr,b in [(2012,a[a.year==2012]),(2014,a[a.year==2014]),(0,a)]:
    if b.empty:continue
    z=b.groupby('station')[['obs','mci',*models]].mean()*100
    for k,v in z.iterrows():rows.append([reg,target,panel,yr,k,b.utc.nunique(),*v])
    for k in ['mci']+models:
     err=abs(z[k]-z.obs)
     metrics.append([reg,target,panel,yr,len(z),b.utc.nunique(),int(b.obs.sum()),k,err.mean(),rho(z.obs,z[k]),rho(z.obs,z.mci),(err<abs(z.MCI-z.obs)).sum()])
    if yr==0 and panel in ['all','covered']:
     g=b.groupby([b.utc.dt.to_period('M'),b.station])[['obs','mci',*models]].sum().unstack()
     n=b[b.station==locs[0]].groupby(b.utc.dt.to_period('M')).size().values
     w=np.random.default_rng(72).multinomial(len(n),np.ones(len(n))/len(n),5000)
     def p(k):return 100*(w@g[k].values)/(w@n)[:,None]
     for ref in ['mci','MCI','logOnly','ascAll']:
      gain=(abs(p(ref)-p('obs'))-abs(p('netAll')-p('obs'))).mean(axis=1)
      ee=abs(z[ref]-z.obs)-abs(z.netAll-z.obs)
      omit=[ee.drop(k).mean() for k in z.index]
      from scipy.stats import rankdata
      def rc(k):
       x=rankdata(p(k),axis=1);x-=x.mean(axis=1,keepdims=True)
       return x/np.maximum(1.e-9,np.linalg.norm(x,axis=1,keepdims=True))
      rdelta=((rc('netAll')-rc(ref))*rc('obs')).sum(axis=1)
      good=np.ptp(p('obs'),axis=1)>0
      rci=np.percentile(rdelta[good],[2.5,97.5]) if good.any() else [np.nan,np.nan]
      checks.append([reg,target,panel,ref,ee.mean(),*np.percentile(gain,[2.5,97.5]),min(omit),max(omit),*rci])
export('sites',pd.DataFrame(rows,columns=['reg','target','sample','year','station','times','observed','raw',*models]))
export('scores',pd.DataFrame(metrics,columns='reg target sample year sites times events model mae rho raw_rho wins'.split()))
export('checks',pd.DataFrame(checks,columns='reg target panel reference mae_gain lo hi omit_min omit_max ranklo rankhi'.split()))
