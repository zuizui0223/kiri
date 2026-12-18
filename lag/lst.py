from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score
o=Path('lst_results');o.mkdir(exist_ok=True)
d=pd.read_csv('results/heights.csv.gz')
s=pd.read_csv('lag/slope.csv').merge(pd.read_csv('lag/coords.csv'),on='pixel',validate='m:1')
e=pd.read_csv('lag/env.csv').drop(columns=['lon','lat']).merge(pd.read_csv('lag/wind.csv').rename(columns={'id':'site'}),on=['site','utc'])
met={}
for path in sorted(Path('surface').glob('*.npz')):
 p=np.load(path);met.update(zip(p['times'],p['v']))
assert len(met)==347
rows=[]
for k in ['a','b']:
 q=d[['site','utc',k,'date']].rename(columns={k:'pixel'}).copy()
 for m in range(0,60,10):
  q['h'+str(m)]=np.where(d.forward==(k=='a'),d['u'+str(m)],d['d'+str(m)])
 rows.append(q)
q=pd.concat(rows,ignore_index=True).drop_duplicates()
assert not q.duplicated(['site','pixel','utc']).any()
q=q.merge(s,on=['site','pixel'],validate='m:1').merge(e,on=['site','utc'],validate='m:1')
for t,g in q.groupby('utc'):
 x=g.lon.values*4-480;y=(90-g.lat.values)*4-258
 i=x.astype(int);j=y.astype(int);a=x-i;b=y-j
 assert i.min()>=0 and j.min()>=0 and i.max()<9 and j.max()<12
 v=met[t]
 q.loc[g.index,['skin','air','dew','sw','beam','evap']]=((1-a)*(1-b)*v[:,j,i]+a*(1-b)*v[:,j,i+1]+(1-a)*b*v[:,j+1,i]+a*b*v[:,j+1,i+1]).T
q[['sw','beam']]=q[['sw','beam']].clip(lower=0)
q['beam']=np.minimum(q.beam,q.sw);q['evap']*=-3600
q['delta']=q.skin-q.air;q['deficit']=q.air-q.dew
q[['skin','air','dew','sw','beam','evap','delta','deficit']].describe().to_csv(o/'ranges.csv')
def sun(g,t):
 j=2*np.pi/365*(t.dt.dayofyear-1+(t.dt.hour-12)/24)
 eq=229.18*(.000075+.001868*np.cos(j)-.032077*np.sin(j)-.014615*np.cos(2*j)-.040849*np.sin(2*j))
 dec=.006918-.399912*np.cos(j)+.070257*np.sin(j)-.006758*np.cos(2*j)+.000907*np.sin(2*j)-.002697*np.cos(3*j)+.00148*np.sin(3*j)
 h=np.deg2rad(15*(t.dt.hour+t.dt.minute/60-12)+eq/4+g.lon);p=np.deg2rad(g.lat)
 east=-np.cos(dec)*np.sin(h);north=np.cos(p)*np.sin(dec)-np.sin(p)*np.cos(dec)*np.cos(h)
 up=np.sin(p)*np.sin(dec)+np.cos(p)*np.cos(dec)*np.cos(h)
 norm=np.sqrt(1+g.sx*g.sx+g.sy*g.sy)
 return up,np.where(up>0,np.maximum(0,up-east*g.sx-north*g.sy)/norm,0)
t=pd.to_datetime(q.utc)
up,inc=sun(q,t-pd.Timedelta(minutes=30))
q['slopeSun']=q.beam*np.clip(inc/np.maximum(.1,up),0,4)+(q.sw-q.beam)*(.5+.5/np.sqrt(1+q.sx**2+q.sy**2))
q['excess']=q.slopeSun-q.sw
q['flow']=q.u250*q.sx+q.v250*q.sy
q['speed']=np.hypot(q.u250,q.v250)
q['season1']=np.sin(t.dt.dayofyear*2*np.pi/365);q['season2']=np.cos(t.dt.dayofyear*2*np.pi/365)
q['north']=(q.site==466910).astype(int);q['lake']=(q.site==467650).astype(int)
q['warmMoist']=q.delta*q.evap;q['radMoist']=q.sw*q.evap;q['slopeMoist']=q.excess*q.evap
import json,base64,zlib
a=json.loads(Path('lag/modis.json').read_text())
starts=pd.to_datetime(a['dates'],format='A%Y%j')
V=np.frombuffer(zlib.decompress(base64.b64decode(a['values'])),'<i2').reshape(len(starts),len(a['pixels']),2)*.02
proc=np.array(a['proc'])
assert (proc>0).all()
av=['DayCoverage','NightCoverage','DayMissing','NightMissing']
temps=['DayResidual','NightResidual']
audit=[]
for i,site in enumerate(a['sites']):
 ids=s[s.site==site].sort_values('pixel')
 cols=[a['pixels'].index(p) for p in ids.pixel]
 X=np.column_stack([np.ones(len(ids)),ids.z])
 for j,band in enumerate(['Day','Night']):
  done=pd.to_datetime(proc[:,i,j].astype(str),format='%Y%j')
  residual=np.full((len(starts),len(cols)),np.nan)
  for l,y in enumerate(V[:,cols,j]):
   ok=y>0
   if ok.sum()>=4:
    residual[l,ok]=y[ok]-X[ok]@np.linalg.lstsq(X[ok],y[ok],rcond=None)[0]
  for date,g in q[q.site==site].groupby('date'):
   dt=pd.Timestamp(date)
   past=(starts+pd.Timedelta(days=8)<dt)&(done<dt-pd.Timedelta(days=1))&(starts>=dt-pd.Timedelta(days=48))
   assert past.any(),(site,date)
   z=residual[past];n=np.isfinite(z).sum(axis=0)
   v=np.nansum(z,axis=0)/np.maximum(1,n)
   for key,x in [('Coverage',n/len(z)),('Missing',(n==0).astype(int)),('Residual',v)]:
    q.loc[g.index,band+key]=g.pixel.map(dict(zip(ids.pixel,x)))
   audit.append([site,date,band,len(z),starts[past].max(),done[past].max(),len(n),sum(n>0),np.std(v)])
pd.DataFrame(audit,columns='site date band composites last_start last_proc pixels observed sd'.split()).to_csv(o/'audit.csv',index=False)
assert q[av+temps].notna().all().all()
df=[]
for m in range(0,50,10):
 g=q.copy();g['min0']=m;g['cth']=g['h'+str(m)];g['next_h']=g['h'+str(m+10)]
 g['elev'],g['potential']=sun(g,t+pd.Timedelta(minutes=m))
 g['hr']=(t.dt.hour+8)%24+m/60
 g['clock1']=np.sin(g.hr*np.pi/12);g['clock2']=np.cos(g.hr*np.pi/12)
 df.append(g)
f=pd.concat(df,ignore_index=True).dropna(subset=['cth','next_h'])
f['year']=f.date.str[:4].astype(int);f['start']=f.cth.between(0,3000);f['target']=f.next_h.between(0,3000).astype(int)
f['valid']=f.cth.ge(0).astype(int);f['height']=np.maximum(0,f.cth)
base='north lake z sx sy flow u250 v250 speed RH LCL peak_dT lower_dT elev clock1 clock2 season1 season2 valid height'.split()
rad=['sw','beam'];heat=['skin','delta'];wet=['evap','dew','deficit']
flat=base+rad+heat+wet+['warmMoist','radMoist']
full=flat+['potential','excess','slopeMoist']
models={'base':base,'prior':full,'coverage':full+av,'integrated':full+av+temps,
        'dayOnly':full+av+temps[:1],'nightOnly':full+av+temps[1:],
        'baseCov':base+av,'baseLST':base+av+temps}
rng=np.random.default_rng(1801)
stats=[];intervals=[];pairs=[];pred=[]
def boot(g,y,probs):
 dates,j=np.unique(g.date,return_inverse=True);n=len(dates);w=rng.multinomial(n,np.ones(n)/n,2000).astype(float)
 def one(k):
  p=probs[k].values;order=np.argsort(p);a=y[order];idx=j[order]
  brier=w@np.bincount(j,(p-y)**2)/(w@np.bincount(j))
  # grouped ranks including ties, accumulated by day
  ranks=np.unique(p[order],return_inverse=True)[1]
  pos=np.zeros((n,n))
  for day in range(n):
   neg=np.bincount(ranks,weights=(idx==day)*(1-a))
   wins=(neg.cumsum()-.5*neg)[ranks]
   pos[:,day]=np.bincount(idx,weights=a*wins,minlength=n)
  counts=np.bincount(idx,weights=1-a)
  with np.errstate(invalid='ignore',divide='ignore'):
   auc=((w@pos)*w).sum(1)/((w@np.bincount(j,y))*(w@counts))
  return auc,brier
 u,v=one('integrated')
 for k in models:
  if k=='integrated':continue
  x,yb=one(k);intervals.append([task,panel,k,*np.nanquantile(u-x,[.025,.975]),*np.nanquantile(v-yb,[.025,.975])])
for task,start in [('onset',False),('persist',True)]:
 tr=f[(f.year==2025)&(f.start==start)];ev=f[(f.year==2026)&(f.start==start)].copy()
 for k,C in models.items():
  fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,tol=1e-7)).fit(tr[C],tr.target)
  ev[k]=fit.predict_proba(ev[C])[:,1]
 keys=['site','utc','min0']
 P=ev[keys+['pixel','date','target','elev']+list(models)].copy()
 pred.append(P.assign(task=task))
 for panel,g in [('all',ev),('day',ev[ev.elev>0]),('night',ev[ev.elev<=0]),('dry',ev[ev.rain==0]),('aliDay',ev[(ev.site==467530)&(ev.elev>0)]),('observed',ev[(ev.DayMissing+ev.NightMissing)==0]),('common',ev[ev.hr.astype(int).isin([8,11,14,17])]),*ev.groupby('site')]:
  if g.target.nunique()<2:continue
  Y=g.target.values
  for k in models:
   v=g[k].values;stats.append([task,panel,k,len(tr),len(g),g.date.nunique(),Y.sum(),Y.mean(),v.mean(),roc_auc_score(Y,v),average_precision_score(Y,v),np.mean((v-Y)**2)])
  if panel in ['all','day','aliDay','night','common']:boot(g,Y,g)
 a=d[['site','utc','a','b']].merge(P,left_on=['site','utc','a'],right_on=['site','utc','pixel'])
 a=a.merge(P,left_on=keys+['b'],right_on=keys+['pixel'],suffixes=('_a','_b'))
 a=a[a.target_a!=a.target_b]
 for panel,g in [('all',a),('day',a[a.elev_a>0]),('aliDay',a[(a.site==467530)&(a.elev_a>0)]),*a.groupby('site')]:
  if not len(g):continue
  dates,j=np.unique(g.date_a,return_inverse=True);n=len(dates);w=rng.multinomial(n,np.ones(n)/n,2000)
  def acc(k):return .5+.5*np.sign((g.target_a-g.target_b)*(g[k+'_a']-g[k+'_b']))
  for k in models:
   h=acc(k);v=w@np.bincount(j,acc('integrated')-h)/(w@np.bincount(j))
   pairs.append([task,panel,k,len(g),n,h.mean(),*np.quantile(v,[.025,.975])])
pd.concat(pred).to_csv(o/'predictions.csv.gz',index=False)
r=pd.DataFrame(stats,columns='task panel model train n days events rate predicted auc ap brier'.split())
r.to_csv(o/'metrics.csv',index=False);print(r[r.panel=='all'].round(5).to_string(index=False))
pd.DataFrame(intervals,columns='task panel reference auc_lo auc_hi brier_lo brier_hi'.split()).to_csv(o/'intervals.csv',index=False)
pd.DataFrame(pairs,columns='task panel model n days accuracy gain_lo gain_hi'.split()).to_csv(o/'pairs.csv',index=False)

stats=[];intervals=[]
keep=['base','prior','coverage','integrated']
models={k:models[k] for k in keep}

for task,start in [('onset',False),('persist',True)]:
 a=f[f.start==start].copy()
 month=pd.to_datetime(a.date).dt.month
 ev=a[a.year==2026].copy()
 for m in range(1,9):
  tr=a[month!=m];te=ev.index.intersection(a.index[month==m])
  assert not set(a.loc[te,'date']).intersection(tr.date)
  for k in keep:
   C=models[k]
   fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,tol=1e-7)).fit(tr[C],tr.target)
   ev.loc[te,k]=fit.predict_proba(ev.loc[te,C])[:,1]
 assert ev[keep].notna().all().all()
 for panel,g in [('all',ev),('day',ev[ev.elev>0]),('night',ev[ev.elev<=0]),('dry',ev[ev.rain==0]),('aliDay',ev[(ev.site==467530)&(ev.elev>0)]),('noHigh',ev[(ev.cth<=3000)&(ev.next_h<=3000)])]:
  Y=g.target.values
  for k in keep:
   v=g[k].values;stats.append([task,panel,k,len(g),g.date.nunique(),Y.sum(),Y.mean(),v.mean(),roc_auc_score(Y,v),average_precision_score(Y,v),np.mean((v-Y)**2)])
  boot(g,Y,g)
r=pd.DataFrame(stats,columns='task panel model n days events rate predicted auc ap brier'.split())
r.to_csv(o/'month.csv',index=False);print(r[r.panel=="all"].round(4).to_string(index=False))
pd.DataFrame(intervals,columns='task panel reference auc_lo auc_hi brier_lo brier_hi'.split()).to_csv(o/'month_ci.csv',index=False)

# Simultaneous geographic and year transfer. No regional dummy variables.
stats=[];intervals=[]
for task,start in [('onset',False),('persist',True)]:
 for panel in sorted(f.site.unique()):
  tr=f[(f.year==2025)&(f.start==start)&(f.site!=panel)]
  g=f[(f.year==2026)&(f.start==start)&(f.site==panel)].copy()
  Y=g.target.values
  for k in keep:
   C=[c for c in models[k] if c not in ('north','lake')]
   fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,tol=1e-7)).fit(tr[C],tr.target)
   v=g[k]=fit.predict_proba(g[C])[:,1]
   stats.append([task,panel,k,len(tr),len(g),g.date.nunique(),Y.sum(),Y.mean(),v.mean(),roc_auc_score(Y,v),average_precision_score(Y,v),np.mean((v-Y)**2)])
  boot(g,Y,g)
pd.DataFrame(stats,columns='task panel model train n days events rate predicted auc ap brier'.split()).to_csv(o/'transfer.csv',index=False)
pd.DataFrame(intervals,columns='task panel reference auc_lo auc_hi brier_lo brier_hi'.split()).to_csv(o/'transfer_ci.csv',index=False)
