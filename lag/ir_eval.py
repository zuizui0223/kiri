from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score
o=Path('ir_results');o.mkdir(exist_ok=True)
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
# Keep a single upstream partner, selected using geometry before seeing cloud data.
ir={}
for path in sorted(Path('ir').glob('*.npz')):
 p=np.load(path)
 assert np.array_equal(p['pixels'],np.sort(s.pixel))
 ir.update(zip(p['times'],p['v']))
assert len(list(Path('ir').glob('*.npz')))==12
ix={v:i for i,v in enumerate(np.sort(s.pixel))}
def readBT(ts,pix):
 return np.array([ir[str(u)][ix[v]] for u,v in zip(ts,pix)])
d['pixel']=np.where(d.forward,d.b,d.a)
d['source']=np.where(d.forward,d.a,d.b)
keys=['site','utc','pixel']
d=d.sort_values(['distance','source']).drop_duplicates(keys)
rows=[]
for m in range(0,50,10):
 g=d[keys+['source','distance','travel']].copy()
 g['min0']=m
 g['upH']=d['u'+str(m)]
 g['seen']=np.column_stack([d['u'+str(h)].between(0,3000) for h in range(0,m+1,10)]).any(1).astype(int)
 g['complete']=d[['u'+str(h) for h in range(0,m+1,10)]].notna().all(axis=1)
 rows.append(g)
f=f.merge(pd.concat(rows),on=keys+['min0'],validate='1:1')
f=f[f.complete].copy()
f['upLow']=f.upH.between(0,3000).astype(int)
f['upValid']=(f.upH>=0).astype(int)
f['upTop']=f.upH.clip(lower=0)
f['near']=f.upLow*np.exp(-f.travel/20)
f['upPrev']=f.seen-f.upLow
f['lift']=np.maximum(0,f.flow)*600-f.LCL
f['moistLift']=np.maximum(0,f.flow)*f.RH
ts=pd.to_datetime(f.utc)
now=ts+pd.to_timedelta(f.min0,unit='m')
f['bt']=readBT(now,f.pixel)
f['contrast']=readBT(now,f.source)-f.bt
for lag in (30,60,120):
 # Fixed hourly anchors. At minute zero these are exact 30,60,120 minute changes.
 f['rate'+str(lag)]=(f.bt-readBT(ts-pd.Timedelta(minutes=lag),f.pixel))*60/(lag+f.min0)
f['btAir']=f.bt-f.air
A=['distance','travel','upLow','upValid','upTop','near','upPrev','min0']
B=['bt','contrast','btAir']
H=['rate30','rate60','rate120']
f['warmView']=(f.cth<0)&(f.btAir.abs()<=5)
f['potential1h']=0.
for minute in range(5,60,10):
 _,inc=sun(f,now-pd.Timedelta(minutes=minute))
 f['potential1h']+=inc/6
E=['lift','moistLift','potential1h']
models={'base':base+['distance','travel','min0'],'upstream':base+A,'energy':full+A+E,
        'current':full+A+E+B,'integrated':full+A+E+B+H,'noEnergy':base+A+B+H,'simpleNow':base+A+B,'localIR':base+['distance','travel','min0','bt','btAir']+H}
before=len(f)
f=f.dropna(subset=list(set(sum(models.values(),[]))))
print('complete rows',len(f),'of',before,flush=True)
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
 scores={k:one(k) for k in models}
 for focus,k in [('upstream','base'),('integrated','current'),('integrated','noEnergy'),('integrated','base'),('noEnergy','base'),('noEnergy','upstream'),('noEnergy','simpleNow'),('noEnergy','localIR')]:
  u,v=scores[focus]
  x,yb=scores[k]
  intervals.append([task,panel,focus,k,*np.nanquantile(u-x,[.025,.975]),*np.nanquantile(v-yb,[.025,.975])])
for task,start in [('onset',False),('persist',True)]:
 tr=f[(f.year==2025)&(f.start==start)];ev=f[(f.year==2026)&(f.start==start)].copy()
 for k,C in models.items():
  fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,tol=1e-7)).fit(tr[C],tr.target)
  ev[k]=fit.predict_proba(ev[C])[:,1]
 pred.append(ev.assign(task=task))
 for region in sorted(ev.site.unique()):
  train=tr[tr.site!=region]
  test=ev[ev.site==region].copy()
  for k,C in models.items():
   cc=[x for x in C if x not in ['north','lake']]
   fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,tol=1e-7)).fit(train[cc],train.target)
   v=test[k]=fit.predict_proba(test[cc])[:,1]
   Y=test.target.values
   stats.append([task,'hold'+str(region),k,len(train),len(test),test.date.nunique(),Y.sum(),Y.mean(),v.mean(),roc_auc_score(Y,v),average_precision_score(Y,v),np.mean((v-Y)**2)])
  panel='hold'+str(region)
  boot(test,test.target.values,test)
 panels=[('all',ev),('sourceSeen',ev[ev.seen==1]),('sourceAbsent',ev[ev.seen==0]),
 ('noSource30',ev[(ev.seen==0)&(ev.min0>=30)]),('exact',ev[ev.min0==0]),
 ('warm',ev[ev.warmView]),('day',ev[ev.elev>0]),('night',ev[ev.elev<=0]),
 ('common',ev[ev.hr.astype(int).isin([8,11,14,17])]),*ev.groupby('site')]
 for panel,g in panels:
  if g.target.nunique()<2:continue
  Y=g.target.values
  for k in models:
   v=g[k].values;stats.append([task,panel,k,len(tr),len(g),g.date.nunique(),Y.sum(),Y.mean(),v.mean(),roc_auc_score(Y,v),average_precision_score(Y,v),np.mean((v-Y)**2)])
  boot(g,Y,g)
pd.concat(pred).to_csv(o/'predictions.csv.gz',index=False)
r=pd.DataFrame(stats,columns='task panel model train n days events rate predicted auc ap brier'.split())
r.to_csv(o/'metrics.csv',index=False);print(r[r.panel=='all'].round(5).to_string(index=False))
pd.DataFrame(intervals,columns='task panel focus reference auc_lo auc_hi brier_lo brier_hi'.split()).to_csv(o/'intervals.csv',index=False)
