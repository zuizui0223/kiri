from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t as student
o=Path('local_results');o.mkdir(exist_ok=True)
d=pd.read_csv('results/heights.csv.gz').merge(pd.read_csv('lag/env.csv'),on=['site','utc'],validate='m:1')
assert len(d)==23010
s=pd.read_csv('lag/slope.csv')
for k in ['a','b']:
 d=d.merge(s.rename(columns={'pixel':k,'sx':k+'x','sy':k+'y','z':k+'z'}),on=['site',k],validate='m:1')
d['dir']=np.where(d.forward,1.,-1.)
d['pair']=d.groupby(['site','a','b']).ngroup()
def sun(g,t):
 j=2*np.pi/365*(t.dt.dayofyear-1+(t.dt.hour-12)/24)
 eq=229.18*(.000075+.001868*np.cos(j)-.032077*np.sin(j)-.014615*np.cos(2*j)-.040849*np.sin(2*j))
 dec=.006918-.399912*np.cos(j)+.070257*np.sin(j)-.006758*np.cos(2*j)+.000907*np.sin(2*j)-.002697*np.cos(3*j)+.00148*np.sin(3*j)
 h=np.deg2rad(15*(t.dt.hour+t.dt.minute/60-12)+eq/4+g.lon);p=np.deg2rad(g.lat)
 east=-np.cos(dec)*np.sin(h);north=np.cos(p)*np.sin(dec)-np.sin(p)*np.cos(dec)*np.cos(h)
 up=np.sin(p)*np.sin(dec)+np.cos(p)*np.cos(dec)*np.cos(h)
 def light(k):
  x=g[k+'x'];y=g[k+'y']
  return np.where(up>0,np.maximum(0,up-east*x-north*y)/np.sqrt(1+x*x+y*y),0)
 return light('a')-light('b'),up
frames=[]
for m in range(0,50,10):
 g=d.copy()
 g['minute']=m
 g['sun'],g['elev']=sun(g,pd.to_datetime(g.utc)+pd.Timedelta(minutes=m))
 for k in [0,1]:
  x=g['u'+str(m+k*10)];y=g['d'+str(m+k*10)]
  g['A'+str(k)]=np.where(g.forward,x,y);g['B'+str(k)]=np.where(g.forward,y,x)
 frames.append(g[['site','pair','date','utc','minute','dir','sun','elev','dry','block','peak_dT','lower_dT','RH','A0','B0','A1','B1']])
f=pd.concat(frames,ignore_index=True).dropna()
rows=[];fits=[]
def fit(g,Y,features,label):
 z=g[features].copy();z['Y']=Y
 z-=z.groupby(g.pair).transform('mean')
 X=z[features].values;y=z.Y.values;n=len(y)
 if np.linalg.matrix_rank(X)<len(features):return
 B=np.linalg.pinv(X.T@X);b=B@X.T@y
 scores=pd.DataFrame(X*(y-X@b)[:,None],index=g.index).groupby(g.date).sum().values
 J=len(scores)
 if J<3:return
 se=np.sqrt(np.maximum(0,np.diag(B@scores.T@scores@B)*J/(J-1)))
 for k,a,r in zip(features,b,se):
  ci=student.ppf(.975,J-1)*r
  fits.append([*label,k,n,J,a,a-ci,a+ci])
for site,h in f.groupby('site'):
 for panel,g in [('main',h),('day',h[h.elev>0]),('night',h[h.elev<=0]),('dry',h[h.dry]),('2025',h[h.date<'2026']),('2026',h[h.date>='2026']),('first',h[h.minute==0]),('low2',h),('noHigh',h[(h[['A0','B0','A1','B1']]<=3000).all(axis=1)])]:
  if panel!='main' and site!=467530:continue
  low=lambda x:x.between(0,2000 if panel=='low2' else 3000).astype(int)
  a,b,c,e=map(low,[g.A0,g.B0,g.A1,g.B1])
  for metric,mask,left,right in [('presence',a>=0,a,b),('onset',(a+b)==0,c,e),('persist',(a+b)==2,c,e)]:
   q=g[mask].copy()
   if len(q)<10:continue
   Y=(left-right)[mask]
   up=np.where(q.dir>0,left[mask],right[mask]);down=np.where(q.dir>0,right[mask],left[mask])
   rows.append([site,panel,metric,len(q),q.date.nunique(),q.pair.nunique(),up.mean(),down.mean(),(up-down).mean()])
   fit(q,Y,['dir'],[site,panel,metric,'simple'])
   if panel=='main':
    q['light']=q.sun/.1
    q['stability']=q.dir*(q.peak_dT-q.peak_dT.mean())/.5
    q['humid']=q.dir*(q.RH-q.RH.mean())/10
    q['day']=q.dir*((q.elev>0).astype(float)-(q.elev>0).mean())
    fit(q,Y,['dir','light','stability','humid','day'],[site,panel,metric,'joint'])
r=pd.DataFrame(rows,columns='site panel metric n days pairs up down diff'.split());r.to_csv(o/'rates.csv',index=False)
t=pd.DataFrame(fits,columns='site panel metric model term n days effect lo hi'.split());t.to_csv(o/'effects.csv',index=False)
print(r.query("site==467530 and panel=='main'"));print(t.query("site==467530 and panel=='main'").round(4))
# True run lengths are censored. Compare uninterrupted detections over fixed windows instead.
j=d[d.site==467530].copy()
for m in [10,20,30,40,50]:
 cols=[side+str(n) for side in 'ud' for n in range(0,m+1,10)]
 k=j[j[cols].notna().all(axis=1)&j.u0.between(0,3000)&j.d0.between(0,3000)].copy()
 def stay(side):return np.logical_and.reduce([k[side+str(n)].between(0,3000) for n in range(10,m+1,10)]).astype(float)
 fit(k,(stay('u')-stay('d'))*k.dir,['dir'],[467530,'run'+str(m),'stay','simple'])
h=f[f.site==467530]
for panel,g in [('day',h[h.elev>0]),('day25',h[(h.elev>0)&(h.date<'2026')]),('day26',h[(h.elev>0)&(h.date>='2026')]),('dayDry',h[(h.elev>0)&h.dry]),('dayHighSun',h[h.elev>.25])]:
 q=g[g.A0.between(0,3000)&g.B0.between(0,3000)].copy();q['light']=q.sun/.1
 Y=q.A1.between(0,3000).astype(int)-q.B1.between(0,3000).astype(int)
 fit(q,Y,['dir','light'],[467530,panel,'persist','solar'])
pd.DataFrame(fits[len(t):],columns=t.columns).to_csv(o/'duration.csv',index=False)
audit=[]
for metric in ['onset','persist']:
 s0=h.A0.between(0,3000);s1=h.B0.between(0,3000)
 q=h[(h.elev>0)&((s0&s1) if metric=='persist' else (~s0&~s1))].copy()
 q['light']=q.sun/.1
 q['Y']=q.A1.between(0,3000).astype(int)-q.B1.between(0,3000).astype(int)
 for day in q.date.unique():
  a=q.loc[q.date!=day,['pair','dir','light','Y']]
  z=a[['dir','light','Y']]-a.groupby('pair')[['dir','light','Y']].transform('mean')
  audit.append([metric,day,*np.linalg.lstsq(z[['dir','light']],z.Y,rcond=None)[0]])
pd.DataFrame(audit,columns=['metric','omit','dir','light']).to_csv(o/'influence.csv',index=False)
