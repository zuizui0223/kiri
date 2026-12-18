from pathlib import Path
import json,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
o=Path('vis_results');o.mkdir(exist_ok=True)
weights=json.loads(Path('lag/vis_fixed.json').read_text())
e=pd.read_csv('lag/env.csv').drop(columns=['lon','lat']).merge(pd.read_csv('lag/wind.csv').rename(columns={'id':'site'}),on=['site','utc'])
met={}
for path in sorted(Path('surface').glob('*.npz')):
 p=np.load(path);met.update(zip(p['times'],p['v']))
assert len(met)==347
keys=['site','utc']
q=pd.read_csv('lag/vis_pairs.csv').merge(e.drop(columns='rain'),on=keys,validate='1:1')
assert len(q)==501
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
f=q.copy()
f['date']=(t+pd.Timedelta(hours=8)).dt.strftime('%Y-%m-%d')
f['min0']=0;f['elev'],f['potential']=sun(f,t)
hr=(t.dt.hour+8)%24
f['clock1']=np.sin(hr*np.pi/12);f['clock2']=np.cos(hr*np.pi/12)
f['valid']=f.cth.ge(0).astype(int);f['height']=np.maximum(0,f.cth)
f['seen']=f.upH.between(0,3000).astype(int)
ir={}
for path in Path('obsir').glob('*.npz'):
 p=np.load(path)
 ir.update(zip(p['times'],p['v']))
ix={v:i for i,v in enumerate(p['pixels'])}
def readBT(ts,pix):
 return np.array([ir[str(u)][ix[v]] for u,v in zip(ts,pix)])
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
f['start']=f.cth.between(0,3000).astype(int)
for task,models in weights.items():
 mask=f.start.eq(int(task=='persist'))
 for k,z in models.items():
  x=f.loc[mask,z['columns']].values@np.array(z['b'])+z['a']
  f.loc[mask,k]=1/(1+np.exp(-x))
f=f.merge(pd.read_csv('lag/vis_labels.csv'),on=keys,validate='1:1')
assert len(f)==501
f['dz']=f.z-f.stationZ
f.to_csv(o/'stations.csv',index=False)
ridge=pd.read_csv('lag/vis_ridge.csv').merge(f[keys+['date','vis','rh','precip','stationZ','ground_all','ground_split']],on=keys,validate='1:1')
ridge['dz']=ridge.z-ridge.stationZ
ridge.to_csv(o/'ridge.csv',index=False)
rows=[];diff=[];rng=np.random.default_rng(1218)
def evaluate(g,kind,panel,y,models):
 y=y.loc[g.index].values.astype(int)
 if np.unique(y).size<2:return
 dates,j=np.unique(g.date,return_inverse=True)
 n=len(dates);W=rng.multinomial(n,np.ones(n)/n,3000)[:,j].astype(float)
 est={};boot={}
 for k in models:
  x=g[k].values;assert np.isfinite(x).all()
  order=np.argsort(x);w=W[:,order]
  ix=np.flatnonzero(np.r_[True,np.diff(x[order])!=0])
  p=np.add.reduceat(w*y[order],ix,axis=1);m=np.add.reduceat(w*(1-y[order]),ix,axis=1)
  with np.errstate(invalid='ignore',divide='ignore'):
   v=(p*(m.cumsum(1)-.5*m)).sum(1)/(p.sum(1)*m.sum(1))
  est[k]=roc_auc_score(y,x);boot[k]=v
  rows.append([kind,panel,k,len(y),y.sum(),n,est[k],*np.nanquantile(v,[.025,.975]),average_precision_score(y,x),np.isfinite(v).sum()])
 for ref in models:
  if ref=='noEnergy':continue
  w=boot['noEnergy']-boot[ref]
  diff.append([kind,panel,ref,est['noEnergy']-est[ref],*np.nanquantile(w,[.025,.975])])
for kind,g in [('station',f.dropna(subset=list(weights["onset"]))),('ridge',ridge)]:
 low=g.vis<1;dry=g.precip==0;wet=g.precip>0;humid=g.rh.between(95,100)
 panels={'all':low|~low,'dry':dry,'wet':wet,'strict':dry&(~low|humid),'split':low&(dry|wet),'splitRH':low&(dry|wet)&humid,'splitTrace':low&(dry|wet|g.precip.eq(-9.8)),'nearZ':g.dz.abs()<=150}
 if kind=='station':
  panels.update(fast=g.speed>=2,paired=(g.speed>=2)&(g.sourceDz.abs()<=50),night=g.elev<=0,day=g.elev>0,initialLow=g.start==1,initialOther=g.start==0)
  panels.update(high=g.cth>3000,belowOrMissing=g.cth<=3000,splitHigh=low&(dry|wet)&(g.cth>3000))
 for site in g.site.unique():
  panels[str(site)]=g.site==site
  panels['split'+str(site)]=(g.site==site)&low&(dry|wet)
  panels['dry'+str(site)]=(g.site==site)&dry
 for panel,mask in panels.items():
  split=panel.startswith('split')
  names=['base','upstream','noEnergy','integrated']
  if kind=='station':names+=['simpleNow','localIR','start','RH']
  if panel!='splitTrace':names+=['ground_split' if split else 'ground_all']
  evaluate(g[mask],kind,panel,dry if split else low,names)
r=pd.DataFrame(rows,columns='kind panel model n positive days auc lo hi ap validboot'.split())
r.to_csv(o/'metrics.csv',index=False)
pd.DataFrame(diff,columns='kind panel reference delta lo hi'.split()).to_csv(o/'difference.csv',index=False)
print(r[r.model=='noEnergy'].round(4).to_string(index=False))
# Coverage diagnostics. Above-threshold tops can include thick clouds with low bases.
f['layer']=np.select([f.cth<0,f.cth<=3000],['unretrieved','0to3000'],default='above3000')
f['lowVis']=f.vis.lt(1)
f['rainClass']=np.select([f.precip<0,f.precip==0],['negative','zero'],default='positive')
f.groupby(['site','rainClass','layer']).agg(n=('vis','size'),cases=('lowVis','sum'),mean_score=('noEnergy','mean')).reset_index().to_csv(o/'layers.csv',index=False)
print(f.groupby('layer').lowVis.agg(['size','sum']))
print('original geometry min wind and dz at nearest upwind source:',((f.speed>=2)&(abs(f.sourceDz)<=50)).sum())
