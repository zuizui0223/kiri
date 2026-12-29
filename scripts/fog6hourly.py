"""Evening visibility and subsequent dryness using hourly reports only."""
import numpy as np,pandas as pd
from pathlib import Path
out=Path('out');out.mkdir(exist_ok=True)
d=pd.read_pickle('jp/obs.pkl')
t=d.t+pd.Timedelta(hours=9)
d['date']=t.dt.normalize()
d['hour']=t.dt.hour
d=d[t.dt.year.between(1991,2020)&t.dt.month.between(5,10)&d.hour.isin([12,15,18,19,20,21,22,23])].copy()
d=d[d.tt.between(-30,45)&d.td.between(-60,40)&(d.td<=d.tt+0.3)&d.vis.notna()].copy()
def es(t):return .6108*np.exp(17.27*t/(237.3+t))
d['v']=(es(d.tt)-es(d.td)).clip(lower=0)
ww=pd.to_numeric(d.ww,errors='coerce')
aw=pd.to_numeric(d.aw,errors='coerce')
d['snow']=ww.between(36,39)|ww.between(70,79)|ww.between(83,88)|aw.between(70,78)|aw.between(85,87)
d['rain']=ww.between(50,69)|ww.between(80,82)|ww.between(91,99)|aw.between(40,68)|aw.between(80,84)|aw.between(90,96)
d['fogcode']=ww.between(40,49)|aw.between(30,35)
d['known']=ww.between(0,99)|aw.between(0,99)
w=d.drop_duplicates(['s','date','hour']).set_index(['s','date','hour'])[['v','tt','vis','snow','rain','known','fogcode']].unstack('hour')
w=w.dropna(subset=[('v',h) for h in [12,15,18]])
a=pd.DataFrame(dict(T=w.tt[[12,15]].mean(axis=1),V=w.v[[12,15]].mean(axis=1),fog=w.vis[18]<1000,rain=w.rain[18],known=w.known[18],code=w.fogcode[18],snow=w.snow[18],v21=w.v[21],v18=w.v[18])).reset_index()
a['month']=a.date.dt.month
a['year']=a.date.dt.year
g=a.groupby(['s','month'])
a['stress']=(a['T']>=g['T'].transform('quantile',.75))&(a.V>=g.V.transform('quantile',.75))
a['absolute']=(a['T']>=25)&(a.V>=1.5)
night=w.v[[19,20,21,22,23]].to_numpy()
a['complete']=np.isfinite(night).all(1)
a['avg']=night.mean(1)
for value in [.3,.5,1.]:
 a[str(value)]=(night>=value).sum(1)
a['run']=np.cumprod(night>=.5,axis=1).sum(1)
a=a[~a.snow.astype(bool)].copy()
R=[];P=[]
def match(x,group,endpoint):
 pairs=[]
 for (s,m),b in x.groupby(['s','month']):
  zero=b[~b.fog].sort_values('date')
  for i,r in b[b.fog].sort_values('date').iterrows():
   u=zero[(abs(zero['T']-r['T'])<=2)&(abs(zero.V-r.V)<=.4)&(abs(zero.year-r.year)<=5)]
   if u.empty:continue
   j=(((u['T']-r['T'])/2)**2+((u.V-r.V)/.4)**2+((u.year-r.year)/5)**2).idxmin()
   zero=zero.drop(j)
   pairs.append((i,j))
 rec=dict(group=group,endpoint=endpoint,days=len(x),fog=int(x.fog.sum()),pairs=len(pairs))
 if pairs:
  f=a.loc[[i for i,j in pairs]].reset_index(drop=True)
  c=a.loc[[j for i,j in pairs]].reset_index(drop=True)
  rec.update(rain18=int(f.rain.sum()),unknown18=int((~f.known.astype(bool)).sum()),fogcode18=int(f.code.sum()))
  rec.update(stations=f.s.nunique(),years=f.year.nunique(),fog_T=f['T'].mean(),clear_T=c['T'].mean(),fog_V=f.V.mean(),clear_V=c.V.mean(),max_station=f.s.value_counts().max())
  for k in (['0.3','0.5','1.0','run','avg'] if endpoint=='hours' else ['v21']):
   rec.update({k+'_fog':f[k].mean(),k+'_clear':c[k].mean(),k+'_diff':(f[k]-c[k]).mean()})
  for s,v in f.groupby('s'):
   k='0.5' if endpoint=='hours' else 'v21'
   P.append(dict(group=group,endpoint=endpoint,station=s,n=len(v),diff=(v[k]-c.loc[v.index,k]).mean()))
 R.append(rec)
for group,mask in [('hot',a.stress),('hot_no_rain',a.stress&~a.rain.astype(bool)&a.known.astype(bool)),('hot_code',a.stress&(~a.fog|a.code.astype(bool))&a.known.astype(bool)),('absolute',a.absolute),('all',a.fog.notna())]:
 for e,q in [('hours',a.complete),('21',a.v21.notna())]:match(a[mask&q],group,e)
pd.DataFrame(R).to_csv(out/'hourly.csv',index=False)
pd.DataFrame(P).to_csv(out/'by_station.csv',index=False)
print(pd.DataFrame(R).round(3).to_string(index=False))
print(pd.DataFrame(P).query("group=='hot'").to_string(index=False))
