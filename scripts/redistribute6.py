"""Redistribute seasonal means, preserving each pair contrast and both regional means."""
def diagnose(e,s):
 from scipy.spatial import cKDTree
 h=e['hourly']
 e['w']=h  # q() needs the original hourly pressure index.
 stations=h.station.unique()
 times=h.time.unique()
 N=len(stations);L=len(times)
 assert len(h)==N*L and not h.duplicated(['station','time']).any()
 def grid(x):return np.asarray(x).reshape(N,L)
 coords=s.loc[stations]
 lat=coords.lat.values;lon=coords.lon.values
 def xyz(la,lo):
  a,b=np.deg2rad(la),np.deg2rad(lo)
  return 6371*np.stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)],-1)
 # 1-hour back trajectory, interpolate previous humidity using nearby ERA5 samples.
 u=grid(e['U']);ang=np.deg2rad(grid(h.wind_direction_10m))
 x=lat[:,None]+3.6*u*np.cos(ang)/111.2
 y=lon[:,None]+3.6*u*np.sin(ang)/(111.2*np.cos(np.deg2rad(lat[:,None])))
 d,j=cKDTree(xyz(lat,lon)).query(xyz(x,y),k=3)
 k=1/(25+d*d);k/=k.sum(axis=2,keepdims=True)
 q=grid(e['q'](h.dew_point_2m))
 up=(k*q[j,np.maximum(0,np.arange(L)-1)[None,:,None]]).sum(2)
 flux=up*u
 dh=grid(e['lift'])
 gap=125*grid((h.temperature_2m-h.dew_point_2m).clip(lower=0))-dh
 qs=grid(e['q'](h.temperature_2m))-grid(e['terrain'])
 assert np.isfinite(up+qs).all()
 excess=up-qs
 source=np.maximum(excess,0)
 sunlight=grid(e['sun'])
 dry=np.maximum(-excess,0)
 # Diagnostic reservoir (g/kg), finite hourly evaporation and ventilation.
 mass=np.zeros_like(u);loss=np.zeros_like(u);age=np.zeros_like(u)
 for t in range(1,L):
  avail=mass[:,t-1]+source[:,t]
  loss[:,t]=np.minimum(avail,.12*dry[:,t]+avail*(1-np.exp(-.15-.4*sunlight[:,t]-.035*u[:,t])))
  mass[:,t]=avail-loss[:,t]
  age[:,t]=np.where(mass[:,t]>.01,age[:,t-1]+1,0)
 assert np.allclose(np.diff(mass),source[:,1:]-loss[:,1:])
 # Relative position against all directions of surrounding terrain.
 dem=e['d']
 tpi=(coords.elev-dem[dem.dist.isin([1,3,6])].groupby('station').z.mean()).reindex(stations).values
 relief=np.tanh(tpi/100)[:,None]
 use=pd.DatetimeIndex(times).month>=5
 def avg(z):return z[:,use].mean(1)
 def lifetime(z):
  m=z[:,use]
  return (m>0).sum(1)/np.maximum(1,(m==1).sum(1)+(m[:,0]>1))
 dur=lifetime(age)
 F=pd.DataFrame(dict(transport=avg(flux),wetlift=avg(flux*np.maximum(dh,0)),gap=avg(gap),
    saturated=avg(gap<=0),production=avg(source),dissipation=avg(loss*sunlight),
    reserve=avg(mass),duration=dur,ridge=dur*relief[:,0].clip(min=0),
    valley=dur*(-relief[:,0]).clip(min=0)),index=stations)
 print('diagnostic',N,'median trajectory sampling distance',np.median(d[:,:,0]),'duration',np.quantile(dur,[0,.5,1]))
 return F.reindex(s.index)
"""Frozen 2026 external predictions and, separately, year-specific ERA5 reruns."""
import numpy as np,pandas as pd,runpy,sys
from pathlib import Path
src=Path('scripts/test26.py').read_text()
ctx=runpy.run_path('scripts/test26.py')
s,models,anchor,sd,rho=[ctx[k] for k in ('s','models','anchor','sd','rho')]
scale=0.1824411908065437
assert np.isclose(ctx['scale'],scale,atol=1e-12,rtol=0)
assert abs(100*np.abs(models['blend']-ctx['y']).mean()-4.15127276546)<1e-6
assert abs(100*np.abs(models['V18']-ctx['y']).mean()-4.45897487668)<1e-6
out=Path('results');out.mkdir(exist_ok=True)
Y=range(2020,2026)
a=pd.concat([pd.read_pickle(k+'/ap.pkl') for k in ['spring','prev']],ignore_index=True)
a=a[a.station.isin(s.index)].drop_duplicates(['station','t'],keep='last').copy()
a['time']=pd.to_datetime(a.t)+pd.Timedelta(hours=9)
a['year']=a.time.dt.year
a['month']=a.time.dt.month
a['day']=a.time.dt.date
a['hour']=a.time.dt.hour
assert len(a.groupby(['year','month']))==36



for label,cap,codes in [('primary',2000,[1.5,3.5,6,8])]:
 clear=a.metar.str.contains(r'\b(?:CAVOK|SKC|NCD|CLR|NSC)\b',na=False)
 v=np.where(clear,0.,np.nan)
 for i in range(1,5):
  c=a['skyc'+str(i)].map(dict(zip(['FEW','SCT','BKN','OVC'],codes)))
  height=pd.to_numeric(a['skyl'+str(i)],errors='coerce')*.3048
  v=np.fmax(v,np.where(c.notna()&height.notna(),np.where(height<=cap,c/8,0.),np.nan))
 a['y']=v
 pair=a.pivot(index=['station','year','month','day'],columns='hour',values='y')[[9,15]].dropna()


g=pair.groupby(level=['station','year','month'])
cnt=g.size()
q=g.mean()[cnt>=15]
years=q.groupby(level=['station','year'])
yr=years.mean()[years.size()==6]
eligible=yr.groupby(level='station').size()
keep=s.index.isin(eligible[eligible==6].index)
assert keep.sum()>=30
print("complete",keep.sum(),"eligible by year",yr.groupby(level='year').size().to_dict())
print("bounded sites",s.index[~keep].tolist())
truth={y:yr.xs(y,level='year').reindex(s.index).values for y in Y}
rows=[];ranges=[];stats=[];counts=[]
static={k:models[k] for k in ('V18','V17','satellite','blend')}
static['V18center']=anchor(models['V18'])
features={};pred={}
for year in Y:
 b=pair.xs(year,level='year')
 counts.append(dict(year=year,complete_stations=yr.xs(year,level='year').shape[0],common_stations=keep.sum(),pairs=b.loc[b.index.get_level_values(0).isin(s.index[keep])].shape[0]))
 pred[year]=static.copy()
 if len(sys.argv)>1:
  # Run the original hourly equations with each season initialized April 30.
  env=dict(s=s,np=np,pd=pd)
  eq=src[src.index("w=pd.read_csv"):src.index("a=pd.read_csv")].replace("wx/weather.csv.gz",f"annual/weather{year}.csv.gz")
  exec(eq.replace('w=w[w.hour','hourly=w.copy()\nw=w[w.hour'),env)
  w=env['w']
  w['month']=w.time.dt.month
  v=w.pivot(index=['station','month','day'],columns='hour',values='physics').reindex(b.index)
  assert v.notna().all().all()
  ph=v.groupby(level=['station','month']).mean().groupby(level='station').mean().reindex(s.index).values
  assert np.isfinite(ph[keep]).all()
  pdiff=np.diff(anchor(np.nan_to_num(ph)),axis=1).ravel()
  delta=.5*(sd+pdiff*scale)
  pred[year]['annual']=anchor(np.c_[-delta/2,delta/2])


  features[year]=diagnose(env,s)

ss=s.loc[keep]
areas={k:i for k,i in ss.groupby('massif').indices.items() if k!='outside' and len(i)>=3}
assert len(areas)==9 and sum(map(len,areas.values()))==31
ii=np.concatenate(list(areas.values()))
labels=ss.massif.values
P=np.radians(ss[['lat','lon']].values)
D=6371*np.hypot(P[:,0,None]-P[:,0],(P[:,1,None]-P[:,1])*np.cos((P[:,0,None]+P[:,0])/2))
O=np.stack([truth[y][keep] for y in Y])*100
base=np.stack([pred[y]['annual'][keep] for y in Y])*100
F=np.stack([features[y].values[keep] for y in Y])
assert np.isfinite(F).all()
target=(O-base).mean(2)
for idx in areas.values():
 F[:,idx]-=F[:,idx].mean(1,keepdims=True)
 target[:,idx]-=target[:,idx].mean(1,keepdims=True)
variants=dict(full=list(range(10)),transport=[0,1],condensation=[2,3],water=[4,5,6],persistence=[7,8,9],without_duration=list(range(7)),half=list(range(10)))
est={'fixed':base.copy(),'V18':np.stack([pred[y]['V18'][keep] for y in Y])*100}
for k in variants:est[k]=base.copy()
folds=[]
for name,test in areas.items():
 # Drop entire training areas touching the buffer to prevent indirect leakage from centring.
 allowed=[idx for key,idx in areas.items() if key!=name and D[np.ix_(test,idx)].min()>125]
 tr=np.concatenate(allowed)
 assert len(allowed)>=3 and not np.intersect1d(test,tr).size
 for t,year in enumerate(Y):
  yrs=np.delete(np.arange(6),t)
  x=F[np.ix_(yrs,tr)].reshape(-1,F.shape[2])
  z=F[t,test]
  y=target[np.ix_(yrs,tr)].ravel()
  scale_x=x.std(0).clip(1e-7)
  x=x/scale_x;z=z/scale_x
  for k,cols in variants.items():
   X=x[:,cols]
   coef=np.linalg.solve(X.T@X+len(y)*np.eye(len(cols)),X.T@y)
   shift=z[:,cols]@coef
   shift-=shift.mean()
   if k=='half':shift*=.5
   p=base[t,test]
   bound=np.where(shift>=0,100-p.max(1),p.min(1))
   factor=min(1.,np.min(bound/np.maximum(abs(shift),1e-12)))
   updated=p+shift[:,None]*factor
   assert np.allclose(updated.mean(0),p.mean(0),rtol=0,atol=1e-10)
   assert np.allclose(np.diff(updated),np.diff(p),rtol=0,atol=1e-10)
   assert updated.min()>=-1e-9 and updated.max()<=100+1e-9
   est[k][t,test]=updated
   if k=='full':
    folds.append(dict(year=year,region=name,n_train=len(tr),train_regions=len(allowed),n_test=len(test),factor=factor,
       mean_error=abs((updated-p).mean(0)).max(),contrast_error=abs(np.diff(updated)-np.diff(p)).max(),avg_abs_shift=abs(updated-p).mean()))
rec=[];scores=[];paired=[]
for t,period in enumerate([*Y,'pooled']):
 def period_mean(a):return a.mean(0) if period=='pooled' else a[t]
 obs=period_mean(O)
 for model,val in est.items():
  p=period_mean(val)
  R=[]
  for key,i in areas.items():
   r=[rho(p[i,j],obs[i,j]) for j in (0,1)]
   e=p[i]-obs[i]
   R.append(np.mean(r))
   rec.append(dict(period=period,model=model,region=key,n=len(i),mae=abs(e).mean(),season=abs(e.mean(1)).mean(),rho=np.mean(r),am=r[0],pm=r[1],seasonrho=rho(p[i].mean(1),obs[i].mean(1))))
  e=p[ii]-obs[ii]
  scores.append(dict(period=period,model=model,n=len(ii),mae=abs(e).mean(),am=abs(e[:,0]).mean(),pm=abs(e[:,1]).mean(),season=abs(e.mean(1)).mean(),rho=np.mean(R),seasonrho=np.mean([u['seasonrho'] for u in rec[-len(areas):]])))
 a=pd.DataFrame(rec);a=a[a.period==period]
 def get(k):return a[a.model==k].set_index('region')[['n','mae','rho','season','seasonrho']]
 ref=get('fixed');n=ref.n.values
 dr=np.random.default_rng(18).integers(len(n),size=(10000,len(n)))
 for k in variants:
  delta=get(k)-ref
  row=dict(period=period,model=k,areas=len(n),joint=((delta.mae<-1e-9)&(delta.rho>1e-9)).sum(),joint_season=((delta.season<-1e-9)&(delta.seasonrho>1e-9)).sum())
  for col in ['mae','rho','season','seasonrho']:
   weights=n if col in ['mae','season'] else np.ones(len(n))
   v=delta[col].values
   boot=(v*weights)[dr].sum(1)/weights[dr].sum(1)
   row[col]=np.average(v,weights=weights)
   row[col+'_lo'],row[col+'_hi']=np.quantile(boot,[.025,.975])
  paired.append(row)
for k,data in dict(scores=scores,regions=rec,paired=paired,folds=folds,coverage=counts).items():
 pd.DataFrame(data).to_csv(out/(k+'.csv'),index=False)
print(pd.DataFrame(scores).tail(len(est)).round(4).to_string(index=False))
print(pd.DataFrame(paired).query("model=='full'").round(4).to_string(index=False))
