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
pred={}
for year in Y:
 b=pair.xs(year,level='year')
 counts.append(dict(year=year,complete_stations=yr.xs(year,level='year').shape[0],common_stations=keep.sum(),pairs=b.loc[b.index.get_level_values(0).isin(s.index[keep])].shape[0]))
 pred[year]=static.copy()
 if len(sys.argv)>1:
  # Run the original hourly equations with each season initialized April 30.
  env=dict(s=s,np=np,pd=pd)
  eq=src[src.index("w=pd.read_csv"):src.index("a=pd.read_csv")].replace("wx/weather.csv.gz",f"annual/weather{year}.csv.gz")
  exec(eq,env)
  w=env['w']
  w['month']=w.time.dt.month
  v=w.pivot(index=['station','month','day'],columns='hour',values='physics').reindex(b.index)
  assert v.notna().all().all()
  ph=v.groupby(level=['station','month']).mean().groupby(level='station').mean().reindex(s.index).values
  assert np.isfinite(ph[keep]).all()
  pdiff=np.diff(anchor(np.nan_to_num(ph)),axis=1).ravel()
  delta=.5*(sd+pdiff*scale)
  pred[year]['annual']=anchor(np.c_[-delta/2,delta/2])
truth['pooled']=np.mean(list(truth.values()),axis=0)
pred['pooled']={k:np.mean([pred[y][k] for y in Y],axis=0) for k in pred[2020]}
ss=s.loc[keep]
for period in [*Y,'pooled']:
 y=truth[period][keep]
 assert np.isfinite(y).all()
 groups={a:i for a,i in ss.groupby('massif').indices.items() if a!='outside' and len(i)>=3}
 for k,p in pred[period].items():
  x=p[keep]
  if k!='V18':assert np.max(abs(x.mean(1)-ss.v17.values))<1e-10
  err=100*abs(x-y)
  R=[]
  for area,i in groups.items():
   r=[rho(x[i,j],y[i,j]) for j in range(2)]
   assert np.isfinite(r).all()
   R.append(r)
   ranges.append(dict(period=period,area=area,n=len(i),model=k,mae=err[i].mean(),rho=np.mean(r),rho_am=r[0],rho_pm=r[1]))
  rows.append(dict(period=period,model=k,n=len(x),mae=err.mean(),am=err[:,0].mean(),pm=err[:,1].mean(),season=100*abs(x.mean(1)-y.mean(1)).mean(),contrast=100*abs(np.diff(x)-np.diff(y)).mean(),rank_n=sum(map(len,groups.values())),areas=len(groups),rho=np.mean(R)))
 rr=pd.DataFrame(ranges)
 rr=rr[rr.period==period]
 for k in ('blend','annual'):
  if k not in pred[period]:continue
  for ref in ['V18','V17','satellite','V18center']:
   def metrics(j):return rr[rr.model==j].set_index('area')[['mae','rho']]
   d=(metrics(k)-metrics(ref)).values
   de=100*(abs(pred[period][k][keep]-y)-abs(pred[period][ref][keep]-y)).mean(1)
   clusters=np.where(ss.massif=='outside',ss.index,ss.massif)
   _,iv,n=np.unique(clusters,return_inverse=True,return_counts=True)
   rng=np.random.default_rng(18)
   draw=rng.integers(len(n),size=(10000,len(n)))
   em=np.bincount(iv,weights=de)[draw].sum(1)/n[draw].sum(1)
   rm=d[rng.integers(len(d),size=(10000,len(d))),1].mean(1)
   stats.append(dict(period=period,model=k,ref=ref,mae=de.mean(),mae_lo=np.quantile(em,.025),mae_hi=np.quantile(em,.975),rho=d[:,1].mean(),rho_lo=np.quantile(rm,.025),rho_hi=np.quantile(rm,.975),joint=((d[:,0]<-1e-9)&(d[:,1]>1e-9)).sum(),areas=len(groups)))
for k,x in dict(scores=rows,areas=ranges,paired=stats,coverage=counts).items():
 pd.DataFrame(x).to_csv(out/(k+'.csv'),index=False)
print(pd.DataFrame(rows).tail(6).to_string(index=False))
# Same calendar days for all sites within a neighbourhood, static maps only.
common=[]
for area,idx in groups.items():
 stations=ss.index[idx]
 obs=pair.loc[pair.index.get_level_values(0).isin(stations)]
 obs=obs[obs.groupby(level=['year','month','day']).transform('size')==len(idx)]
 g=obs.groupby(level=['station','year','month'])
 if len(g)!=36*len(idx) or g.size().min()<15:continue
 by=g.mean().groupby(level='station').mean().reindex(stations).values
 for k,x in static.items():
  p=x[keep][idx]
  common.append(dict(area=area,model=k,n=len(idx),min_days=g.size().min(),days=len(obs)//len(idx),mae=100*abs(by-p).mean(),rho=np.mean([rho(by[:,j],p[:,j]) for j in (0,1)])))
pd.DataFrame(common).to_csv(out/'common.csv',index=False)
print('rank elevation',ss.iloc[np.concatenate(list(groups.values()))].elev.describe())
# Component and season diagnostics for fixed maps.
diag=[]
for k in ['blend','satellite','V18center']:
 for ref in ['V18','satellite']:
  if k==ref:continue
  for subset,ii in [('all',np.arange(len(ss))),('ranked',np.concatenate(list(groups.values())))]:
   a0,b0,ob=[x[keep][ii] for x in (static[k],static[ref],truth['pooled'])]
   ids=ss.iloc[ii]
   cl=np.where(ids.massif=='outside',ids.index,ids.massif)
   _,iv,n=np.unique(cl,return_inverse=True,return_counts=True)
   draw=np.random.default_rng(18).integers(len(n),size=(10000,len(n)))
   for metric,f in [('time',lambda x:abs(x-ob).mean(1)),('difference',lambda x:abs(np.diff(x-ob,axis=1)).ravel()),('mean',lambda x:abs((x-ob).mean(1)))]:
    delta=100*(f(a0)-f(b0))
    boot=np.bincount(iv,weights=delta)[draw].sum(1)/n[draw].sum(1)
    diag.append(dict(model=k,ref=ref,subset=subset,metric=metric,n=len(ii),delta=delta.mean(),wins=(delta< -1e-9).sum(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
pd.DataFrame(diag).to_csv(out/'diagnostics.csv',index=False)
