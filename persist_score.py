import pandas as pd,numpy as np,os,glob
from scipy.special import expit
from scipy.stats import spearmanr
from pathlib import Path
os.makedirs('out',exist_ok=True)
def solar_elevation(t: pd.Timestamp, lon, lat):
    g = 2 * np.pi / 365 * (t.day_of_year - 1 + (t.hour + t.minute / 60 - 12) / 24)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
           - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ha = np.deg2rad((t.hour * 60 + t.minute + eq + 4 * np.asarray(lon)) / 4 - 180)
    p = np.deg2rad(np.asarray(lat))
    return np.rad2deg(np.arcsin(np.clip(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(ha), -1, 1)))


prior=pd.concat([pd.read_csv(p,dtype={'key':str}) for p in sorted(Path('results').glob('range_points_*.csv'))]).drop_duplicates('key')
assert len(prior)==193
old=Path('results/persist_exclusions.csv')
prior=pd.concat([prior,pd.read_csv(old if old.exists() else 'old/baseline.csv',dtype={'key':str})]).drop_duplicates('key')
if not old.exists():
 print('OLD')
 print(prior[['key','x','y']].to_csv(index=False))
 print('ENDOLD')
assert len(prior)==707
if Path('results/persist_points_0.csv').exists():
 d=pd.concat([pd.read_csv(p,dtype={'key':str}) for p in sorted(Path('results').glob('persist_points_*.csv'))],ignore_index=True)
else:
 frames=[]
 for p in sorted(Path('env').rglob('paths.csv')):
  h=pd.read_csv(p,dtype={'station':str})
  assert h.groupby('station').size().eq(72).all()
  g=pd.read_csv(p.parent/'eligible.csv',dtype={'key':str})
  frames.append(g.join(h.groupby('station').mean(numeric_only=True),on='key'))
 d=pd.concat(frames,ignore_index=True)
 d['base']=np.where(d.period=='day',d.cif_day,d.cif_night)
 d['gap']=(d.z-d.h30).abs()
 assert not d.duplicated(['key','period']).any() and d.groupby('key').size().eq(2).all()
 x=pd.concat([pd.read_csv(p,dtype={'key':str},parse_dates=['t']) for p in sorted(Path('env').rglob('env*.csv.gz'))],ignore_index=True)
 assert len(x)==x.key.nunique()*624 and x.t.nunique()==624 and not x.duplicated(['key','t']).any()
 print("CANDIDATES",x.key.nunique())
 x=x.merge(d[d.period=='day'][['key','z','net','x','y']],on='key',validate='many_to_one')
 x['period']='night'
 for t,g in x.groupby('t'):
  x.loc[g.index,'period']=np.where(solar_elevation(t,g.x,g.y)>0,'day','night')
 dz=(x.z-x.h).clip(-1000,1000)/1000
 stability=(x.period=='night')*np.exp(-x.speed/3-x.blh.clip(lower=0)/250)
 gradient=((x.upper-x['T'])*1000/(x.zh-x.h-2)).clip(-6.5,10)
 cooling=2*stability*(-x.net/100).clip(0,1)
 dep=x['T']-x.D
 adjusted=dep-4.5*dz
 inversion=adjusted+stability*(gradient+6.5)*dz
 for k,b in [('surface',dep),('lapse',adjusted),('inversion',inversion),('sat',inversion-cooling)]:
  x[k]=expit((1-b)/.5)
 x['cool']=cooling
 x['dz']=dz
 assert x.R.abs().max()<1600 and x.R.min()<-1 and x.R.max()>100 and x.liq.max()>0 and 0<x.ustar.max()<10
 print('INPUTS',x[['R','ustar','liq']].describe())
 c=1-np.exp(-x.liq.clip(lower=0)/2e-5)
 x['instant']=x.sat*(c+(1-c)*np.exp(-x.speed/6-x.ustar.clip(lower=0)/.4)*(-x.R/80).clip(0,1))
 x=x.sort_values(['key','t'])
 x['persist']=x.instant.rolling(3).min()
 x=x[(x.key==x.key.shift(2))&((x.t-x.t.shift(2))==pd.Timedelta(hours=2))]
 assert x.groupby('key').size().eq(576).all()
 f=x.groupby(['key','period'])[['sat','instant','persist']].mean().reset_index()

 assert len(x)==len(d)*288
 d=d.merge(f,on=['key','period'],validate='one_to_one')
 d=d['area key x y z h30 relief gap period n months fog longfog n3 base strict below_lowest_level_share net sat instant persist'.split()]
 print('ELIGIBLE',d.key.nunique(),x.key.nunique())
 assert not d.key.isin(prior.key).any()
 d=d[(d.gap<=100)&(d.relief>=300)].reset_index(drop=True)
 for i,ix in enumerate(np.array_split(d.index.values,5)):
  print('DATA'+str(i))
  print(d.loc[ix].to_csv(index=False,float_format='%.12g'))
  print('DONE'+str(i))
assert not d.key.isin(prior.key).any()
nearold=min(np.hypot((d.x-b.x)*111*np.cos(np.radians(b.y)),(d.y-b.y)*111).min() for b in prior.itertuples())
assert nearold>10
print('CHECK',d.key.nunique(),nearold)
assert d[['sat','base','fog','net']].notna().all().all()
d.to_csv('out/paired.csv',index=False)
main=(d.gap<=100)&(d.relief>=300)
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
assert d.groupby('key').size().eq(2).all() and not d.duplicated(['key','period']).any()
d['range']=d.area
for area,g in d[main&(d.period=='day')].groupby('area'):
 if len(g)<2:continue
 la,lo=np.radians(g.y.values),np.radians(g.x.values)
 dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
 labels=fcluster(linkage(squareform(dist,checks=False),method='complete'),125,criterion='distance')
 for key,label in zip(g.key,labels):d.loc[d.key==key,'range']=area+'_'+str(label)
rows=[]
for panel,keep,y in [('main',main,'fog'),('compact',main,'fog'),('duration',main&(d.n3>=200),'longfog'),('strict',main&d.strict,'fog')]:
 for (area,p),g in d[keep].groupby(['range' if panel=='compact' else 'area','period']):
  if len(g)<3:continue
  v=g[y].values*100
  i,j=np.triu_indices(len(g),1)
  la,lo=np.radians(g.y.values),np.radians(g.x.values)
  dist=12742*np.arcsin(np.sqrt(np.sin((la[i]-la[j])/2)**2+np.cos(la[i])*np.cos(la[j])*np.sin((lo[i]-lo[j])/2)**2))
  ok=v[i]!=v[j]
  near=ok&(dist<=125)

  if panel=='main' and p=='day':print('GROUP',area,len(g),g.strict.sum(),(g.below_lowest_level_share>=.99999).sum(),round(np.median(dist)))
  for k in ['base','sat','instant','persist']:
   x=g[k].values*100
   wins=.5+.5*np.sign((x[i]-x[j])*(v[i]-v[j]))
   rho=spearmanr(x,v).statistic if np.ptp(v)>0 and np.ptp(x)>0 else np.nan
   rows.append([panel,p,area,k,len(g),np.std(x-v),rho,ok.sum(),wins[ok].sum(),near.sum(),wins[near].sum(),np.mean(abs(x-g.base.values*100))])
s=pd.DataFrame(rows,columns='panel period area model n rmse rho pairs wins near nearwins shift'.split())
s.to_csv('out/scores.csv',index=False)

print('REGIONS')
print(s[s.panel.isin(['main','compact','duration','strict'])].to_csv(index=False,float_format='%.9f'))
print('ENDREGIONS')
r=s.groupby(['panel','period','model']).agg({'area':'size','n':'sum','rmse':'mean','rho':'mean','pairs':'sum','wins':'sum','near':'sum','nearwins':'sum'}).reset_index()
print('SUMMARY')
print(r.to_csv(index=False,float_format='%.7f'))
print('ENDSUMMARY')
r.to_csv('out/summary.csv',index=False)
for (panel,p),g in s[s.panel.isin(['main','compact','duration','partial','strict'])].groupby(['panel','period']):
 b=g[g.model=='base'].set_index('area')
 a=g[g.model=='persist'].set_index('area')
 for ref in ['instant','sat']:
  delta=a[['rmse','rho']]-g[g.model==ref].set_index('area')[['rmse','rho']]
  for k in delta:
   z=delta[k].dropna().values
   if len(z): print('DELTA',panel,p,ref,k,len(z),z.mean(),np.quantile(np.random.default_rng(77).choice(z,(10000,len(z))).mean(1),[.025,.975]))
 diff=a[['rmse','rho']]-b[['rmse','rho']]
 print('BOTH',panel,p,diff[(diff.rmse<0)&(diff.rho>0)].index.tolist())
 for k in diff:
  x=diff[k].dropna().values
  if len(x):print('CI',panel,p,k,len(x),x.mean(),np.quantile(np.random.default_rng(77).choice(x,(10000,len(x))).mean(1),[.025,.975]))


if Path('results/persist_summary.csv').exists():
 pd.testing.assert_frame_equal(pd.read_csv('results/persist_summary.csv'),r,atol=1e-6,rtol=1e-6)
 print('Verified all summary rows',len(r))
